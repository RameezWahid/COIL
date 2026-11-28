"""Mitigation 2 tuning on Dev only (DL19/DL20 are never touched here)."""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coil_index import COILIndex
from coil_model import COILEncoder
from common import CKPT, ENC_DIR, INDEX_DIR, RESULTS, RUNS, load_qrels, load_queries, load_variants, read_run, run_path
from evaluate import per_query
from fuzzy import FuzzyExpander
from perturb import TYPO_OPS
from run_baselines import coil_search_to_runs

SEED, METRIC, MAX_DROP, BUDGET_S = 6101, 'MRR@10', 0.005, 6.5 * 3600
SYSTEMS = ('coil_tok', 'coil_full')
GRID = [(v, t, l) for v in ('pooled', 'reencode') for t in ('rare', 'oov') for l in (0.8, 0.6, 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_dev', type=int, default=200)
    ap.add_argument('--max_configs', type=int, default=len(GRID))
    args = ap.parse_args()
    t_start = time.time()
    prev = os.environ.get('PREV_RUNS', RUNS)
    dev = sorted((q for q in load_queries() if q['set'] == 'dev'), key=lambda q: q['id'])
    clean = random.Random(SEED).sample(dev, args.n_dev)
    qids = {q['qid'] for q in clean}
    typos = [v for v in load_variants() if v['qid'] in qids and v['op'] in TYPO_OPS]
    qs = clean + typos
    id_to_qid = {q['id']: q['qid'] for q in qs}
    id_to_set = {q['id']: 'dev' for q in qs}
    qrels = load_qrels()
    ids, clean_ids, typo_ids = [q['id'] for q in qs], [q['id'] for q in clean], [q['id'] for q in typos]
    orig_of_typo = [q['qid'] for q in typos]

    def means(run):
        s = per_query(run, qrels, id_to_qid, id_to_set)
        return {'clean': float(np.mean([s[i][METRIC] for i in clean_ids])),
                'orig_of_typo': float(np.mean([s[i][METRIC] for i in orig_of_typo])),
                'typo': float(np.mean([s[i][METRIC] for i in typo_ids]))}

    base = {s: means(read_run(os.path.join(prev, s, 'base.tsv'))) for s in SYSTEMS}
    print(f'{len(qs)} queries; base: {base}', flush=True)
    enc = COILEncoder(CKPT).eval()
    index = COILIndex(INDEX_DIR, ENC_DIR)
    out = {'n_dev': args.n_dev, 'n_queries': len(qs), 'metric': METRIC, 'max_drop': MAX_DROP, 'base': base, 'grid': []}

    def evaluate(vectors, trigger, lam):
        t0 = time.time()
        fx = FuzzyExpander(enc, vectors, trigger, lam)
        queries = [fx.build(q['text']) for q in qs]
        cond = f'tune_{vectors}_{trigger}_l{lam:g}_dev'
        coil_search_to_runs(index, ids, queries, cond)
        row = {'vectors': vectors, 'trigger': trigger, 'lam': lam, 'stats': fx.stats, 'seconds': time.time() - t0}
        rec, ok = [], True
        for s in SYSTEMS:
            m = means(read_run(run_path(s, cond)))
            b = base[s]
            r = (m['typo'] - b['typo']) / (b['orig_of_typo'] - b['typo'])
            d = m['clean'] - b['clean']
            row[s] = {**m, 'recovery': r, 'clean_delta': d}
            rec.append(r)
            ok = ok and d >= -MAX_DROP
            os.remove(run_path(s, cond))
        row['score'], row['eligible'] = float(np.mean(rec)), bool(ok)
        print(json.dumps(row), flush=True)
        return row

    def dump():
        os.makedirs(RESULTS, exist_ok=True)
        json.dump(out, open(os.path.join(RESULTS, 'fuzzy_tuning.json'), 'w'), indent=1)

    for v, t, l in GRID[:args.max_configs]:
        if time.time() - t_start > BUDGET_S:
            out['stopped_early'] = True
            print('time budget reached, stopping the grid', flush=True)
            break
        out['grid'].append(evaluate(v, t, l))
        dump()
    eligible = [r for r in out['grid'] if r['eligible']]
    best = max(eligible or out['grid'], key=lambda r: r['score'])
    out['constraint_met'] = bool(eligible)
    out['choice'] = {k: best[k] for k in ('vectors', 'trigger', 'lam')}
    dump()
    out['always_ablation'] = evaluate(best['vectors'], 'always', best['lam'])
    dump()
    print('chosen', out['choice'], 'constraint met:', out['constraint_met'], flush=True)


if __name__ == '__main__':
    main()

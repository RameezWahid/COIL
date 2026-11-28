"""Mitigation 3 retry (lr 2e-5): choose between the half and final checkpoints on Dev only, by the same rule
and the same 200 Dev queries + typo variants as tune_fuzzy.py: highest mean MRR@10 recovery over COIL-tok and
COIL-full, among checkpoints whose clean-query MRR@10 drops by at most MAX_DROP on both. If neither qualifies,
the higher-scoring one is kept and constraint_met is false. Writes results/ft2_selection.json."""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coil_index import COILIndex  # noqa: E402
from coil_model import COILEncoder  # noqa: E402
from common import BIG, ENC_DIR, INDEX_DIR, RESULTS, RUNS, load_qrels, load_queries, load_variants, read_run, run_path  # noqa: E402
from evaluate import per_query  # noqa: E402
from perturb import TYPO_OPS  # noqa: E402
from run_baselines import coil_search_to_runs, encode_coil_queries  # noqa: E402
from tune_fuzzy import MAX_DROP, METRIC, SEED, SYSTEMS  # noqa: E402

N_DEV = 200
FT2 = os.path.join(BIG, 'kaggle_out/ft2')


def main():
    prev = os.environ.get('PREV_RUNS', RUNS)
    dev = sorted((q for q in load_queries() if q['set'] == 'dev'), key=lambda q: q['id'])
    clean = random.Random(SEED).sample(dev, N_DEV)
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
    index = COILIndex(INDEX_DIR, ENC_DIR)
    texts = [q['text'] for q in qs]
    rows = []
    for name in ('half', 'final'):
        cond = f'select_ft2_{name}_dev'
        coil_search_to_runs(index, ids, encode_coil_queries(texts, COILEncoder(os.path.join(FT2, name)).eval()), cond)
        row, rec, ok = {'ckpt': name}, [], True
        for s in SYSTEMS:
            m, b = means(read_run(run_path(s, cond))), base[s]
            r, d = (m['typo'] - b['typo']) / (b['orig_of_typo'] - b['typo']), m['clean'] - b['clean']
            row[s] = {**m, 'recovery': r, 'clean_delta': d}
            rec.append(r)
            ok = ok and d >= -MAX_DROP
            os.remove(run_path(s, cond))
        row['score'], row['eligible'] = float(np.mean(rec)), bool(ok)
        print(json.dumps(row), flush=True)
        rows.append(row)
    eligible = [r for r in rows if r['eligible']]
    best = max(eligible or rows, key=lambda r: r['score'])
    os.makedirs(RESULTS, exist_ok=True)
    json.dump({'n_dev': N_DEV, 'n_queries': len(qs), 'metric': METRIC, 'max_drop': MAX_DROP, 'base': base, 'rows': rows,
               'constraint_met': bool(eligible), 'choice': best['ckpt']},
              open(os.path.join(RESULTS, 'ft2_selection.json'), 'w'), indent=1)
    print('chosen', best['ckpt'], 'constraint met:', bool(eligible), flush=True)


if __name__ == '__main__':
    main()

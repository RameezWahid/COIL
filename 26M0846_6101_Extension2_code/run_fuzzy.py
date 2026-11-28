"""Mitigation 2 runs: COIL with fuzzy inverted-list matching."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from coil_index import COILIndex
from coil_model import COILEncoder
from common import CKPT, ENC_DIR, INDEX_DIR, RESULTS, load_queries, load_variants
from fuzzy import FuzzyExpander
from run_baselines import coil_search_to_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vectors', choices=['pooled', 'reencode'], required=True)
    ap.add_argument('--trigger', choices=['oov', 'rare', 'always'], default='rare')
    ap.add_argument('--lam', type=float, required=True)
    ap.add_argument('--sets', nargs='*', default=['dl19', 'dl20', 'dev'])
    args = ap.parse_args()

    qs = [q for q in load_queries() + load_variants() if q['set'] in args.sets]
    enc = COILEncoder(CKPT).eval()
    fx = FuzzyExpander(enc, args.vectors, args.trigger, args.lam)
    t0 = time.time()
    queries = [fx.build(q['text']) for q in qs]
    build_s = time.time() - t0
    name = f'fuzzy_{args.vectors}_{args.trigger}_l{args.lam:g}'
    if sorted(args.sets) != ['dev', 'dl19', 'dl20']:
        name += '_' + '-'.join(args.sets)
    coil_search_to_runs(COILIndex(INDEX_DIR, ENC_DIR), [q['id'] for q in qs], queries, name)
    os.makedirs(RESULTS, exist_ok=True)
    json.dump({**fx.stats, 'n_queries': len(qs), 'build_seconds': build_s, 'search_seconds': time.time() - t0 - build_s},
              open(os.path.join(RESULTS, f'{name}_stats.json'), 'w'), indent=1)
    print(name, fx.stats)


if __name__ == '__main__':
    main()

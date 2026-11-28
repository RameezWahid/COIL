"""Mitigation 1 runs: spell-correct every original and perturbed query, save the corrected texts"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import QDIR
from run_baselines import all_queries
from spellfix import build_symspell, correct


def corrected_queries(dictionary):
    path = os.path.join(QDIR, f'spell_{dictionary}.tsv')
    if not os.path.exists(path):
        ids, texts = all_queries()
        sym = build_symspell(dictionary)
        with open(path, 'w', newline='') as f:
            csv.writer(f, delimiter='\t').writerows((i, t, correct(t, sym)) for i, t in zip(ids, texts))
    rows = list(csv.reader(open(path), delimiter='\t'))
    return [r[0] for r in rows], [r[2] for r in rows]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dict', required=True, choices=['english', 'corpus'])
    ap.add_argument('systems', nargs='+', choices=['bm25', 'coil', 'dense'])
    args = ap.parse_args()
    import run_baselines as rb
    ids, texts = corrected_queries(args.dict)
    for system in args.systems:
        getattr(rb, f'run_{system}')(ids, texts, condition=f'spell_{args.dict}')

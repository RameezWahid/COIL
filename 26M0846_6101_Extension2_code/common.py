"""Shared paths and I/O: queries, variants, qrels, run files."""
import csv
import os
from collections import defaultdict

ROOT = os.environ['COIL_ROOT']
QDIR = os.path.join(ROOT, 'data/queries')
BIG = os.path.join(ROOT, 'data/big')
ENC_DIR = os.path.join(BIG, 'kaggle_out/encoded')
FT_DIR = os.path.join(BIG, 'kaggle_out/ft')
INDEX_DIR = os.path.join(BIG, 'coil_index')
RUNS = os.path.join(ROOT, 'runs')
RESULTS = os.path.join(ROOT, 'results')
CKPT = os.path.join(ROOT, 'data/ckpt/model-checkpoint')
RUN_DEPTH = 100


def load_queries():
    """Original queries: list of dicts {id, qid, set, text}."""
    rows = []
    for qset, qid, text in csv.reader(open(os.path.join(QDIR, 'queries.tsv')), delimiter='\t'):
        rows.append({'id': qid, 'qid': qid, 'set': qset, 'text': text})
    return rows


def load_variants():
    """Perturbed variants: list of dicts {id, qid, set, op, term_type, orig_word, new_word, text}."""
    keys = ['id', 'qid', 'set', 'op', 'term_type', 'orig_word', 'new_word', 'text']
    rows = []
    for name in ('variants.tsv', 'variants_real.tsv'):
        path = os.path.join(QDIR, name)
        if os.path.exists(path):
            rows += [dict(zip(keys, r)) for r in csv.reader(open(path), delimiter='\t')]
    return rows


def load_qrels():
    qrels = defaultdict(dict)
    for line in open(os.path.join(QDIR, 'qrels.tsv')):
        qid, _, pid, rel = line.split()
        qrels[qid][pid] = int(rel)
    return qrels


def write_run(path, run):
    """run: {query_id: (pids, scores)} with pids sorted best first."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for qid, (pids, scores) in run.items():
            for r, (p, s) in enumerate(zip(pids[:RUN_DEPTH], scores[:RUN_DEPTH]), 1):
                f.write(f'{qid}\t{p}\t{r}\t{float(s):.5f}\n')


def read_run(path):
    run = defaultdict(dict)
    for line in open(path):
        qid, pid, _, s = line.rstrip('\n').split('\t')
        run[qid][pid] = float(s)
    return run


def run_path(system, condition):
    return os.path.join(RUNS, system, f'{condition}.tsv')

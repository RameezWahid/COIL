"""Retrieve with BM25, COIL-tok, COIL-full and the dense baseline for every original query and"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import BIG, CKPT, ENC_DIR, INDEX_DIR, RESULTS, RUN_DEPTH, load_queries, load_variants, write_run

DENSE_MODEL = 'sentence-transformers/msmarco-bert-base-dot-v5'
BM25_K1, BM25_B = 0.9, 0.4


def all_queries():
    qs = load_queries() + load_variants()
    return [q['id'] for q in qs], [q['text'] for q in qs]


def run_bm25(ids, texts, condition='base'):
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(os.path.join(BIG, 'lucene/subset'))
    s.set_bm25(BM25_K1, BM25_B)
    hits = s.batch_search(texts, ids, k=RUN_DEPTH, threads=6)
    write_run_from_hits('bm25', condition, hits)


def write_run_from_hits(system, condition, hits):
    from common import run_path
    write_run(run_path(system, condition),
              {q: ([h.docid for h in hs], [h.score for h in hs]) for q, hs in hits.items()})


def encode_coil_queries(texts, enc=None):
    """COIL Query objects (one match group per query token position)."""
    from coil_index import Query
    from coil_model import COILEncoder, Q_MAX_LEN
    enc = enc or COILEncoder(CKPT).eval()
    out = []
    for s in range(0, len(texts), 256):
        for c, ids, reps in enc.encode(texts[s:s + 256], Q_MAX_LEN):
            out.append(Query(cls=c, groups=[[[(int(t), r, 1.0)]] for t, r in zip(ids, reps)]))
    return out


def coil_search_to_runs(index, ids, queries, condition, batch=64):
    from common import run_path
    tok_run, full_run = {}, {}
    t0 = time.time()
    for s in range(0, len(queries), batch):
        tr, fr = index.search(queries[s:s + batch], k=RUN_DEPTH)
        for i, (t, f) in zip(ids[s:s + batch], zip(tr, fr)):
            tok_run[i], full_run[i] = t, f
        print(f'  coil {s + batch}/{len(queries)} {time.time() - t0:.0f}s', flush=True)
    write_run(run_path('coil_tok', condition), tok_run)
    write_run(run_path('coil_full', condition), full_run)


def run_coil(ids, texts, condition='base'):
    from coil_index import COILIndex
    from coil_model import COILEncoder, Q_MAX_LEN
    enc = COILEncoder(CKPT).eval()
    n = enc.content_lengths(texts)
    os.makedirs(RESULTS, exist_ok=True)
    if condition == 'base':
        json.dump({'q_max_content_tokens': Q_MAX_LEN - 2, 'n_queries': len(texts),
                   'n_truncated': int((n > Q_MAX_LEN - 2).sum()),
                   'n_truncated_originals': int((n[[not ('|' in i) for i in ids]] > Q_MAX_LEN - 2).sum())},
                  open(os.path.join(RESULTS, 'query_truncation.json'), 'w'), indent=1)
    queries = encode_coil_queries(texts, enc)
    coil_search_to_runs(COILIndex(INDEX_DIR, ENC_DIR), ids, queries, condition)


def run_dense(ids, texts, condition='base'):
    from sentence_transformers import SentenceTransformer
    from common import run_path
    from coil_index import topk
    model = SentenceTransformer(DENSE_MODEL, device='cpu')
    qv = model.encode(texts, batch_size=128, convert_to_numpy=True).astype(np.float32)
    docs = np.load(os.path.join(ENC_DIR, 'dense.npy'))
    pids = np.load(os.path.join(ENC_DIR, 'pids.npy'))
    run = {}
    for s in range(0, len(ids), 512):
        sc = np.empty((len(qv[s:s + 512]), len(docs)), dtype=np.float32)
        for d in range(0, len(docs), 200_000):
            sc[:, d:d + 200_000] = qv[s:s + 512] @ docs[d:d + 200_000].astype(np.float32).T
        for i, row in zip(ids[s:s + 512], sc):
            run[i] = topk(row, RUN_DEPTH, pids)
    write_run(run_path('dense', condition), run)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('systems', nargs='+', choices=['bm25', 'coil', 'dense'])
    args = ap.parse_args()
    ids, texts = all_queries()
    for system in args.systems:
        t0 = time.time()
        globals()[f'run_{system}'](ids, texts)
        print(f'{system}: {time.time() - t0:.0f}s', flush=True)

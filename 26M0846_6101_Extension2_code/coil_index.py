"""COIL contextualized inverted lists built from the Kaggle encoding outputs, and search."""
import os
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

VOCAB_SIZE = 30522


def build_index(enc_dir: str, index_dir: str):
    os.makedirs(index_dir, exist_ok=True)
    offsets = np.load(os.path.join(enc_dir, 'coil_offsets.npy'))
    tok_ids = np.load(os.path.join(enc_dir, 'coil_tok_ids.npy'))
    reps = np.load(os.path.join(enc_dir, 'coil_tok_reps.npy'))
    n_pass = len(offsets) - 1
    doc_of_tok = np.repeat(np.arange(n_pass, dtype=np.int32), np.diff(offsets))
    perm = np.argsort(tok_ids, kind='stable')
    ptr = np.zeros(VOCAB_SIZE + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(tok_ids, minlength=VOCAB_SIZE))
    np.save(os.path.join(index_dir, 'ptr.npy'), ptr)
    np.save(os.path.join(index_dir, 'docs.npy'), doc_of_tok[perm])
    final, tmp = os.path.join(index_dir, 'reps.npy'), os.path.join(index_dir, 'reps.tmp')
    chunk = 1 << 22
    with open(tmp, 'wb') as f:
        np.lib.format.write_array_header_1_0(f, {'descr': np.lib.format.dtype_to_descr(reps.dtype),
                                                 'fortran_order': False, 'shape': reps.shape})
        for s in range(0, len(perm), chunk):
            f.write(reps[perm[s:s + chunk]].tobytes())
            f.flush()
            os.fsync(f.fileno())
    written = np.memmap(tmp, dtype=reps.dtype, mode='r', shape=reps.shape,
                        offset=os.path.getsize(tmp) - reps.size * reps.itemsize)
    probe = np.sort(np.random.default_rng(0).choice(len(perm), 100_000, replace=False))
    assert np.array_equal(np.asarray(written[probe]), reps[perm[probe]]), 'index verification failed'
    del written
    os.replace(tmp, final)


@dataclass
class Query:
    cls: np.ndarray
    groups: List[List[List[Tuple[int, np.ndarray, float]]]] = field(default_factory=list)


class COILIndex:
    def __init__(self, index_dir: str, enc_dir: str, in_memory=True):
        load = (lambda p: np.load(p)) if in_memory else (lambda p: np.load(p, mmap_mode='r'))
        self.ptr = np.load(os.path.join(index_dir, 'ptr.npy'))
        self.docs = load(os.path.join(index_dir, 'docs.npy'))
        self.reps = load(os.path.join(index_dir, 'reps.npy'))
        self.cls = load(os.path.join(enc_dir, 'coil_cls.npy'))
        self.pids = np.load(os.path.join(enc_dir, 'pids.npy'))
        self.n = len(self.pids)
        self._seg = {}

    def list_len(self, tok_id: int) -> int:
        return int(self.ptr[tok_id + 1] - self.ptr[tok_id])

    def _segments(self, tok_id):
        """(unique passage indices, segment starts) of a token's inverted list (cached)."""
        if tok_id not in self._seg:
            d = self.docs[self.ptr[tok_id]:self.ptr[tok_id + 1]]
            starts = np.concatenate([[0], np.flatnonzero(np.diff(d)) + 1])
            self._seg[tok_id] = (d[starts], starts)
        return self._seg[tok_id]

    def token_scores(self, tok_id: int, vec: np.ndarray):
        """(passage indices, max(0, max over the passage's mentions of vec . d_j)) for one token."""
        a, b = self.ptr[tok_id], self.ptr[tok_id + 1]
        if a == b:
            return None
        s = self.reps[a:b].astype(np.float32) @ vec.astype(np.float32)
        ud, starts = self._segments(tok_id)
        return ud, np.maximum(np.maximum.reduceat(s, starts), 0.0)

    def _add_terms(self, acc: np.ndarray, terms):
        for tok_id, vec, w in terms:
            r = self.token_scores(tok_id, vec)
            if r is not None:
                acc[r[0]] += w * r[1]

    def tok_score_vector(self, q: Query) -> np.ndarray:
        total = np.zeros(self.n, dtype=np.float32)
        for group in q.groups:
            if len(group) == 1:
                self._add_terms(total, group[0])
                continue
            best = np.zeros(self.n, dtype=np.float32)
            for alt in group:
                acc = np.zeros(self.n, dtype=np.float32)
                self._add_terms(acc, alt)
                np.maximum(best, acc, out=best)
            total += best
        return total

    def cls_scores(self, qcls: np.ndarray, chunk=200_000) -> np.ndarray:
        """[Q, N] CLS dot products for a batch of query CLS vectors."""
        qcls = np.atleast_2d(qcls).astype(np.float32)
        out = np.empty((len(qcls), self.n), dtype=np.float32)
        for s in range(0, self.n, chunk):
            out[:, s:s + chunk] = qcls @ self.cls[s:s + chunk].astype(np.float32).T
        return out

    def search(self, queries: List[Query], k=1000):
        """Returns (tok_run, full_run): lists of (pids [k], scores [k]) per query."""
        cls = self.cls_scores(np.stack([q.cls for q in queries]))
        tok_run, full_run = [], []
        for i, q in enumerate(queries):
            tok = self.tok_score_vector(q)
            tok_run.append(topk(tok, k, self.pids))
            full_run.append(topk(tok + cls[i], k, self.pids))
        return tok_run, full_run


def topk(scores: np.ndarray, k: int, pids: np.ndarray):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.lexsort((pids[idx], -scores[idx]))]
    return pids[idx], scores[idx]

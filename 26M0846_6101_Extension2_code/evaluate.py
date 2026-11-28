"""Metrics and the robustness summary."""
from collections import defaultdict

import ir_measures
import numpy as np
from ir_measures import R, RR, nDCG
from scipy.stats import ttest_rel

from common import load_qrels, load_queries, load_variants, read_run, run_path

MEASURES = {
    'dl': [nDCG @ 10, R(rel=2) @ 100, RR(rel=2) @ 10],
    'dev': [nDCG @ 10, R @ 100, RR @ 10],
}
NAMES = ['nDCG@10', 'R@100', 'MRR@10']
GROUP = {'dl19': 'dl', 'dl20': 'dl', 'dev': 'dev'}
MIN_GAP = 0.02


def per_query(run, qrels, id_to_qid, id_to_set):
    """{query_id: {metric_name: value}} for every id in id_to_qid (missing from run -> 0)."""
    out = {}
    for group, measures in MEASURES.items():
        ids = [i for i in id_to_qid if GROUP[id_to_set[i]] == group]
        sub_qrels = {i: qrels[id_to_qid[i]] for i in ids}
        sub_run = {i: run.get(i, {}) for i in ids}
        vals = defaultdict(dict)
        for m in ir_measures.iter_calc(measures, sub_qrels, sub_run):
            vals[m.query_id][NAMES[measures.index(m.measure)]] = m.value
        for i in ids:
            out[i] = {n: vals[i].get(n, 0.0) for n in NAMES}
    return out


class Evaluator:
    def __init__(self):
        self.qrels = load_qrels()
        self.queries = load_queries()
        self.variants = load_variants()
        self.id_to_qid = {q['id']: q['qid'] for q in self.queries + self.variants}
        self.id_to_set = {q['id']: q['set'] for q in self.queries + self.variants}

    def scores(self, system, condition):
        """Per-query metrics for originals and variants of one (system, condition) run."""
        return per_query(read_run(run_path(system, condition)), self.qrels, self.id_to_qid, self.id_to_set)

    def cells(self, sets=('dl19', 'dl20')):
        """Perturbation cells: (op, term_type) -> list of variant dicts restricted to `sets`."""
        c = defaultdict(list)
        for v in self.variants:
            if v['set'] in sets:
                c[(v['op'], v['term_type'])].append(v)
                c[(v['op'], 'all')].append(v)
                if v['op'] != 'real':
                    c[('typo' if v['op'] != 'inflect' else 'morph', v['term_type'])].append(v)
                    c[('typo' if v['op'] != 'inflect' else 'morph', 'all')].append(v)
        return c

    def robustness_table(self, system, condition, sets=('dl19', 'dl20'), metric='nDCG@10', base=None):
        """Rows per cell: n, orig, perturbed, retention; plus recovery when `base` (system, condition)"""
        s = self.scores(system, condition)
        b = self.scores(*base) if base else None
        rows = []
        for (op, tt), vs in sorted(self.cells(sets).items()):
            orig = np.array([s[v['qid']][metric] for v in vs])
            pert = np.array([s[v['id']][metric] for v in vs])
            row = {'op': op, 'term_type': tt, 'n': len(vs), 'orig': orig.mean(), 'pert': pert.mean(),
                   'retention': pert.mean() / orig.mean() if orig.mean() else np.nan}
            if b:
                b_orig = np.array([b[v['qid']][metric] for v in vs])
                b_pert = np.array([b[v['id']][metric] for v in vs])
                gap = b_orig.mean() - b_pert.mean()
                row.update(base_orig=b_orig.mean(), base_pert=b_pert.mean(),
                           base_retention=b_pert.mean() / b_orig.mean(),
                           retention=pert.mean() / b_orig.mean(),
                           recovery=(pert.mean() - b_pert.mean()) / gap if gap >= MIN_GAP else np.nan)
            rows.append(row)
        return rows

    def regression(self, system, condition, base, sets=('dl19', 'dl20'), metric='nDCG@10'):
        """Clean-query effect of a fix: mean(fix) - mean(base) on unperturbed queries + paired t-test."""
        s, b = self.scores(system, condition), self.scores(*base)
        ids = [q['id'] for q in self.queries if q['set'] in sets]
        x, y = np.array([s[i][metric] for i in ids]), np.array([b[i][metric] for i in ids])
        p = ttest_rel(x, y).pvalue if np.any(x != y) else 1.0
        return {'n': len(ids), 'base': y.mean(), 'fix': x.mean(), 'delta': x.mean() - y.mean(), 'p': p}

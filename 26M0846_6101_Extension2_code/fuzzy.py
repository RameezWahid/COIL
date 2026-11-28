"""Mitigation 2: fuzzy (edit-distance) matching in COIL's inverted-list lookup."""
import re

import numpy as np

from coil_index import Query
from coil_model import Q_MAX_LEN
from perturb import STOPWORDS
from spellfix import MIN_DF, build_symspell, corpus_word_df

from symspellpy import Verbosity

N_CAND = 3
RATIO = 100
MAX_ED = 2
ALPHA = re.compile(r'^[a-z]+$')


class FuzzyExpander:
    def __init__(self, enc, vectors='pooled', trigger='oov', lam=0.8):
        assert vectors in ('pooled', 'reencode') and trigger in ('oov', 'rare', 'always')
        self.enc, self.vectors, self.trigger, self.lam = enc, vectors, trigger, lam
        self.df = corpus_word_df()
        self.sym = build_symspell('corpus')
        self.tok = enc.tokenizer
        self.stats = {'words': 0, 'expanded': 0}

    def candidates(self, w):
        """Fuzzy candidates [(word, edit distance)] for query word w, [] if w is not triggered."""
        if not ALPHA.match(w):
            return []
        df = self.df.get(w, 0)
        if self.trigger == 'always' and (w in STOPWORDS or len(w) < 3):
            return []
        hits = [h for h in self.sym.lookup(w, Verbosity.ALL, max_edit_distance=MAX_ED) if h.term != w]
        if df >= MIN_DF:
            if self.trigger == 'oov':
                return []
            if self.trigger == 'rare':
                hits = [h for h in hits if h.count >= RATIO * df]
        hits.sort(key=lambda h: (h.distance, -h.count))
        return [(h.term, h.distance) for h in hits[:N_CAND]]

    def build(self, text: str) -> Query:
        b = self.tok(text, max_length=Q_MAX_LEN, truncation=True, return_offsets_mapping=True)
        word_ids, offs = b.word_ids(), b['offset_mapping']
        (cls, ids, reps), = self.enc.encode([text], Q_MAX_LEN)
        pos_words = word_ids[1:len(ids) + 1]
        groups, k = [], 0
        while k < len(ids):
            wid = pos_words[k]
            j = k
            while j < len(ids) and pos_words[j] == wid:
                j += 1
            literal = [(int(ids[p]), reps[p], 1.0) for p in range(k, j)]
            s, e = offs[1 + k][0], offs[j][1]
            word = text[s:e].lower()
            self.stats['words'] += 1
            cands = self.candidates(word)
            if not cands:
                groups += [[[t]] for t in literal]
            else:
                self.stats['expanded'] += 1
                alts = [literal]
                pooled = reps[k:j].mean(0)
                for c, d in cands:
                    w = self.lam ** d
                    if self.vectors == 'pooled':
                        c_ids = self.tok(c, add_special_tokens=False)['input_ids']
                        alts.append([(int(t), pooled, w) for t in c_ids])
                    else:
                        alts.append([(t, v, w) for t, v in self._reencoded(text, s, e, c)])
                groups.append(alts)
            k = j
        return Query(cls=cls, groups=groups)

    def _reencoded(self, text, s, e, c):
        """(token id, vector) of c's word-pieces inside the query re-encoded with text[s:e] -> c."""
        new = text[:s] + c + text[e:]
        b = self.tok(new, max_length=Q_MAX_LEN, truncation=True, return_offsets_mapping=True)
        (_, ids, reps), = self.enc.encode([new], Q_MAX_LEN)
        out = []
        for p, (a, z) in enumerate(b['offset_mapping'][1:len(ids) + 1]):
            if a >= s and z <= s + len(c) and z > a:
                out.append((int(ids[p]), reps[p]))
        return out or [(t, np.zeros_like(reps[0])) for t in self.tok(c, add_special_tokens=False)['input_ids']]

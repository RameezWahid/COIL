"""Mitigation 1: spell-checker correction of the query text before retrieval."""
import os
import re
from collections import Counter
from importlib import resources

from symspellpy import SymSpell, Verbosity

from common import BIG

WORD_RE = re.compile(r"[A-Za-z]+")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
MAX_ED = 2
MIN_DF = 5
WORD_DF = os.path.join(BIG, 'corpus/word_df.tsv')


def corpus_word_df():
    """{word: number of corpus passages containing it}, cached in data/big/corpus/word_df.tsv."""
    if not os.path.exists(WORD_DF):
        df = Counter()
        for line in open(os.path.join(BIG, 'corpus/corpus.tsv'), encoding='utf8'):
            df.update({w.lower() for w in WORD_RE.findall(line.split('\t', 1)[1])})
        with open(WORD_DF, 'w') as f:
            for w, c in df.most_common():
                f.write(f'{w}\t{c}\n')
    return {w: int(c) for w, c in (l.split('\t') for l in open(WORD_DF))}


def build_symspell(dictionary: str) -> SymSpell:
    sym = SymSpell(max_dictionary_edit_distance=MAX_ED, prefix_length=7)
    if dictionary == 'english':
        path = resources.files('symspellpy') / 'frequency_dictionary_en_82_765.txt'
        sym.load_dictionary(str(path), term_index=0, count_index=1)
    elif dictionary == 'corpus':
        for w, c in corpus_word_df().items():
            if c >= MIN_DF:
                sym.create_dictionary_entry(w, c)
    else:
        raise ValueError(dictionary)
    return sym


def correct(text: str, sym: SymSpell) -> str:
    def fix(m):
        w = m.group().lower()
        if not w.isalpha() or w in sym.words:
            return m.group()
        hits = sym.lookup(w, Verbosity.TOP, max_edit_distance=MAX_ED)
        return hits[0].term if hits else m.group()
    return TOKEN_RE.sub(fix, text)

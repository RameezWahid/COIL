"""Query perturbations: 5 typo operations (Zhuang & Zuccon 2021; reused by Sidiropoulos &"""
import hashlib
import os
import random
import re
import string

TYPO_OPS = ['insert', 'delete', 'substitute', 'swap', 'keyboard']
MORPH_OPS = ['inflect']
OPS = TYPO_OPS + MORPH_OPS
TERM_TYPES = ['content', 'stopword']

STOPWORDS = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stopwords_en.txt')).read().split())
WORD_RE = re.compile(r"[A-Za-z]+")
LETTERS = string.ascii_lowercase

_QWERTY_ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm']
KEYBOARD = {}
for r, row in enumerate(_QWERTY_ROWS):
    for c, ch in enumerate(row):
        nb = set()
        for dr in (-1, 0, 1):
            rr = r + dr
            if 0 <= rr < len(_QWERTY_ROWS):
                for dc in (-1, 0, 1):
                    cc = c + dc
                    if (dr or dc) and 0 <= cc < len(_QWERTY_ROWS[rr]):
                        nb.add(_QWERTY_ROWS[rr][cc])
        KEYBOARD[ch] = sorted(nb)


def rng_for(*parts) -> random.Random:
    h = hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def term_type(word: str):
    w = word.lower()
    if w in STOPWORDS:
        return 'stopword'
    if len(w) >= 3:
        return 'content'
    return None


def typo(word: str, op: str, rng: random.Random):
    w = word.lower()
    n = len(w)
    if op == 'insert':
        i = rng.randrange(n + 1)
        return w[:i] + rng.choice(LETTERS) + w[i:]
    if op == 'delete':
        if n < 2:
            return None
        i = rng.randrange(n)
        return w[:i] + w[i + 1:]
    if op == 'substitute':
        i = rng.randrange(n)
        return w[:i] + rng.choice([c for c in LETTERS if c != w[i]]) + w[i + 1:]
    if op == 'swap':
        pos = [i for i in range(n - 1) if w[i] != w[i + 1]]
        if not pos:
            return None
        i = rng.choice(pos)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == 'keyboard':
        i = rng.randrange(n)
        return w[:i] + rng.choice(KEYBOARD[w[i]]) + w[i + 1:]
    raise ValueError(op)


def inflections(word: str):
    """All inflected forms sharing a lemma with `word`, excluding `word` itself."""
    from lemminflect import getAllInflections, getAllLemmas
    w = word.lower()
    forms = set()
    for lemmas in getAllLemmas(w).values():
        for lemma in lemmas:
            for fs in getAllInflections(lemma).values():
                forms.update(f.lower() for f in fs)
    forms.discard(w)
    return sorted(f for f in forms if f.isalpha())


def perturb(qid: str, text: str, op: str, ttype: str):
    """Returns (new_text, orig_word, new_word) or None if the query has no eligible word."""
    rng = rng_for(qid, op, ttype)
    spans = [m for m in WORD_RE.finditer(text) if term_type(m.group()) == ttype]
    if op in MORPH_OPS:
        spans = [m for m in spans if inflections(m.group())]
    rng.shuffle(spans)
    for m in spans:
        orig = m.group()
        new = rng.choice(inflections(orig)) if op in MORPH_OPS else typo(orig, op, rng)
        if new and new != orig.lower():
            return text[:m.start()] + new + text[m.end():], orig, new
    return None

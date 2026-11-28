# Extension 2: Typo Robustness of COIL

COIL only scores a query token against the same word piece in a passage. A typo changes the word pieces
(`grow` -> `grow`, but `grwo` -> `gr ##wo`), so COIL searches the wrong inverted lists and the match is lost.
We measure the loss and test two fixes.

## Fixes

**Fix 1: spell-check before search** (`spellfix.py`, `run_spellfix.py`)
SymSpell (edit distance <= 2). A query word that is not in the dictionary is replaced by the closest
dictionary word; ties go to the more frequent word. The dictionary is every word that appears in at least
5 of the 1M passages. It is built from the corpus on the first run.

**Fix 2: fuzzy inverted-list lookup inside COIL** (`fuzzy.py`, `run_fuzzy.py`)
The query is not rewritten. A word that is rare (in fewer than 5 passages, or a similarly spelled word is
at least 100x more frequent) keeps its own match. COIL also searches the lists of up to 3 corpus words
within 2 edits, weighted 0.8 per edit, and takes the best match per passage. The guesses' vectors come
from re-encoding the query with the guess. `tune_fuzzy.py` chose the settings (re-encode, rare, 0.8) on
200 Dev queries only. DL19/DL20 were not used for tuning.

## Results (DL19+DL20, nDCG@10, content-word typos)

| | COIL-tok recovery | COIL-full recovery | Clean-query change |
|---|---|---|---|
| Fix 1, corpus dictionary | 75.5% | 70.2% | +0.001 |
| Fix 1, English dictionary | 31.8% | 8.2% | -0.141 (significant) |
| Fix 2, fuzzy lookup | 60.2% | 54.4% | +0.001 |

Recovery is the share of the lost score won back.

## Fine-tuning (tried, not included)

We fine-tuned COIL's query encoder on typo queries: a ranking loss plus a contrastive loss pulling each
typo query's CLS vector toward its clean version (Sidiropoulos & Kanoulas, 2022). The passage encoder
and the index were frozen. Learning rate 3e-6 gave -1.6% recovery. A retry at 2e-5 gave 1.1%. Clean
nDCG@10 dropped significantly (-0.017 and -0.022).

**Why it cannot work:** the tokenizer, which has no trainable weights, decides which inverted lists are
searched before the encoder runs. Training only changes the vectors. `gr ##wo` is still looked up in the
`gr` and `##wo` lists, which do not hold the relevant passage. That word's match score is zero whatever
the vectors are, so there is also no gradient to learn from. Training can only change the CLS vector and
the other words, and that costs clean-query quality.

**Why the code is not here:** it gives no recovery and hurts clean queries. The cause is structural, so
more training would not change this. Fixes 1 and 2 work because they act where the problem is: before
tokenization (Fix 1) or at list lookup (Fix 2).

## Files

| File | Purpose |
|---|---|
| `spellfix.py`, `run_spellfix.py` | Fix 1 |
| `fuzzy.py`, `tune_fuzzy.py`, `run_fuzzy.py` | Fix 2, its tuning, and its runs |
| `perturb.py`, `stopwords_en.txt` | typo / inflection variants (one word per variant) |
| `run_baselines.py` | BM25, COIL-tok, COIL-full, and dense runs without a fix |
| `evaluate.py` | nDCG@10, MRR@10, R@100, retention, recovery, paired t-test |

**Not included:** `coil_model.py` (COIL encoder that loads the authors' released checkpoint),
`coil_index.py` (COIL inverted index and scoring), and `common.py` (paths and data loaders).
They are standard COIL components from the original COIL code (Gao et al., 2021) and the base project.
This extension adds nothing new to them, and the scripts above import them from there.

## Run

Run from the COIL repo environment (`source ../COIL/env.sh`), which provides the COIL model and index
code, the 1M-passage index, the queries, and the checkpoint.

```
python run_baselines.py bm25 coil dense
python run_spellfix.py --dict corpus bm25 coil dense
python tune_fuzzy.py
python run_fuzzy.py --vectors reencode --trigger rare --lam 0.8
```

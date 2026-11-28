"""Mitigation 3 evaluation: COIL retrieval with a fine-tuned query encoder against the unchanged passage index.
  python src/run_ft.py                       ft/final, condition 'ft' (first run)
  python src/run_ft.py <ckpt_dir> <condition>
Writes runs/coil_{tok,full}/<condition>.tsv."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coil_index import COILIndex  # noqa: E402
from coil_model import COILEncoder  # noqa: E402
from common import ENC_DIR, FT_DIR, INDEX_DIR  # noqa: E402
from run_baselines import all_queries, coil_search_to_runs, encode_coil_queries  # noqa: E402

ckpt, condition = sys.argv[1:3] if len(sys.argv) == 3 else (os.path.join(FT_DIR, 'final'), 'ft')
ids, texts = all_queries()
queries = encode_coil_queries(texts, COILEncoder(ckpt).eval())
coil_search_to_runs(COILIndex(INDEX_DIR, ENC_DIR), ids, queries, condition)

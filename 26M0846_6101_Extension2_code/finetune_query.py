"""Mitigation 3: typo-robust contrastive fine-tuning of COIL's *query* encoder, adapted from
Sidiropoulos & Kanoulas (SIGIR 2022), "Analysing the Robustness of Dual Encoders for Dense
Retrieval Against Misspellings".

Their recipe: typo-aware data augmentation + a contrastive loss pulling a query and its misspelled
version together (other in-batch queries as negatives), on top of the usual ranking loss.
Adaptation to COIL (all deviations are listed in the report):
  * only a copy of the encoder used for queries is trained; the passage encoder is the frozen
    released checkpoint, so the 1M-passage index does not have to be re-encoded;
  * ranking loss = COIL's own training loss (Eq. 8): NLL of the positive among 1 positive + 7 BM25
    negatives per query plus all other in-batch passages, scored with s_full (Eq. 7);
    it is applied to both the clean query and its typo'd version (keeps clean-query quality);
  * contrastive loss on the CLS vectors (COIL's single-vector part, the analogue of the dual
    encoder's embedding), symmetric InfoNCE between clean and typo'd queries in the batch;
  * typos are generated with the same 5 operations as the evaluation (src/perturb.py) but on
    MS MARCO *train* queries, which are disjoint from the Dev / DL19 / DL20 evaluation queries.
    Morphological changes are not trained on (Sidiropoulos et al. train on typos only), so the
    inflection results measure generalisation.
Hyper-parameters follow the paper where it has them (lr 3e-6 range, AdamW, 0.1 warm-up, linear
decay, 8 queries x 8 passages, q len 16, p len 128).
"""
import argparse
import copy
import gzip
import io
import json
import os
import random
import sys
import time
import urllib.request

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coil_model import COILEncoder, P_MAX_LEN, Q_MAX_LEN  # noqa: E402
from perturb import TERM_TYPES, TYPO_OPS, perturb  # noqa: E402

TRAIN_URL = 'https://huggingface.co/datasets/Tevatron/msmarco-passage/resolve/main/train.jsonl.gz'


def load_train(n_queries, seed, path=None):
    """Stream Tevatron's MS MARCO train file (BM25 negatives) and keep a random ~half of the first
    records until n_queries are collected (the file is too large to hold in memory)."""
    rng = random.Random(seed)
    raw = open(path, 'rb') if path else urllib.request.urlopen(TRAIN_URL)
    out = []
    with gzip.open(io.BufferedReader(raw)) as f:
        for line in f:
            if rng.random() < 0.5:
                continue
            r = json.loads(line)
            if r['positive_passages'] and len(r['negative_passages']) >= 7:
                out.append((r['query_id'], r['query'], [p['text'] for p in r['positive_passages']],
                            [p['text'] for p in r['negative_passages']]))
                if len(out) == n_queries:
                    break
    return out


def typo_version(qid, text, rng):
    ops = TYPO_OPS[:]
    rng.shuffle(ops)
    for op in ops:
        for tt in rng.sample(TERM_TYPES, 2):
            res = perturb(f'train{qid}', text, op, tt)
            if res:
                return res[0]
    return text


def query_mask(batch):
    """Content positions of the query: drop [CLS] (position 0) and [SEP] (no_sep), keep no padding."""
    m = batch['attention_mask'].clone().float()
    m[:, 0] = 0
    m.scatter_(1, (batch['attention_mask'].sum(1, keepdim=True) - 1), 0)
    return m


def coil_scores(q_cls, q_reps, q_ids, q_mask, d_cls, d_reps, d_ids):
    """s_full for every (query, passage) pair in the batch: [Q, D] (COIL.compute_tok_score_cart)."""
    sim = torch.einsum('qld,pmd->qlpm', q_reps, d_reps)
    match = (q_ids[:, :, None, None] == d_ids[None, None]).float()
    tok = ((sim * match).max(-1).values * q_mask[:, :, None]).sum(1)
    return tok + q_cls @ d_cls.T


def info_nce(a, b, tau):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.T / tau
    labels = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def save(qenc, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    qenc.model.save_pretrained(out_dir)
    torch.save({'tok_proj.weight': qenc.tok_proj.weight, 'tok_proj.bias': qenc.tok_proj.bias,
                'cls_proj.weight': qenc.cls_proj.weight, 'cls_proj.bias': qenc.cls_proj.bias},
               os.path.join(out_dir, 'model.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train_file', default=None, help='local train.jsonl.gz (default: stream from HF)')
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--group', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-6)
    ap.add_argument('--warmup', type=float, default=0.1)
    ap.add_argument('--w_contrastive', type=float, default=1.0)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=6101)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_amp = dev == 'cuda'
    data = load_train(args.steps * args.batch, args.seed, args.train_file)
    print(f'{len(data)} training queries', flush=True)

    denc = COILEncoder(args.ckpt).to(dev).eval()               # frozen passage encoder
    for p in denc.parameters():
        p.requires_grad_(False)
    qenc = copy.deepcopy(denc).train()                          # trainable query encoder
    for p in qenc.parameters():
        p.requires_grad_(True)
    tok = denc.tokenizer

    opt = torch.optim.AdamW(qenc.parameters(), lr=args.lr, weight_decay=0.0)
    total = len(data) // args.batch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(1, args.warmup * total), max(0.0, (total - s) / (total * (1 - args.warmup)))))
    scaler = torch.amp.GradScaler(enabled=use_amp)
    rng = random.Random(args.seed)
    log, t0 = [], time.time()

    for step in range(total):
        rows = data[step * args.batch:(step + 1) * args.batch]
        clean = [r[1] for r in rows]
        typo = [typo_version(r[0], r[1], rng) for r in rows]
        psgs = []
        for r in rows:
            psgs += [rng.choice(r[2])] + rng.sample(r[3], args.group - 1)
        labels = torch.arange(len(rows), device=dev) * args.group

        with torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
            with torch.no_grad():
                db = {k: v.to(dev) for k, v in tok(psgs, max_length=P_MAX_LEN, truncation=True,
                                                    padding=True, return_tensors='pt').items()}
                d_cls, d_reps = denc(**db)
                d_ids = db['input_ids'].masked_fill(db['attention_mask'] == 0, -1)
            losses, cls_vecs = {}, {}
            for name, texts in (('clean', clean), ('typo', typo)):
                qb = {k: v.to(dev) for k, v in tok(texts, max_length=Q_MAX_LEN, truncation=True,
                                                    padding=True, return_tensors='pt').items()}
                q_cls, q_reps = qenc(**qb)
                s = coil_scores(q_cls.float(), q_reps.float(), qb['input_ids'], query_mask(qb),
                                d_cls.float(), d_reps.float(), d_ids)
                losses[name] = F.cross_entropy(s, labels)
                cls_vecs[name] = q_cls.float()
            losses['contrastive'] = info_nce(cls_vecs['typo'], cls_vecs['clean'], args.tau)
            loss = losses['clean'] + losses['typo'] + args.w_contrastive * losses['contrastive']

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(qenc.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 100 == 0 or step == total - 1:
            entry = {'step': step, 'sec': round(time.time() - t0, 1), 'lr': sched.get_last_lr()[0],
                     **{k: float(f'{v.item():.4g}') for k, v in losses.items()}}
            log.append(entry)
            print(entry, flush=True)
        if (step + 1) == total // 2:
            save(qenc, os.path.join(args.out, 'half'))

    save(qenc, os.path.join(args.out, 'final'))
    json.dump({'args': vars(args), 'log': log}, open(os.path.join(args.out, 'train_log.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

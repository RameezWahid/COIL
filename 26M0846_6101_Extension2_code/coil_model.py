"""Minimal COIL encoder matching luyug/COIL (modeling.py COIL.encode + run_marco.py --do_encode)."""
import os
from typing import List

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

Q_MAX_LEN = 16
P_MAX_LEN = 128


class COILEncoder(nn.Module):
    def __init__(self, ckpt_dir: str, tokenizer_name: str = 'bert-base-uncased'):
        super().__init__()
        self.model = AutoModel.from_pretrained(ckpt_dir, add_pooling_layer=False)
        extra = torch.load(os.path.join(ckpt_dir, 'model.pt'), map_location='cpu')
        tok_dim, cls_dim = extra['tok_proj.weight'].shape[0], extra['cls_proj.weight'].shape[0]
        self.tok_proj = nn.Linear(768, tok_dim)
        self.cls_proj = nn.Linear(768, cls_dim)
        self.tok_proj.load_state_dict({'weight': extra['tok_proj.weight'], 'bias': extra['tok_proj.bias']})
        self.cls_proj.load_state_dict({'weight': extra['cls_proj.weight'], 'bias': extra['cls_proj.bias']})
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    def forward(self, input_ids, attention_mask, token_type_ids):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask,
                       token_type_ids=token_type_ids, return_dict=True).last_hidden_state
        return self.cls_proj(h[:, 0]), self.tok_proj(h)

    def tokenize(self, texts: List[str], max_len: int):
        return self.tokenizer(texts, max_length=max_len, truncation=True, padding=True, return_tensors='pt')

    @torch.no_grad()
    def encode(self, texts: List[str], max_len: int):
        """Returns per-text (cls [cls_dim], token ids [n], token reps [n, tok_dim])."""
        batch = self.tokenize(texts, max_len)
        dev = next(self.parameters()).device
        batch = {k: v.to(dev) for k, v in batch.items()}
        cls, reps = self(**batch)
        cls, reps = cls.float().cpu().numpy(), reps.float().cpu().numpy()
        ids = batch['input_ids'].cpu().numpy()
        lens = batch['attention_mask'].sum(1).cpu().numpy()
        out = []
        for i in range(len(texts)):
            n = int(lens[i])
            out.append((cls[i], ids[i, 1:n - 1], reps[i, 1:n - 1]))
        return out

    def content_lengths(self, texts: List[str]) -> np.ndarray:
        """Untruncated number of word-piece tokens per text (to measure truncation at Q_MAX_LEN)."""
        return np.array([len(x) for x in self.tokenizer(texts, add_special_tokens=False)['input_ids']])

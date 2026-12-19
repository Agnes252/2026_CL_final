"""Shared helpers: config loading, frozen tokenizer wrapper, BPB evaluation."""
import json
import os
from dataclasses import dataclass

import torch

from .model import GPT, GPTConfig

BOS_ID = 1
EOS_ID = 2
PAD_ID = 3


def load_config(path):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_from_yaml(path):
    cfg = load_config(path)
    return GPT(GPTConfig(**{k: v for k, v in cfg["model"].items()}))


@dataclass
class Tokenizer:
    """Thin wrapper around the frozen SentencePiece model (vocab 24000).
    add_bos=True prepends BOS=1 as required by the training protocol."""

    path: str

    def __post_init__(self):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=self.path)

    def encode(self, text, add_bos=True, add_eos=False):
        ids = self.sp.encode(text)
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids, strip_bos=True):
        if strip_bos and ids and ids[0] == BOS_ID:
            ids = ids[1:]
        return self.sp.decode(ids)


def load_checkpoint(ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def eval_bpb(model, tokenizer, bpb_json_path, device="cpu", batch_docs=8, max_tokens=1024):
    """BPB = summed natural-log next-token loss / (ln(2) * summed UTF-8 bytes).
    Follows eval/manifest.json protocol; FP32, TF32 disabled.

    Alignment: column j holds input ids[j] and target ids[j+1] — same-column
    pairing, exactly like data.py training batches and model.forward's CE
    (fixed 2026-12: targets were previously written one column to the right,
    which scored a "copy the current token" task and inflated BPB).
    Long docs: windows of at most max_tokens+1 ids taken every max_tokens ids,
    so (ids[:-1], ids[1:]) per window scores every token exactly once and no
    window-boundary prediction is skipped."""
    docs = json.load(open(bpb_json_path, encoding="utf-8"))
    total_loss = 0.0
    total_bytes = 0
    for i in range(0, len(docs), batch_docs):
        chunk = docs[i:i + batch_docs]
        seqs, chunk_bytes = [], 0
        for d in chunk:
            ids = tokenizer.encode(d["text"], add_bos=True, add_eos=False)
            if len(ids) < 2:
                continue  # no scoreable token; exclude its bytes as well
            chunk_bytes += d["utf8_bytes"]
            if len(ids) <= max_tokens + 1:
                seqs.append(ids)
            else:
                # stride max_tokens, span max_tokens+1: the boundary prediction
                # (last input of one window -> first target of the next) is kept
                for s in range(0, len(ids) - 1, max_tokens):
                    seqs.append(ids[s:s + max_tokens + 1])
        if not seqs:
            continue
        max_pairs = max(len(s) for s in seqs) - 1
        x = torch.full((len(seqs), max_pairs), PAD_ID, dtype=torch.long, device=device)
        t = torch.full((len(seqs), max_pairs), -100, dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            x[r, :len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            t[r, :len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
        _, loss = model(x, t)
        # loss is the *mean* over non-ignored tokens -> recover the sum
        n = (t != -100).sum().item()
        total_loss += loss.item() * n
        total_bytes += chunk_bytes
    import math
    return total_loss / (math.log(2) * total_bytes)


def set_eval_precision():
    """Protocol: FP32; TF32 disabled."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

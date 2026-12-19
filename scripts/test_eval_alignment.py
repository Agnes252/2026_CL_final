"""Self-test for common.eval_bpb: input/target alignment and window coverage.

Builds documents whose ids are consecutive integers (BOS=1, tokens 2, 3, ...)
and a stub "model" that predicts `current_id + 1` with certainty. If eval_bpb
pairs inputs and targets on the same column and scores every token exactly
once (no window-boundary skips), the oracle yields bpb ~= 0. The pre-fix
implementation (targets shifted one column to the right + per-chunk windows)
fails both checks: it scores a "copy the current token" task and drops the
boundary targets, producing a large BPB and an under-count.

Run:  python -m scripts.test_eval_alignment
"""
import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.common import eval_bpb  # noqa: E402

VOCAB = 24000


class NextTokenOracle:
    """Deterministic stub: P(next = current+1) = 1; counts scored targets."""

    def __init__(self):
        self.scored = 0

    def __call__(self, x, t):
        B, T = x.shape
        logits = torch.full((B, T, VOCAB), -1e9)
        nxt = (x + 1) % VOCAB
        logits.scatter_(2, nxt.unsqueeze(-1), 1e9)
        loss = F.cross_entropy(logits.view(-1, VOCAB), t.view(-1),
                               ignore_index=-100)
        self.scored += int((t != -100).sum())
        return logits, loss


class FakeTokenizer:
    """Whitespace-separated integer ids; encode() mirrors the real wrapper."""

    def encode(self, text, add_bos=True, add_eos=False):
        ids = [int(s) for s in text.split()]
        return ([1] + ids) if add_bos else ids


def main():
    # 300 tokens (single window), 2500 (ragged tail window), 2048 (exact 2 windows)
    docs = [{"text": " ".join(str(v) for v in range(2, 2 + 300)), "utf8_bytes": 900},
            {"text": " ".join(str(v) for v in range(2, 2 + 2500)), "utf8_bytes": 7500},
            {"text": " ".join(str(v) for v in range(2, 2 + 2048)), "utf8_bytes": 6144}]
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "fake_bpb.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(docs, f)
        oracle = NextTokenOracle()
        bpb = eval_bpb(oracle, FakeTokenizer(), path, device="cpu", batch_docs=2)
    expected = sum(len(d["text"].split()) for d in docs)  # every token scored once
    print(f"bpb={bpb:.6f} scored_targets={oracle.scored} expected_targets={expected}")
    assert oracle.scored == expected, (
        f"coverage mismatch: scored {oracle.scored}, expected {expected} "
        "(window-boundary targets skipped?)")
    assert bpb < 1e-3, (
        f"misalignment: oracle BPB={bpb:.4f} (should be ~0 when the target "
        "sits on the same column as its input)")
    print("PASS: eval_bpb alignment + window coverage OK")


if __name__ == "__main__":
    main()

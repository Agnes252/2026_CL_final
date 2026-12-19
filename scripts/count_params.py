"""Verify parameter counts.
  baseline (MHA, 10 kv heads): must equal 91,686,016 exactly
  gqa (10 Q heads / 2 KV heads): 91,686,016 - 12*655,360 = 83,821,696

Param composition (baseline):
  wte + lm_head (untied)    2 * 24000*640        = 30,720,000
  per layer:
    attn: q,k,v,proj        4 * 640*640          =  1,638,400
    mlp: 640*2688 + 2688*640                     =  3,440,640
  12 layers                                       = 60,948,480
  24 pre-norm weights + final norm: 25 * 640      =     16,640
  12 * (q_norm 64 + k_norm 64)                    =      1,536
  TOTAL                                           = 91,686,016
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from src.model import GPT, GPTConfig

BASELINE = 91_686_016
GQA = 83_821_696


def report(config, expected, label):
    with torch.device("meta"):
        model = GPT(GPTConfig(**config))
    total = sum(p.numel() for p in model.parameters())
    per = {}
    for name, p in model.named_parameters():
        top = name.split(".")[0] if name.split(".")[0] in ("wte", "lm_head", "final_norm") \
            else ".".join(name.split(".")[:2])
        per[top] = per.get(top, 0) + p.numel()
    print(f"== {label} ==")
    for k in sorted(per):
        print(f"  {k:<14} {per[k]:>12,}")
    print(f"  {'TOTAL':<14} {total:>12,}  expected {expected:,}")
    ok = total == expected
    print("  PASS" if ok else "  FAIL - mismatch!")
    return ok, total


def main():
    base_cfg = dict(n_layer=12, n_embd=640, n_head=10, n_kv_head=10, head_dim=64,
                    ffn_hidden=2688, vocab_size=24000, sequence_len=1024)
    gqa_cfg = dict(base_cfg, n_kv_head=2)
    ok1, t1 = report(base_cfg, BASELINE, "baseline MHA (10 heads)")
    ok2, t2 = report(gqa_cfg, GQA, "gqa (10 Q / 2 KV)")
    # GQA savings must be exactly 12 * 655,360
    print(f"GQA saving per layer: {(t1 - t2) / 12:,.0f} (expected 655,360)")
    assert ok1 and ok2, "parameter count mismatch - do not start training!"
    print("All parameter checks passed.")


if __name__ == "__main__":
    main()

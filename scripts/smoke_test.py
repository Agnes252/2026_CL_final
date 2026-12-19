"""CPU smoke test: model forward/generate + data boundary rules.

Run: python -X utf8 -u scripts/smoke_test.py > _smoke_out.txt 2>&1
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import PretrainData  # noqa: E402
from src.model import GPT, GPTConfig  # noqa: E402

torch.manual_seed(0)
ok = True


def check(name, cond):
    global ok
    print(f"{'PASS' if cond else 'FAIL'} {name}")
    ok = ok and bool(cond)


# ---- 1. forward/backward on a random batch (tiny config for CPU speed) ----
cfg = GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=2, head_dim=16,
                ffn_hidden=128, vocab_size=24000, sequence_len=64,
                rope_theta=1e6, norm_eps=1e-6)
model = GPT(cfg)
x = torch.randint(0, 24000, (2, 32))
t = torch.randint(0, 24000, (2, 32))
t[0, 16:] = -100  # ignore_index path
logits, loss = model(x, t)
check("forward shapes", logits.shape == (2, 32, 24000) and loss.dim() == 0)
loss.backward()
grads = [p.grad is not None for p in model.parameters()]
check("backward grads", all(grads))
model.eval()
with torch.no_grad():
    logits2, _ = model(x)
check("eval deterministic", torch.allclose(logits, logits2))

# ---- 1b. GQA fallback (repeat_interleave) must match enable_gqa path ----
import src.model as _m
_gqa_orig = _m._HAS_SDPA_GQA
with torch.no_grad():
    ref, _ = model(x)
_m._HAS_SDPA_GQA = False
with torch.no_grad():
    fb, _ = model(x)
_m._HAS_SDPA_GQA = _gqa_orig
check("gqa fallback == enable_gqa", torch.allclose(ref, fb, atol=1e-5))

# ---- 2. generate with KV cache: incremental == full forward argmax ----
prompt = torch.randint(0, 24000, (1, 10))
full = model.generate(prompt.clone(), max_new_tokens=5, temperature=0.0)
check("generate greedy length", full.shape == (1, 15))
# greedy path must be deterministic across two runs
full2 = model.generate(prompt.clone(), max_new_tokens=5, temperature=0.0)
check("generate greedy deterministic", torch.equal(full, full2))
# sampling path runs without error and respects eos
samp = model.generate(prompt.clone(), max_new_tokens=5, temperature=1.0,
                      top_k=50, top_p=0.9, repetition_penalty=1.1,
                      generator=torch.Generator().manual_seed(1))
check("generate sampled length", samp.shape == (1, 15))
# batched generate
b = model.generate(prompt.repeat(3, 1), max_new_tokens=3, temperature=1.0,
                   generator=torch.Generator().manual_seed(2))
check("generate batched", b.shape == (3, 13))
# long prompt clamped to sequence_len tail: keep last 63 tokens, room for 1
long_prompt = torch.randint(0, 24000, (1, 80))
lp = model.generate(long_prompt, max_new_tokens=4, temperature=0.0)
check("generate long prompt", lp.shape[1] == 63 + 1)
# prefill KV-cache path consistency: cached logits == full-context logits
cache = __import__("src.model", fromlist=["KVCache"]).KVCache(cfg.n_layer)
seq = torch.randint(0, 24000, (1, 20))
cos = model.rope_cos[:, :20]
sin = model.rope_sin[:, :20]
xx = model.wte(seq)
for blk in model.blocks:
    xx = blk(xx, cos, sin, kv_cache=cache)
cached_logits = model.lm_head(model.final_norm(xx))
ref_logits, _ = model(seq)
check("kv-cache prefill == full forward",
      torch.allclose(cached_logits, ref_logits, atol=1e-4))

# ---- 3. data boundary rules on the real 5B pipeline ----
bin_path = os.path.join(ROOT, "..", "zh-baseline-5b-data", "pretrain", "train5b.bin")
order_path = os.path.join(ROOT, "..", "zh-baseline-5b-data", "pretrain",
                          "global_order5b.npy")
data = PretrainData(bin_path, order_path, seq_len=1024)
check("sequence count 4,882,813", data.n_seqs == 4_882_813)
check("last seq valid 512", data.last_valid == 512)

ins, tgts = data.encode_seqs(np.array([0], dtype=np.int64))
check("global pos 0 input is BOS", ins[0, 0] == 1)
tok0 = int(data.tokens[0])
check("pos 1 input = token[0]", ins[0, 1] == tok0)
check("seq0 target[0] = token[0]", tgts[0, 0] == tok0)
check("seq0 no ignore", (tgts[0] != -100).all())

# last sequence: only 512 valid targets, rest -100
ins_l, tgts_l = data.encode_seqs(np.array([data.n_seqs - 1], dtype=np.int64))
n_valid = int((tgts_l[0] != -100).sum())
check("last seq 512 valid targets", n_valid == 512)
check("last seq tail ignored", bool((tgts_l[0, 512:] == -100).all()))
# input at EOF is clamped to the last token, no crash / no OOB
check("last seq inputs in range", ins_l.max() < data.total_tokens)

# targets line up with raw tokens: target[j] = tokens[s*1024+j]
s = 12345
ins_s, tgts_s = data.encode_seqs(np.array([s], dtype=np.int64))
raw = data.tokens[s * 1024:(s + 1) * 1024].astype(np.int64)
check("targets == raw tokens window", np.array_equal(tgts_s[0], raw))
check("inputs == shifted raw", np.array_equal(ins_s[0, 1:], raw[:-1]))

print("ALL PASS" if ok else "SOME FAILURES")
sys.exit(0 if ok else 1)

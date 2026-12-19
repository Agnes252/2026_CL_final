"""
GPT model for the Chinese LM assignment (92M baseline / GQA variant).

Structure skeleton adapted from nanochat (https://github.com/karpathy/nanochat,
nanochat/gpt.py, Apache-2.0): Linear-with-dtype-cast, rotary embedding
precomputation + half-dim split application, GQA head mapping in
CausalSelfAttention. Assignment-specific code rewritten: MHA(10x64) /
GQA(10Q,2KV) config, GELU FFN 640-2688-640, Pre-RMSNorm with learnable
weight, QK-RMSNorm (per head-dim weight, eps=1e-6), RoPE theta=1e6,
init N(0,0.02), fp32 loss with ignore_index=-100, torch SDPA attention
instead of FlashAttention-3.
"""
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# SDPA GQA support (torch >= 2.5); fall back to explicit KV repeat otherwise.
try:
    _HAS_SDPA_GQA = "enable_gqa" in inspect.signature(
        F.scaled_dot_product_attention).parameters
except (TypeError, ValueError):
    _HAS_SDPA_GQA = False


@dataclass
class GPTConfig:
    n_layer: int = 12
    n_embd: int = 640
    n_head: int = 10
    n_kv_head: int = 10
    head_dim: int = 64
    ffn_hidden: int = 2688
    vocab_size: int = 24000
    sequence_len: int = 1024
    rope_theta: float = 1e6
    norm_eps: float = 1e-6


class Linear(nn.Linear):
    """nn.Linear that casts weights to the input dtype in forward.
    From nanochat/gpt.py: master weights stay fp32 for optimizer precision;
    matmuls run in the activation dtype (bf16 under autocast)."""

    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


class RMSNorm(nn.Module):
    """RMSNorm with learnable per-dim weight (eps=1e-6)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.to(x.dtype)).to(x.dtype)


def apply_rotary_emb(x, cos, sin):
    # Half-dim split rotation, adapted from nanochat/gpt.py (apply_rotary_emb).
    assert x.ndim == 4  # (B, T, H, D)
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], dim=3)


def precompute_rotary_embeddings(seq_len, head_dim, base=1e6, device=None):
    # Adapted from nanochat/gpt.py (_precompute_rotary_embeddings), base=1e6.
    device = device or "cpu"
    channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (base ** (channel_range / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    cos, sin = freqs.cos(), freqs.sin()
    # (1, T, 1, D/2) for broadcasting over (B, T, H, D)
    return cos[None, :, None, :], sin[None, :, None, :]


class CausalSelfAttention(nn.Module):
    """MHA (n_kv_head == n_head) or GQA (n_kv_head < n_head) attention with
    RoPE + QK-RMSNorm. GQA head mapping adapted from nanochat/gpt.py."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.head_dim
        assert config.n_embd == config.n_head * config.head_dim
        assert config.n_head % config.n_kv_head == 0
        self.n_embd = config.n_embd
        kv_dim = self.n_kv_head * self.head_dim
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, kv_dim, bias=False)
        self.c_v = Linear(self.n_embd, kv_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        # QK-RMSNorm: one per-dim weight per layer for Q and for K.
        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = self.q_norm(q)
        k = self.k_norm(k)
        # Activations are (B, T, H, D); SDPA expects (B, H, T, D).
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if kv_cache is None:
            if _HAS_SDPA_GQA:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                rep = self.n_head // self.n_kv_head
                k_exp = k.repeat_interleave(rep, dim=1)
                v_exp = v.repeat_interleave(rep, dim=1)
                y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        else:
            # KV-cache path (see GPT.generate): append new k/v, attend to all.
            k_all, v_all = kv_cache.append(self.layer_idx, k, v)
            rep = self.n_head // self.n_kv_head
            k_exp = k_all.repeat_interleave(rep, dim=1)
            v_exp = v_all.repeat_interleave(rep, dim=1)
            if T == 1:
                y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
            else:
                # Prefill: causal over the new block, full visibility of the past.
                T_past = k_all.size(2) - T
                tri = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
                full = torch.ones(T, T_past + T, device=x.device, dtype=torch.bool)
                full[:, T_past:] = tri  # rows = new queries, cols = all keys
                y = F.scaled_dot_product_attention(q, k_exp, v_exp,
                                                   attn_mask=full[None, None])
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.c_proj(y)


class MLP(nn.Module):
    """GELU FFN 640 -> 2688 -> 640, no bias (assignment spec)."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = Linear(config.n_embd, config.ffn_hidden, bias=False)
        self.c_proj = Linear(config.ffn_hidden, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x)
        return self.c_proj(x)


class Block(nn.Module):
    """Pre-RMSNorm block: x + attn(norm(x)); x + mlp(norm(x))
    (same structure as nanochat/gpt.py Block, minus its extra tricks)."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self.attn_norm = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.mlp_norm = RMSNorm(config.n_embd, eps=config.norm_eps)

    def forward(self, x, cos, sin, kv_cache=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, kv_cache)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class KVCache:
    """Simple per-layer KV cache; stores (B, H_kv, T_total, D)."""

    def __init__(self, n_layers):
        self.k = [None] * n_layers
        self.v = [None] * n_layers
        self.pos = 0

    def append(self, layer_idx, k, v):
        if self.k[layer_idx] is None:
            self.k[layer_idx] = k
            self.v[layer_idx] = v
        else:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k], dim=2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v], dim=2)
        self.pos = self.k[layer_idx].size(2)
        return self.k[layer_idx], self.v[layer_idx]


class GPT(nn.Module):
    """Decoder-only LM. Untied wte / lm_head. init N(0,0.02) with the
    GPT-2/nanochat residual-scaling trick on attn.c_proj and mlp.c_proj."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config, i) for i in range(config.n_layer)])
        self.final_norm = RMSNorm(config.n_embd, eps=config.norm_eps)
        # RoPE precomputed for the training length; generate() extends as needed.
        cos, sin = precompute_rotary_embeddings(
            config.sequence_len, config.head_dim, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        self._init_residual_scaling()

    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _init_residual_scaling(self):
        # GPT-2 / nanochat pattern: residual-out projections get
        # std / sqrt(2 * n_layer) to keep activation variance stable.
        std = 0.02 / (2 * self.config.n_layer) ** 0.5
        for name, p in self.named_parameters():
            if name.endswith("attn.c_proj.weight") or name.endswith("mlp.c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=std)

    def forward(self, idx, targets=None):
        # idx: (B, T) int64. Returns (logits, loss); loss is None without targets.
        B, T = idx.size()
        assert T <= self.config.sequence_len, \
            f"sequence length {T} > training length {self.config.sequence_len}"
        cos = self.rope_cos[:, :T]
        sin = self.rope_sin[:, :T]
        x = self.wte(idx)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.final_norm(x)
        logits = self.lm_head(x).float()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    def _rope_for(self, T, past_len, device):
        total = past_len + T
        if total <= self.rope_cos.size(1):
            cos = self.rope_cos[:, past_len:total].to(device)
            sin = self.rope_sin[:, past_len:total].to(device)
        else:  # beyond training length: recompute (extrapolation allowed)
            cos, sin = precompute_rotary_embeddings(
                total, self.config.head_dim, self.config.rope_theta, device)
            cos, sin = cos[:, past_len:total], sin[:, past_len:total]
        return cos, sin

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                 repetition_penalty=None, eos_id=2, generator=None):
        """Streaming generation with a KV cache (pattern from nanochat
        gpt.py L526-555, simplified). idx: (B, T)."""
        seq_len = self.config.sequence_len
        if idx.size(1) >= seq_len:  # keep the prompt tail if it is too long
            idx = idx[:, -(seq_len - 1):]
        max_new = min(max_new_tokens, seq_len - idx.size(1))
        cache = KVCache(self.config.n_layer)
        for step in range(max_new):
            chunk = idx if step == 0 else idx[:, -1:]
            cos, sin = self._rope_for(chunk.size(1), cache.pos, idx.device)
            x = self.wte(chunk)
            for block in self.blocks:
                x = block(x, cos, sin, kv_cache=cache)
            x = self.final_norm(x)
            logits = self.lm_head(x)[:, -1].float()
            if repetition_penalty is not None and repetition_penalty != 1.0:
                logits = _apply_repetition_penalty(logits, idx, repetition_penalty)
            if temperature == 0.0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-8)
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p is not None and top_p < 1.0:
                    logits = _top_p_filter(logits, top_p)
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, 1, generator=generator)
            idx = torch.cat([idx, next_tok], dim=1)
            if eos_id is not None and eos_id >= 0 and (next_tok == eos_id).all():
                break
        return idx


def _apply_repetition_penalty(logits, idx, penalty):
    # CTRL-style penalty: seen tokens get logits / penalty.
    for b in range(logits.size(0)):
        seen = torch.unique(idx[b])
        logits[b, seen] = logits[b, seen] / penalty
    return logits


def _top_p_filter(logits, top_p):
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = cum - probs > top_p  # keep tokens until cumulative prob exceeds top_p
    sorted_logits[remove] = -float("inf")
    out = torch.full_like(logits, -float("inf"))
    out.scatter_(1, sorted_idx, sorted_logits)
    return out


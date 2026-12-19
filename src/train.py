"""Pretraining loop for the 92M Chinese LM (baseline MHA + GQA variant).

Usage:
  python -m src.train --config configs/baseline.yaml --out runs/baseline
  python -m src.train --config configs/gqa.yaml --out runs/gqa --bench-only

Assignment spec: AdamW(0.9, 0.95, wd=0.1 on matrices), peak lr 1e-3 -> 1e-4
cosine with 1% warmup, grad clip 1.0, 5B tokens, BF16 autocast, single pass
over global_order5b.npy with resumable dataloader state.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.common import (Tokenizer, eval_bpb, load_config,  # noqa: E402
                        set_eval_precision)
from src.data import PretrainData, SequenceLoader  # noqa: E402
from src.model import GPT, GPTConfig  # noqa: E402

EXPECTED_PARAMS = {"baseline": 91_686_016, "gqa": 83_821_696}


def get_lr(step, total_steps, warmup_steps, lr, min_lr):
    # Linear warmup then cosine decay to min_lr.
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (1 + math.cos(math.pi * min(p, 1.0))) * (lr - min_lr)


def build_optimizer(model, lr, betas, eps, weight_decay):
    # Matrix params (ndim >= 2: Linear/Embedding weights) get wd=0.1;
    # vector params (norm weights) get wd=0.
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.ndim < 2]
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas), eps=eps)


def save_checkpoint(path, model, optimizer, step, loader, config_dict, metrics):
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "loader": loader.state_dict(),
        "config": config_dict,
        "metrics": metrics,
    }, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--out", default="runs/baseline")
    parser.add_argument("--device-batch", type=int, default=None,
                        help="sequences per micro-batch (default: all in one)")
    parser.add_argument("--total-batch-seqs", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="override total training tokens (default: 5B)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--amp", default=None, choices=[None, "bf16", "fp16", "fp32"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bench-only", action="store_true",
                        help="run a short timed benchmark instead of training")
    parser.add_argument("--bench-steps", type=int, default=50)
    parser.add_argument("--bench-warmup", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--curve-every", type=int, default=10000,
                        help="save a model-only eval snapshot every N steps "
                             "(0=off); re-score with src.eval_bpb to build the "
                             "valid-BPB curve")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--grad-clip", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))

    m_cfg = dict(cfg["model"])
    t_cfg = cfg["train"]
    d_cfg = cfg["data"]
    total_batch = args.total_batch_seqs or t_cfg.get("total_batch_seqs", 64)
    device_batch = args.device_batch or total_batch
    assert total_batch % device_batch == 0
    grad_accum = total_batch // device_batch
    amp = args.amp or t_cfg.get("amp", "bf16")
    lr = args.lr or t_cfg["lr"]
    min_lr = args.min_lr or t_cfg["min_lr"]
    grad_clip = args.grad_clip or t_cfg["grad_clip"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True  # training speed; eval is FP32
    torch.manual_seed(t_cfg.get("seed", 42))

    model = GPT(GPTConfig(**m_cfg)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    variant = os.path.splitext(os.path.basename(args.config))[0]
    expected = EXPECTED_PARAMS.get(variant)
    print(f"variant={variant} params={n_params:,} (expected {expected})")
    if expected is not None:
        assert n_params == expected, "parameter count mismatch!"

    data = PretrainData(resolve(d_cfg["bin"]), resolve(d_cfg["order"]),
                        seq_len=m_cfg["sequence_len"])
    loader = SequenceLoader(data, device_batch)
    seq_len = m_cfg["sequence_len"]
    tokens_per_step = total_batch * seq_len

    max_tokens = args.max_tokens or 5_000_000_000
    total_steps = args.max_steps or min(
        loader.n_batches() * grad_accum,
        math.ceil(max_tokens / tokens_per_step))
    warmup_steps = max(1, int(t_cfg.get("warmup_frac", 0.01) * total_steps))
    print(f"total_steps={total_steps} tokens/step={tokens_per_step:,} "
          f"warmup={warmup_steps} grad_accum={grad_accum} amp={amp} device={device}")

    optimizer = build_optimizer(model, lr, t_cfg["betas"], t_cfg["adam_eps"],
                                t_cfg["weight_decay"])
    step = 0
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    os.makedirs(args.out, exist_ok=True)
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        loader.load_state_dict(ck["loader"])
        step = ck["step"]
        print(f"resumed from {ckpt_path} at step {step}")

    use_amp = amp in ("bf16", "fp16")
    scaler = torch.cuda.amp.GradScaler(enabled=(amp == "fp16"))
    autocast_dtype = torch.bfloat16 if amp == "bf16" else torch.float16

    if args.bench_only:
        bench(model, loader, optimizer, grad_accum, use_amp, autocast_dtype,
              scaler, tokens_per_step, device, args)
        return

    tokenizer = Tokenizer(resolve(cfg["tokenizer"]["model"]))
    bpb_dev = os.path.join(resolve(d_cfg["eval_dir"]), "bpb", "fineweb2_dev.json")
    t_start = time.time()
    loss_accum = 0.0
    while step < total_steps:
        lr_now = get_lr(step, total_steps, warmup_steps, lr, min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            x, t = loader.next_batch(device)
            if use_amp:
                with torch.autocast(device_type=device.split(":")[0],
                                    dtype=autocast_dtype):
                    _, loss = model(x, t)
                    loss = loss / grad_accum
            else:
                _, loss = model(x, t)
                loss = loss / grad_accum
            scaler.scale(loss).backward() if amp == "fp16" else loss.backward()
            loss_accum += loss.item()
        if amp == "fp16":
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if amp == "fp16":
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        step += 1

        if step % args.log_every == 0 or step == total_steps:
            dt = time.time() - t_start
            t_start = time.time()
            tps = tokens_per_step * args.log_every / max(dt, 1e-9)
            rec = {"step": step, "loss": loss_accum, "lr": lr_now,
                   "tokens": step * tokens_per_step, "tokens_per_s": round(tps, 1)}
            print(json.dumps(rec, ensure_ascii=False))
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
            model.eval()
            set_eval_precision()  # protocol: FP32 with TF32 disabled for eval
            bpb = eval_bpb(model, tokenizer, bpb_dev, device=device)
            torch.backends.cuda.matmul.allow_tf32 = True  # restore training speed
            print(f"[val] step={step} bpb_dev={bpb:.4f}")
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "bpb_dev": bpb}) + "\n")
            model.train()
        if args.curve_every > 0 and (step % args.curve_every == 0 or step == total_steps):
            snap = os.path.join(args.out, "eval_ckpts", f"ckpt_step{step:06d}.pt")
            os.makedirs(os.path.dirname(snap), exist_ok=True)
            tmp = snap + ".tmp"
            torch.save({"model": model.state_dict(), "config": m_cfg, "step": step}, tmp)
            os.replace(tmp, snap)
            print(f"[curve] eval snapshot step={step} -> {snap}")
        if step % args.save_every == 0 or step == total_steps:
            save_checkpoint(ckpt_path, model, optimizer, step, loader, m_cfg, None)
            print(f"[ckpt] saved step={step} -> {ckpt_path}")
    print("training complete.")


def bench(model, loader, optimizer, grad_accum, use_amp, autocast_dtype, scaler,
          tokens_per_step, device, args):
    """Timed benchmark: tokens/s and estimated card-hours for 5B tokens."""
    model.train()
    for i in range(args.bench_warmup + args.bench_steps):
        if i == args.bench_warmup:
            torch.cuda.synchronize() if device.startswith("cuda") else None
            t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x, t = loader.next_batch(device)
            if use_amp:
                with torch.autocast(device_type=device.split(":")[0],
                                    dtype=autocast_dtype):
                    _, loss = model(x, t)
                    loss = loss / grad_accum
            else:
                _, loss = model(x, t)
                loss = loss / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.time() - t0
    tps = tokens_per_step * args.bench_steps / dt
    hours_5b = 5e9 / tps / 3600
    print(f"bench: {tps:,.0f} tokens/s | 5B tokens -> {hours_5b:.2f} GPU-hours "
          f"({hours_5b/24:.2f} GPU-days) | mem "
          f"{torch.cuda.max_memory_allocated()/2**30:.1f}GB" if device.startswith("cuda")
          else f"bench: {tps:,.0f} tokens/s (cpu)")


if __name__ == "__main__":
    main()


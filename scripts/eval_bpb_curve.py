"""Score the training-time eval snapshots with eval_bpb -> dev-BPB curve.

During training, src.train saves model-only snapshots to <run>/eval_ckpts/
ckpt_step*.pt every --curve-every steps (default 10000) plus the final full
checkpoint <run>/ckpt.pt.  This script scores each of them on the packaged
bpb dev sets (default: fineweb2_dev wikipedia_dev) and writes
<run>/bpb_curve.json:

  {"run": "runs/baseline", "tokens_per_step": 65536,
   "sets": ["fineweb2_dev", "wikipedia_dev"],
   "points": [{"step": 10000, "tokens": 655360000, "file": "...",
               "fineweb2_dev": 3.21, "wikipedia_dev": 3.54}, ...]}

Usage (GPU; run AFTER the eval_bench chain has finished to avoid contention):
  python scripts/eval_bpb_curve.py --run runs/baseline
  python scripts/eval_bpb_curve.py --run runs/gqa
Resume-safe: steps already present in bpb_curve.json are skipped, so the
script can simply be re-run after an interruption.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.common import Tokenizer, eval_bpb, load_config, set_eval_precision  # noqa: E402
from src.model import GPT, GPTConfig  # noqa: E402

SNAP_RE = re.compile(r"ckpt_step(\d+)\.pt$")


def load_model(path, device):
    """Model-only load: works for eval_ckpts snapshots and the full ckpt.pt
    (extra keys like optimizer/loader are simply ignored)."""
    ck = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, int(ck.get("step", -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir, e.g. runs/baseline")
    ap.add_argument("--sets", nargs="*",
                    default=["fineweb2_dev", "wikipedia_dev"],
                    choices=["fineweb2_dev", "fineweb2_test",
                             "wikipedia_dev", "wikipedia_test"])
    ap.add_argument("--config", default=None,
                    help="config yaml for data/tokenizer paths "
                         "(default: guessed from the run name)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--batch-docs", type=int, default=8)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="default: <run>/bpb_curve.json")
    ap.add_argument("--no-final", action="store_true",
                    help="skip the final full checkpoint ckpt.pt")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))

    cfg_path = args.config or ("configs/gqa.yaml"
                               if "gqa" in os.path.normpath(args.run)
                               else "configs/baseline.yaml")
    cfg = load_config(resolve(cfg_path))
    eval_dir = args.eval_dir or resolve(cfg["data"]["eval_dir"])
    tok_path = args.tokenizer or os.path.join(
        os.path.dirname(eval_dir), "tokenizer", "tokenizer.model")
    tokens_per_step = (cfg["train"]["total_batch_seqs"]
                       * cfg["model"]["sequence_len"])
    tokenizer = Tokenizer(tok_path)
    set_eval_precision()

    out_path = args.out or os.path.join(args.run, "bpb_curve.json")

    # Candidates: curve snapshots (step parsed from the filename) + final ckpt.
    snaps = []
    snap_dir = os.path.join(args.run, "eval_ckpts")
    for p in sorted(glob.glob(os.path.join(snap_dir, "ckpt_step*.pt"))):
        m = SNAP_RE.search(os.path.basename(p))
        if m:
            snaps.append((int(m.group(1)), p))
    snaps.sort()
    final = None if args.no_final else os.path.join(args.run, "ckpt.pt")
    if final is not None and not os.path.exists(final):
        final = None

    # Resume: keep points that already have every requested set scored.
    points = []
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            points = json.load(f).get("points", [])
    done = {p["step"] for p in points if all(s in p for s in args.sets)}
    snap_steps = {s for s, _ in snaps}

    print(f"[curve] run={args.run} sets={args.sets} "
          f"snapshots={len(snaps)} final={'yes' if final else 'no'} "
          f"already_done={len(done)}", flush=True)
    if not snaps and final is None:
        print("[curve] nothing to score: no eval_ckpts/*.pt and no ckpt.pt. "
              "If eval_ckpts/ is empty, training ran with --curve-every 0 "
              "(then the BPB curve is limited to the fineweb2_dev points in "
              "metrics.jsonl).", flush=True)

    def score(model, step, label):
        rec = {"step": step, "tokens": step * tokens_per_step, "file": label}
        for s in args.sets:
            path = os.path.join(eval_dir, "bpb", f"{s}.json")
            bpb = eval_bpb(model, tokenizer, path, device=args.device,
                           batch_docs=args.batch_docs)
            rec[s] = round(bpb, 6)
            print(f"  [{label}] {s}={bpb:.4f}", flush=True)
        points.append(rec)
        points.sort(key=lambda r: r["step"])
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"run": args.run, "tokens_per_step": tokens_per_step,
                       "sets": args.sets, "points": points}, f, indent=1)
        print(f"[curve] saved {len(points)} points -> {out_path}", flush=True)

    t0 = time.time()
    n_new = 0
    for step, path in snaps:
        if step in done or not os.path.exists(path):
            continue
        label = os.path.relpath(path, args.run)
        model, _ = load_model(path, args.device)
        score(model, step, label)
        n_new += 1
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if final is not None:
        model, step = load_model(final, args.device)
        if step not in done and step not in snap_steps:
            score(model, step, os.path.relpath(final, args.run))
            n_new += 1
        else:
            print(f"[curve] final ckpt step={step} already covered, skip",
                  flush=True)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    print(f"[curve] done: {n_new} new points in {(time.time() - t0) / 60:.1f} "
          f"min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""BPB evaluation on the packaged bpb jsons (protocol: FP32, TF32 disabled).

Usage:
  python -m src.eval_bpb --ckpt runs/baseline/ckpt.pt
  python -m src.eval_bpb --config configs/gqa.yaml            # untrained sanity
Options pick which sets: default = all four (fineweb2/wikipedia x dev/test).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.common import (Tokenizer, eval_bpb, load_checkpoint,  # noqa: E402
                        load_config, set_eval_precision)

DEFAULT_SETS = ["fineweb2_dev", "fineweb2_test", "wikipedia_dev", "wikipedia_test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint from training")
    ap.add_argument("--config", default=None, help="config yaml (if no ckpt)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--sets", nargs="*", default=None, choices=DEFAULT_SETS)
    ap.add_argument("--batch-docs", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="write results json here")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    set_eval_precision()

    if args.ckpt:
        model, ck = load_checkpoint(args.ckpt, device=args.device)
        cfg_path = args.config or os.path.join(root, "configs", "baseline.yaml")
        cfg = load_config(cfg_path)
        eval_dir = args.eval_dir or os.path.join(
            root, os.path.normpath(cfg["data"]["eval_dir"]))
        tok_path = args.tokenizer or os.path.join(
            os.path.dirname(eval_dir), "tokenizer", "tokenizer.model")
    else:
        assert args.config, "need --ckpt or --config"
        cfg = load_config(args.config)
        from src.common import model_from_yaml
        model = model_from_yaml(args.config).to(args.device)
        eval_dir = args.eval_dir or os.path.join(
            root, os.path.normpath(cfg["data"]["eval_dir"]))
        tok_path = args.tokenizer or os.path.join(
            os.path.dirname(eval_dir), "tokenizer", "tokenizer.model")

    tokenizer = Tokenizer(tok_path)
    sets = args.sets or DEFAULT_SETS
    results = {}
    for name in sets:
        path = os.path.join(eval_dir, "bpb", f"{name}.json")
        bpb = eval_bpb(model, tokenizer, path, device=args.device,
                       batch_docs=args.batch_docs)
        results[name] = bpb
        print(json.dumps({"set": name, "bpb": round(bpb, 6)}))
    if all(s in results for s in DEFAULT_SETS):
        results["mean_dev"] = (results["fineweb2_dev"] + results["wikipedia_dev"]) / 2
        results["mean_test"] = (results["fineweb2_test"] + results["wikipedia_test"]) / 2
        print(json.dumps({k: round(v, 6) for k, v in results.items()
                          if k.startswith("mean")}))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

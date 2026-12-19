"""Sample text from a checkpoint (greedy or temperature/top-k/top-p).

Usage:
  python -m src.sample --ckpt runs/baseline/ckpt.pt --prompt "春天的北京"
  python -m src.sample --ckpt runs/gqa/ckpt.pt --prompts-file prompts.txt --n 2

Human continuation eval (draft.md section 5: identical prefixes, params and
seed for both models; results land in results/samples_{baseline,gqa}.txt):
  python -m src.sample --ckpt runs/baseline/ckpt.pt --prompts-file scripts/prompts.txt \
      --temperature 0.65 --top-p 0.95 --repetition-penalty 1.1 --max-new-tokens 128 \
      --seed 42 --out results/samples_baseline.txt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.common import Tokenizer, load_checkpoint, load_config, EOS_ID  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--config", default=None, help="config yaml (if no ckpt)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompts-file", default=None,
                    help="one prompt per line (# comments ignored)")
    ap.add_argument("--n", type=int, default=1, help="samples per prompt")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None,
                    help="also write every sample to this file (utf-8); the file "
                         "header records ckpt + generation settings")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def resolve(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))

    if args.ckpt:
        model, ck = load_checkpoint(args.ckpt, device=args.device)
        cfg = load_config(args.config or os.path.join(root, "configs", "baseline.yaml"))
        tok_path = args.tokenizer or os.path.join(
            os.path.dirname(resolve(cfg["data"]["eval_dir"])),
            "tokenizer", "tokenizer.model")
    else:
        assert args.config, "need --ckpt or --config"
        cfg = load_config(args.config)
        from src.common import model_from_yaml
        model = model_from_yaml(args.config).to(args.device)
        tok_path = args.tokenizer or os.path.join(
            os.path.dirname(resolve(cfg["data"]["eval_dir"])),
            "tokenizer", "tokenizer.model")
    tokenizer = Tokenizer(tok_path)
    model.eval()

    if args.prompt:
        prompts = [args.prompt]
    elif args.prompts_file:
        with open(resolve(args.prompts_file), encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f
                       if ln.strip() and not ln.strip().startswith("#")]
    else:
        prompts = ["中国的首都是"]

    # Sampling RNG must live on the same device as the logits: a CPU generator
    # passed to torch.multinomial on CUDA tensors raises
    # "Expected a 'cuda' device generator for a 'cuda' tensor".
    gen = torch.Generator(device=torch.device(args.device)).manual_seed(args.seed)
    out_f = None
    if args.out:
        out_path = resolve(args.out)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        out_f = open(out_path, "w", encoding="utf-8")
        out_f.write(
            f"# ckpt: {args.ckpt}\n"
            f"# temperature={args.temperature} top_k={args.top_k} top_p={args.top_p}\n"
            f"# repetition_penalty={args.repetition_penalty} "
            f"max_new_tokens={args.max_new_tokens}\n"
            f"# seed={args.seed} n={args.n} device={args.device}\n\n")
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        x = torch.tensor([ids], dtype=torch.long, device=args.device)
        for i in range(args.n):
            out = model.generate(
                x.clone(), max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_id=EOS_ID, generator=gen if args.temperature > 0 else None)
            tail = out[0, len(ids):].tolist()  # continuation ids only
            if EOS_ID in tail:  # stop the shown text at the first EOS
                tail = tail[:tail.index(EOS_ID)]
            cont = tokenizer.decode(tail) if tail else "(empty: EOS right away)"
            block = (f"=== 前缀 [{i + 1}/{args.n}]\n{prompt}\n"
                     f"=== 续写\n{cont}\n")
            print(block)
            if out_f:
                out_f.write(block + "\n")
                out_f.flush()
    if out_f:
        out_f.close()
        print(f"saved: {resolve(args.out)}")


if __name__ == "__main__":
    main()

#!/bin/bash
# Sequential full evaluation: baseline bench -> GQA bench -> summary table.
# Run inside tmux:  bash scripts/run_eval_all.sh
# set -e + pipefail: if any python step exits non-zero, the chain stops
# (so a failed baseline eval will NOT kick off the GQA eval).
set -e -o pipefail
cd "$(dirname "$0")/.."   # repo root

stamp() { echo "=== [$(date '+%F %T')] $1 ==="; }

stamp "baseline eval start"
python -u -m src.eval_bench --ckpt runs/baseline/ckpt.pt --batch-rows 8 \
    --out results/bench_baseline.json 2>&1 | tee logs/eval_bench_baseline.log
stamp "baseline eval done"

stamp "gqa eval start"
python -u -m src.eval_bench --ckpt runs/gqa/ckpt.pt --batch-rows 8 \
    --out results/bench_gqa.json 2>&1 | tee logs/eval_bench_gqa.log
stamp "gqa eval done"

stamp "summarize"
python -u scripts/summarize.py \
    --bpb results/bpb_baseline.json results/bpb_gqa.json \
    --bench results/bench_baseline.json results/bench_gqa.json \
    --hours 5.3 5.2 --tps 343 350 \
    --out results/summary.md
stamp "ALL DONE -> results/summary.md"
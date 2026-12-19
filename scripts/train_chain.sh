#!/bin/bash
# 崩溃自动续跑 + baseline -> GQA 自动接力；配合 tmux 使用
set -uo pipefail
cd /root/zh-llm-cl

MAX_RETRY=30          # 连续失败次数上限（防止系统性错误无限循环）
RETRY_WAIT=60         # 每次重试前等待秒数
TOKENS=5_000_000_000

# 把 metrics.jsonl 截到 ckpt 实际保存的 step，避免续跑产生重复记录
sync_metrics () {
  python3 - "$1" <<'PY'
import json, os, sys, torch
out = sys.argv[1]
m = os.path.join(out, "metrics.jsonl")
if not os.path.exists(m):
    sys.exit(0)
step = torch.load(os.path.join(out, "ckpt.pt"), map_location="cpu")["step"] \
       if os.path.exists(os.path.join(out, "ckpt.pt")) else 0
keep = [l for l in open(m) if json.loads(l)["step"] <= step]
open(m, "w").writelines(keep)
print(f"[sync] {out}: metrics 截到 step {step}")
PY
}

run_with_retry () {
  local name=$1 config=$2 out=$3 log=$4 n=0
  sync_metrics "$out"
  while true; do
    if python -u -m src.train --config "$config" \
         --max-tokens "$TOKENS" --out "$out" \
         --save-every 2000 --eval-every 1000 --resume \
         2>&1 | tee -a "$log"; then
      echo "[$(date '+%F %T')] $name 训练完成" | tee -a "$log"
      return 0
    fi
    n=$((n+1))
    if [ "$n" -ge "$MAX_RETRY" ]; then
      echo "[$(date '+%F %T')] $name 连续失败 $MAX_RETRY 次，停止接力" | tee -a "$log"
      return 1
    fi
    echo "[$(date '+%F %T')] $name 异常退出(第 $n 次)，${RETRY_WAIT}s 后自动续跑" | tee -a "$log"
    sync_metrics "$out"
    sleep "$RETRY_WAIT"
  done
}

run_with_retry baseline configs/baseline.yaml runs/baseline runs/train_base.log \
&& run_with_retry gqa configs/gqa.yaml runs/gqa runs/train_gqa.log \
&& echo "[$(date '+%F %T')] baseline + GQA 全部完成" | tee -a runs/train_base.log

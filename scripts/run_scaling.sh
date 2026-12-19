#!/usr/bin/env bash
# Scaling experiment runner: MHA vs GQA at ~23M / ~38M scales from scratch,
# plus the main 92M runs reused as the largest scale point. Total wall-clock
# budget (train + eval) defaults to 8 h and is enforced inside
# scripts/run_scaling.py (see README "Scaling 实验" for the design).
#
# Usage (on the training server):
#   bash scripts/run_scaling.sh                      # full guarded pipeline
#   SCALING_BUDGET_H=6 bash scripts/run_scaling.sh   # tighter budget
#   SKIP_SMOKE=1 bash scripts/run_scaling.sh         # skip the smoke test
#   bash scripts/run_scaling.sh --with-token-axis    # add optional S1@0.5B pair
#   bash scripts/run_scaling.sh --dry-run            # print commands only
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
DATA_DIR="${SCALING_DATA_DIR:-../zh-baseline-5b-data}"

if [ ! -f "${DATA_DIR}/pretrain/train5b.bin" ]; then
  echo "ERROR: ${DATA_DIR}/pretrain/train5b.bin not found." >&2
  echo "       Put the data pack next to the repo or set SCALING_DATA_DIR." >&2
  exit 1
fi
if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
export PYTHONUNBUFFERED=1

echo "== [1/4] smoke test (21 assertions) =="
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  "$PY" scripts/smoke_test.py
else
  echo "skipped (SKIP_SMOKE=1)"
fi

echo "== [2/4] parameter-count check (formula + torch meta) =="
"$PY" scripts/run_scaling.py --check

echo "== [3/4] plan and time estimate =="
"$PY" scripts/run_scaling.py --plan

echo "== [4/4] guarded pipeline (budget ${SCALING_BUDGET_H:-8.0} h) =="
"$PY" scripts/run_scaling.py --phase all --budget-hours "${SCALING_BUDGET_H:-8.0}" "$@"

echo "done. summary: results/scale/scaling_summary.md"
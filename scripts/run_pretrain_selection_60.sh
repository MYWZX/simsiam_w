#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=1
python_bin="${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}"
if [[ "${1:-}" == run || "${1:-}" == preflight ]]; then
  mkdir -p run_logs
  exec flock -n run_logs/relation_modules_60_gpu1.lock "$python_bin" scripts/run_pretrain_selection_60.py "$@"
fi
exec "$python_bin" scripts/run_pretrain_selection_60.py "$@"

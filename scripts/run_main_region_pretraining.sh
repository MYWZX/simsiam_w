#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
python_bin="${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}"
if [[ "${1:-}" == run || "${1:-}" == preflight ]]; then
  mkdir -p run_logs
  exec flock -n run_logs/main_region_pretraining_v1.lock "$python_bin" scripts/run_main_region_pretraining.py "$@"
fi
exec "$python_bin" scripts/run_main_region_pretraining.py "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=1
python_bin="${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}"
case "${1:-}" in
  all|adapter|task|adapter050|adapter200|task050|task200|preflight)
    mkdir -p run_logs
    exec flock -n run_logs/relation_modules_60_gpu1.lock "$python_bin" scripts/run_align_balance.py "$@" ;;
  *) exec "$python_bin" scripts/run_align_balance.py "$@" ;;
esac

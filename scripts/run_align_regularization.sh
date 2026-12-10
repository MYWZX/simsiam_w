#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=1
python_bin="${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}"
case "${1:-}" in
  all|dropout|floor|drop000|drop020|floor1e7|floor5e7|preflight)
    mkdir -p run_logs
    exec flock -n run_logs/relation_modules_60_gpu1.lock "$python_bin" scripts/run_align_regularization.py "$@" ;;
  *) exec "$python_bin" scripts/run_align_regularization.py "$@" ;;
esac

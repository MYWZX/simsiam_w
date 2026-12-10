#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
python_bin="${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}"
case "${1:-}" in
  all|local|scores|preflight)
    mkdir -p run_logs
    exec flock -n run_logs/align_gate_inputs_gpu0.lock "$python_bin" scripts/run_align_gate_inputs.py "$@" ;;
  *) exec "$python_bin" scripts/run_align_gate_inputs.py "$@" ;;
esac

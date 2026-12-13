#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
python_bin="${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}"
action="${1:-}"
if [[ "$action" == run || "$action" == preflight ]]; then
  arm=""
  args=("$@")
  for ((i=0;i<${#args[@]};i++)); do
    if [[ "${args[i]}" == --arm && $((i+1)) -lt ${#args[@]} ]]; then arm="${args[i+1]}"; fi
  done
  case "$arm" in
    quality_dynamic) export CUDA_VISIBLE_DEVICES=0; lock=run_logs/align_gate_inputs_gpu0.lock ;;
    align_scalar) export CUDA_VISIBLE_DEVICES=1; lock=run_logs/relation_modules_60_gpu1.lock ;;
    *) echo 'Training requires --arm quality_dynamic (GPU0) or --arm align_scalar (GPU1)' >&2; exit 2 ;;
  esac
  mkdir -p run_logs
  exec flock -n "$lock" "$python_bin" scripts/run_score_fusion_swap60.py "$@"
fi
exec "$python_bin" scripts/run_score_fusion_swap60.py "$@"

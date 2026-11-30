#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
# Audit does not construct models or create diagnostic result directories.
bash scripts/run_semantic_rank_fit.sh audit "$@"
mkdir -p run_logs
launch_dir=$(mktemp -d "run_logs/semantic_rank_fit_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup bash scripts/run_semantic_rank_fit.sh run "$@" > "$launch_dir/console.log" 2>&1 < /dev/null &
echo "Inference only: PID=$! | GPU=${CUDA_VISIBLE_DEVICES:-default} | log=$launch_dir/console.log"
echo "Monitor: tail -f $launch_dir/console.log"

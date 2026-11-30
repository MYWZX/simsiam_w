#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
bash scripts/run_align_local_rank.sh preflight --continue "$@"
mkdir -p run_logs
launch_dir=$(mktemp -d "run_logs/align_local_rank_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup bash scripts/run_align_local_rank.sh run --continue "$@" > "$launch_dir/console.log" 2>&1 < /dev/null &
echo "PID=$! | GPU=${CUDA_VISIBLE_DEVICES:-default} | log=$launch_dir/console.log"
echo "Monitor: tail -f $launch_dir/console.log"

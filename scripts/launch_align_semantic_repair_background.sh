#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
variant="${1:-stats}"
if [[ "$variant" != stats && "$variant" != rank ]]; then
  echo 'Usage: launch_align_semantic_repair_background.sh stats|rank [runner options]' >&2
  exit 2
fi
shift "$(( $# > 0 ? 1 : 0 ))"
task_python="${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}"
"$task_python" -u scripts/run_align_semantic_repair.py preflight --variant "$variant" --continue "$@"
mkdir -p run_logs
launch_dir=$(mktemp -d "run_logs/semantic_repair_${variant}_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup "$task_python" -u scripts/run_align_semantic_repair.py run --variant "$variant" --continue "$@" \
  > "$launch_dir/console.log" 2>&1 < /dev/null &
echo "PID=$! | GPU=${CUDA_VISIBLE_DEVICES:-default} | log=$launch_dir/console.log"
echo "Monitor: tail -f $launch_dir/console.log"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
queue="${1:-direct}"
[[ "$queue" == direct || "$queue" == warm-chain || "$queue" == all ]] || { echo 'Usage: direct|warm-chain|all [options]' >&2; exit 2; }
shift "$(( $# > 0 ? 1 : 0 ))"
bash scripts/run_align_gradient_scope.sh preflight --queue "$queue" --continue "$@"
mkdir -p run_logs
launch_dir=$(mktemp -d "run_logs/align_gradient_${queue}_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup bash scripts/run_align_gradient_scope.sh "$queue" --continue "$@" > "$launch_dir/console.log" 2>&1 < /dev/null &
echo "PID=$! | GPU=${CUDA_VISIBLE_DEVICES:-default} | log=$launch_dir/console.log"
echo "Monitor: tail -f $launch_dir/console.log"

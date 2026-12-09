#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )); then echo 'This launcher runs all eight controls on GPU1; no arguments accepted' >&2; exit 2; fi
bash scripts/run_align_rank_shape.sh preflight
mkdir -p run_logs
log_dir=$(mktemp -d "run_logs/align_rank_shape_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup setsid bash scripts/run_align_rank_shape.sh all --continue > "$log_dir/console.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$log_dir/queue.pid"
printf 'GPU1 alignment-rank-shape queue PID=%s\nMonitor: tail -f %s/console.log\n' "$pid" "$log_dir"

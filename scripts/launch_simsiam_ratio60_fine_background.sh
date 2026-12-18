#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )); then echo 'No arguments; use stage runner for individual ratios' >&2; exit 2; fi
bash scripts/run_simsiam_ratio60_fine.sh preflight --continue
mkdir -p run_logs
log_dir=$(mktemp -d "run_logs/simsiam_ratio60_fine_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup setsid bash scripts/run_simsiam_ratio60_fine.sh run --continue > "$log_dir/console.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$log_dir/queue.pid"
printf 'GPU0 ratio-refinement PID=%s\nMonitor: tail -f %s/console.log\n' "$pid" "$log_dir"

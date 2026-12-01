#!/usr/bin/env bash
# One serial GPU0 queue, detached from the VS Code terminal.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 0 ]]; then echo 'No arguments; use the stage runner for individual stages' >&2; exit 2; fi
bash scripts/run_main_region_pretraining.sh preflight --continue
mkdir -p run_logs
log_dir=$(mktemp -d "run_logs/main_region_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup setsid bash scripts/run_main_region_pretraining.sh run --continue > "$log_dir/console.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$log_dir/queue.pid"
printf 'GPU0 serial queue PID=%s\nMonitor: tail -f %s/console.log\n' "$pid" "$log_dir"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 0 ]]; then echo 'No arguments; use the stage runner for individual datasets' >&2; exit 2; fi
bash scripts/run_pretrain_selection_60.sh preflight --continue
mkdir -p run_logs
log_dir=$(mktemp -d "run_logs/pretrain_selection_60_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup setsid bash scripts/run_pretrain_selection_60.sh run --continue > "$log_dir/console.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$log_dir/queue.pid"
printf 'GPU1 downstream-only queue PID=%s\nMonitor: tail -f %s/console.log\n' "$pid" "$log_dir"

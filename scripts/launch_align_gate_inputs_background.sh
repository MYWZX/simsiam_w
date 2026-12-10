#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )); then echo 'This launcher runs all four controls on GPU0; no arguments accepted' >&2; exit 2; fi
bash scripts/run_align_gate_inputs.sh preflight
mkdir -p run_logs
log_dir=$(mktemp -d "run_logs/align_gate_inputs_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup setsid bash scripts/run_align_gate_inputs.sh all --continue > "$log_dir/console.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$log_dir/queue.pid"
printf 'GPU0 alignment-gate-inputs queue PID=%s\nMonitor: tail -f %s/console.log\n' "$pid" "$log_dir"

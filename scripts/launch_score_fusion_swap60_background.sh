#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 ]]; then echo 'Specify quality_dynamic (GPU0) or align_scalar (GPU1)' >&2; exit 2; fi
arm="$1"
case "$arm" in quality_dynamic) gpu=0 ;; align_scalar) gpu=1 ;; *) echo 'Unknown arm' >&2; exit 2 ;; esac
bash scripts/run_score_fusion_swap60.sh preflight --arm "$arm" --continue
mkdir -p run_logs
log_dir=$(mktemp -d "run_logs/score_fusion_swap60_${arm}_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
nohup setsid bash scripts/run_score_fusion_swap60.sh run --arm "$arm" --continue > "$log_dir/console.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$log_dir/queue.pid"
printf 'GPU%s %s queue PID=%s\nMonitor: tail -f %s/console.log\n' "$gpu" "$arm" "$pid" "$log_dir"

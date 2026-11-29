#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}" -u scripts/run_align_semantic_repair.py "$@"

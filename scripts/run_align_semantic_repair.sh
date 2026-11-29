#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
exec "${ABLATION_PYTHON:-/home/sll/anaconda3/envs/WZX-AI/bin/python}" -u scripts/run_align_semantic_repair.py "$@"

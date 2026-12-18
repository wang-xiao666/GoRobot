#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
if [[ "${1:-}" == evaluate ]]; then export MUJOCO_GL="${MUJOCO_GL:-egl}"; fi
export OPENBLAS_NUM_THREADS=1
exec .venv/bin/python -m "nodes.assembly.$1" "${@:2}"

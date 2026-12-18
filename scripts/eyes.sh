#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYTHONPATH="$PWD"
if [[ "${1:-}" == learn ]]; then shift; exec ./scripts/bimanual.sh learn "$@"; fi
if [[ "${1:-}" == python ]]; then shift; exec .venv/bin/python "$@"; fi
exec .venv/bin/python -m "nodes.eyes.${1:-live}" "${@:2}"

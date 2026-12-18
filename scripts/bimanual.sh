#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_env.sh
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
module="${1:-video}"
case "$module" in
    view) module=video ;;
    learn) module=demonstrations ;;
    evaluate) module=verification ;;
    timing-learn) module=learn ;;
    timing-view) module=view ;;
    timing-evaluate) module=evaluate ;;
esac
exec .venv/bin/python -m "nodes.bimanual.$module" "${@:2}"

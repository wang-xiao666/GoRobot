#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/zed_env.sh
unset QT_PLUGIN_PATH
exec .venv/bin/python -m nodes.multiview.calibrate "$@"

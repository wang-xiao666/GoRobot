#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/scripts/zed_env.sh"
unset QT_PLUGIN_PATH  # OpenCV ships its own Qt runtime and platform plugin.
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$root/.venv/bin/python" -m nodes.zed2i.main "$@"

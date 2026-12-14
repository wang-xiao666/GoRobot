# Source this file before using pyzed, CMake or the SDK tools outside zed2i.sh.
export ZED_DIR="${ZED_DIR:-$HOME/.local/opt/zed-5.6.1}"
export PATH="$ZED_DIR/tools:$PATH"
export LD_LIBRARY_PATH="$ZED_DIR/lib:$ZED_DIR/dependencies/ai_dependencies/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_dir/scripts/gpu_env.sh"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$project_dir/.venv/lib/python3.10/site-packages/nvidia/cu13/lib:$project_dir/.deps/usr/lib/x86_64-linux-gnu"
export QT_PLUGIN_PATH="$project_dir/.deps/usr/lib/x86_64-linux-gnu/qt5/plugins${QT_PLUGIN_PATH:+:$QT_PLUGIN_PATH}"
unset project_dir

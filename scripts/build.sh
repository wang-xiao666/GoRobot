#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
args=()
if [[ -d .deps/usr ]]; then
  prefix="$PWD/.deps/usr"
  libs="$prefix/lib/$(gcc -print-multiarch)"
  export PKG_CONFIG_PATH="$libs/pkgconfig"
  export PKG_CONFIG_SYSROOT_DIR="$PWD/.deps"
  export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  args+=("-DCMAKE_PREFIX_PATH=$prefix" "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags")
fi
if [[ -x .venv/bin/python ]]; then
  args+=("-DPython3_EXECUTABLE=$PWD/.venv/bin/python")
fi
cmake -S . -B build -DAVIATOR_DEPENDENCY_JOBS="${JOBS:-6}" "${args[@]}" "$@"
cmake --build build --parallel "${JOBS:-6}"
# MuJoCo's installed RUNPATH is $ORIGIN. Keep private runtime dependencies beside it.
if [[ -d .deps/usr ]]; then
  for dep in libccd.so.2 libqhull_r.so.8.0 libtinyxml2.so.9; do
    if [[ -e "$libs/$dep" ]]; then
      cp -L "$libs/$dep" build/third_party/install/lib/
    fi
  done
fi

#!/usr/bin/env bash
# Own only the bus launched by this process, never attach to another robot's bus.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x build/bin/simulation || ! -x build/bin/aviator_bus ]]; then
  echo "请先运行 ./scripts/build.sh" >&2
  exit 1
fi
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  set -- --headless "$@"
fi
source scripts/gpu_env.sh
# Use Mesa only on hosts with a broken NVIDIA driver stack.
if [[ -e /dev/nvidia0 ]] && ! nvidia-smi -L >/dev/null 2>&1; then
  export __GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1
fi
buslog=$(mktemp)
bus=
sim=
cleanup() {
  trap - EXIT INT TERM
  for pid in "$sim" "$bus"; do
    if [[ -n "$pid" ]]; then
      kill -TERM "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  rm -f "$buslog"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
build/bin/aviator_bus --config config/system.yaml --lock-file "$PWD/build/gorobot-bus.lock" >"$buslog" 2>&1 &
bus=$!
for _ in {1..100}; do
  if grep -q 'READY input=' "$buslog" || ! kill -0 "$bus" 2>/dev/null; then break; fi
  sleep .05
done
cat "$buslog"
grep -q 'READY input=' "$buslog" || exit 1
if [[ "${GOROBOT_COCKPIT_CAMERA:-0}" != 1 ]]; then
  set -- --no-camera "$@"
fi
build/bin/simulation --config config/system.yaml "$@" &
sim=$!
wait -n -p finished "$sim" "$bus" || exit $?
[[ "$finished" == "$sim" ]]

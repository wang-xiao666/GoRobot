#!/usr/bin/env bash
# Start only the local simulation, retargeting and camera. Stop peers when a window closes.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  echo "请从图形桌面启动双窗口预览" >&2
  exit 1
fi
export GOROBOT_PAIRED_VIEW=1
unset GOROBOT_RECORDER
children=()
recorder=
tmp=$(mktemp -d)
log="$tmp/sim.log"
cleanup() {
  trap - EXIT
  trap '' INT TERM
  for pid in "${children[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  if [[ -n "$recorder" ]]; then kill -TERM "$recorder" 2>/dev/null || true; fi
  for pid in "${children[@]}"; do wait "$pid" 2>/dev/null || true; done
  if [[ -n "$recorder" ]]; then
    if wait "$recorder"; then
      echo "双窗录像已保存到 $session/paired.mp4" >&2
    else
      echo "录像未完整保存，请检查 $session" >&2
    fi
    rm -f "$session/ready"
  fi
  rm -f "$tmp/frames" "$tmp/sim.log"
  rmdir "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "${GOROBOT_RECORD:-1}" != 0 ]]; then
  root="${GOROBOT_RECORD_DIR:-$PWD/recordings}"
  mkdir -p "$root"
  session=$(mktemp -d "$root/$(date +%Y%m%d-%H%M%S)-XXXXXX")
  log="$session/sim.log"
  export GOROBOT_RECORDER="ipc://$tmp/frames"
  echo "正在录制两个窗口到 $session" >&2
  .venv/bin/python -m nodes.recording "$session" &
  recorder=$!
  until [[ -f "$session/ready" ]]; do
    kill -0 "$recorder" 2>/dev/null || exit 1
    sleep .05
  done
fi
: > "$log"
sim_args=(--retarget)
if [[ "${GOROBOT_FEEDFORWARD:-1}" == 0 ]]; then
  sim_args+=(--no-feedforward)
fi
./scripts/sim.sh "${sim_args[@]}" > >(tee "$log") 2>&1 &
sim=$!
children+=("$sim")
until grep -q 'vision control ready' "$log"; do
  kill -0 "$sim" 2>/dev/null || exit 1
  sleep .1
done
./scripts/retarget.sh --algorithm "${GOROBOT_ALGORITHM:-classic}" &
children+=("$!")
./scripts/zed2i.sh --show --no-preview "$@" &
children+=("$!")
wait -n "${children[@]}"

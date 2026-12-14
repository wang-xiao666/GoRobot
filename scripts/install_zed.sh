#!/usr/bin/env bash
# Ubuntu 22.04 x86_64, Python 3.10. No root permissions or system driver changes.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 10)'
sdk="$HOME/.local/opt/zed-5.6.1"
base=https://download.stereolabs.com/zedsdk
mkdir -p "$HOME/.local/opt" build/zed
download() {
  local url=$1 path=$2 sha=$3
  if [[ ! -f "$path" ]]; then
    wget -c "$url" -O "$path.partial"
    echo "$sha  $path.partial" | sha256sum --check
    mv "$path.partial" "$path"
  fi
  echo "$sha  $path" | sha256sum --check
}
if [[ ! -d "$sdk" ]]; then
  download "$base/5.6.1/cu13_trt10/ubuntu22" build/zed/sdk.run \
    41b90a75dcf8f5de587f9cdb651d6c84b10c85fdfb6ad3abfcbab9fcf0d176fb
  temp=$(mktemp -d "$HOME/.local/opt/.zed-install.XXXXXXXX")
  sh build/zed/sdk.run --nox11 --noexec --target "$temp/sdk"
  chmod -R go-w "$temp/sdk"
  chmod u+x "$temp/sdk"/tools/*
  mkdir -p "$temp/sdk/settings"
  mv -T "$temp/sdk" "$sdk"
  rmdir "$temp"
fi
whl=pyzed-5.6-cp310-cp310-linux_x86_64.whl
download "$base/5.6/whl/linux_x86_64/$whl" "build/zed/$whl" \
  797c50a90f9718e386ee120114a006ae57e9d0eb48b27b35ae11d6360dd993c9
uv pip install "build/zed/$whl" nvidia-cuda-runtime==13.0.96
source scripts/zed_env.sh
.venv/bin/python - <<'PY'
import pyzed.sl as sl
print("ZED SDK", sl.Camera.get_sdk_version())
assert sl.Camera.get_sdk_version() == "5.6.1"
if not sl.check_ai_model_status(sl.AI_MODELS.NEURAL_DEPTH)["optimized"]:
    print(sl.optimize_ai_model(sl.AI_MODELS.NEURAL_DEPTH))
print(sl.check_ai_model_status(sl.AI_MODELS.NEURAL_DEPTH))
PY

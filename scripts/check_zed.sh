#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/zed_env.sh
nvidia-smi --query-gpu=name,driver_version --format=csv || true
.venv/bin/python - <<'PY'
from pathlib import Path
from nodes.zed2i.capture import zed_devices
import pyzed.sl as sl
print("ZED SDK", sl.Camera.get_sdk_version())
print("NEURAL", sl.check_ai_model_status(sl.AI_MODELS.NEURAL_DEPTH))
print("SDK cameras", [(str(d.camera_model), str(d.camera_state)) for d in sl.Camera.get_device_list()])
for entry in Path("/sys/bus/usb/devices").glob("*/idVendor"):
    if entry.read_text().strip() != "2b03":
        continue
    base = entry.parent
    name = (base / "product").read_text().strip()
    print(base.name, name, (base / "speed").read_text().strip(), "Mbps")
devices = list(zed_devices())
if not devices:
    print("未找到 ZED 2i 视频接口。HID 是传感器接口，无法提供图像。")
    raise SystemExit(1)
for index, speed in devices:
    mode = "USB 3，尝试 SDK 深度" if speed >= 5000 else "USB 2，仅 UVC 左目"
    print(f"/dev/video{index}  {speed} Mbps  {mode}")
PY

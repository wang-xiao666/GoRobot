#!/usr/bin/env bash
# Grant only the active desktop user access to the ZED 2i HID sensor interface.
set -euo pipefail
pkexec /bin/sh -eu -c '
rule=/etc/udev/rules.d/71-gorobot-zed2i.rules
if [ ! -e "$rule" ]; then
  umask 022
  printf "%s\n" "SUBSYSTEM==\"usb\", ATTR{idVendor}==\"2b03\", ATTR{idProduct}==\"f881\", TAG+=\"uaccess\"" \
    "SUBSYSTEM==\"hidraw\", ATTRS{idVendor}==\"2b03\", ATTRS{idProduct}==\"f881\", TAG+=\"uaccess\"" >"$rule"
fi
udevadm control --reload-rules
udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=2b03 --attr-match=idProduct=f881
for h in /sys/class/hidraw/hidraw*; do
  if grep -q "HID_ID=0003:00002B03:0000F881" "$h/device/uevent" 2>/dev/null; then
    udevadm trigger --action=change "$h"
  fi
done
udevadm settle --timeout=10
'

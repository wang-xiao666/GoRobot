# If an Ubuntu update has replaced userspace libraries before reboot, use only
# cached libraries matching the currently loaded kernel driver, for this process.
if [[ -r /proc/driver/nvidia/version ]]; then
  loaded=$(awk '/NVRM version/ {for(i=1;i<=NF;i++) if($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/) {print $i;exit}}' /proc/driver/nvidia/version)
  cached="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.deps/nvidia-$loaded/usr/lib/x86_64-linux-gnu"
  if [[ -e "$cached/libcuda.so.$loaded" && ! -e "/usr/lib/x86_64-linux-gnu/libcuda.so.$loaded" ]]; then
    export LD_LIBRARY_PATH="$cached${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  unset loaded cached
fi

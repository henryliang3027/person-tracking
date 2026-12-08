#!/bin/bash
# Person detection -> tracking -> Re-ID -> gallery on the Novatek NT98800.
#   bash scripts/run_nt98800.sh                           # cameras in configs/nt98800.yaml (RTSP)
#   bash scripts/run_nt98800.sh --source a.mp4 b.mp4 --no-show    # H.264 files, headless
# Build native/nt98800/libnvtnpu.so first (scripts/setup_nt98800.sh).
# Any main.py option works. Uses the Novatek SDK GStreamer 1.24.10 in /usr/lib (not Ubuntu's 1.24.2).
DIR=$(dirname "$(readlink -f "$0")")/..   # repo root
export LD_LIBRARY_PATH=/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export GST_PLUGIN_SYSTEM_PATH=/usr/lib/gstreamer-1.0
export GST_PLUGIN_SCANNER=/usr/libexec/gstreamer-1.0/gst-plugin-scanner
export GST_REGISTRY=${GST_REGISTRY:-/root/.cache/gstreamer-1.0/registry-nvt.aarch64.bin}
# weston desktop (also when started from ssh): OpenCV's Qt5 window goes through weston's Xwayland (:0)
# unless --no-show is given
if [ -z "$WAYLAND_DISPLAY$DISPLAY" ] && systemctl -q is-active weston; then
  export DISPLAY=:0
fi
exec python3 "$DIR/main.py" --config "${CONFIG:-$DIR/configs/nt98800.yaml}" "$@"

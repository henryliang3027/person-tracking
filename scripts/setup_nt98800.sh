#!/bin/bash
# One-time setup of a Novatek NT98800 board (Ubuntu 24.04 aarch64 + Novatek BSP / SDK GStreamer 1.24.10):
# Python packages and native/nt98800/libnvtnpu.so.
#   bash scripts/setup_nt98800.sh            NVT_SDK=<dir with inc/{npu1,hdal,vos} and lib/libvos.a> (default /root/yolo_npu_app)
# Installs only Ubuntu-side packages (apt does not replace the Novatek GStreamer in /usr/lib).
set -euo pipefail
DIR=$(cd "$(dirname "$0")/.." && pwd)
export DEBIAN_FRONTEND=noninteractive
apt-get install -y --no-install-recommends python3-numpy python3-opencv python3-yaml python3-pip \
    gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0
# onnxruntime: CPU Re-ID fallback (configs/nt98800.yaml uses the NPU .bin); lap: faster ByteTrack assignment
pip3 install --break-system-packages onnxruntime lap
make -C "$DIR/native/nt98800" NVT_SDK="${NVT_SDK:-/root/yolo_npu_app}"
for f in /mnt/mtd/yolo26s_1920x960_ltrb_genio100.bin /mnt/mtd/reid_resnet50.bin; do
  [ -f "$f" ] || echo "missing model $f (see models/MODELS.md)"
done
echo "ready: bash scripts/run_nt98800.sh --source a.mp4 b.mp4 --no-cupola"

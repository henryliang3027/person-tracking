#!/bin/bash
# YOLO26 at the model's native input size (e.g. 1920x960) on the NT98800 NPU, shown on HDMI 1920x1080.
#   H.264 file --(HW decode + scale)--> NV12 WxH --> yolo26_npu (NPU + post-proc + draw) --> NV12 1920x1080 --> kmssink
# Usage: bash yolo26_hdmi.sh video.ts [model.bin] [fps]
#   env: CONF=0.5  CLS=0 (default: person only; CLS= for all 80 classes)  SMOOTH=1  CONTAIN=0.7 (0 = off)
#        LOG=/tmp/yolo26_det.log  PLANE=40.   A model whose file name contains "ltrb" automatically gets --ltrb.
#        bash yolo26_hdmi.sh stop      (stop and bring the weston desktop back)
if [ "$1" = stop ]; then
  pkill -x yolo26_npu; pkill -INT -x gst-launch-1.0; sleep 2; pkill -9 -x "yolo26_npu|gst-launch-1.0" 2>/dev/null
  # restart (not start): if weston survived, it still has to re-take the display from kmssink
  systemctl restart weston && echo "weston restarted"
  exit 0
fi
VIDEO=${1:?usage: bash $0 video.ts [model.bin] [fps]   |   bash $0 stop}
# default: raw l,t,r,b box output decoded on the CPU (much finer boxes after INT8), 100 Genio calib frames
MODEL=${2:-/mnt/mtd/yolo26s_1920x960_ltrb_genio100.bin}
FPS=${3:-15}
LABELS=${LABELS:-/mnt/mtd/coco_80_cls_label.txt}
CONF=${CONF:-0.5}
PLANE=${PLANE:-40}
LOG=${LOG:-/tmp/yolo26_det.log}
APP=$(dirname "$(readlink -f "$0")")/yolo26_npu
MW=${MW:-1920}; MH=${MH:-960}         # model input size
OW=1920; OH=1080                      # HDMI output

CLS=${CLS-0}                          # person only unless CLS is set (CLS= -> all classes)
EXTRA=""
[ -n "$CLS" ] && EXTRA+=" -k $CLS"
[ "${SMOOTH:-1}" = 0 ] && EXTRA+=" --no-smooth"
case "$(basename "$MODEL")" in *ltrb*) EXTRA+=" --ltrb" ;; esac   # model cut with --box ltrb
EXTRA+=" --contain ${CONTAIN:-0.7}"                                # drop boxes mostly inside another
case "$VIDEO" in *.mp4|*.mov) DEMUX=qtdemux ;; *) DEMUX=tsdemux ;; esac

# stop desktop / previous demos (kmssink needs the plane)
systemctl stop weston 2>/dev/null; systemctl stop ms7210-display 2>/dev/null
pkill -INT -x gst-launch-1.0; pkill -x yolo26_npu
for t in $(seq 20); do pgrep -x "weston|gst-launch-1.0|yolo26_npu" >/dev/null || break; sleep 0.5; done
pkill -9 -x "weston|gst-launch-1.0|yolo26_npu" 2>/dev/null; sleep 1

echo "video=$VIDEO model=$MODEL (${MW}x${MH}) fps=$FPS conf=$CONF $EXTRA  detections -> $LOG"
( nvtgst gst-launch-1.0 -q multifilesrc location="$VIDEO" loop=true ! $DEMUX ! h264parse ! v4l2h264dec ! v4l2convert \
      ! video/x-raw,format=NV12,width=$MW,height=$MH ! fdsink fd=1 2>/tmp/yolo26_in.log \
  | "$APP" -m "$MODEL" -l "$LABELS" -c "$CONF" $EXTRA --draw ${OW}x${OH} --log "$LOG" 2>/tmp/yolo26_app.log \
  | { sleep 2   # fdsrc reports EOS if it starts before the first frame is written
      nvtgst gst-launch-1.0 -q fdsrc fd=0 blocksize=$((OW * OH * 3 / 2)) \
      ! rawvideoparse format=nv12 width=$OW height=$OH framerate=$FPS/1 \
      ! kmssink driver-name=nvt-drm plane-id=$PLANE sync=true > /tmp/yolo26_out.log 2>&1; }
  echo "exit codes (decode / yolo26_npu / display): ${PIPESTATUS[*]}" >> /tmp/yolo26_app.log ) \
  < /dev/null > /dev/null 2>&1 &      # detach from the terminal / ssh session
disown
sleep 4
config_ms7210.sh ${OW}x${OH} > /dev/null 2>&1 && echo "MS7210 set ${OW}x${OH}"
sleep 2
if pgrep -x yolo26_npu > /dev/null; then
  echo "running. stats: tail -f /tmp/yolo26_app.log   stop + desktop back: bash $0 stop"
else
  echo "failed:"; for f in /tmp/yolo26_app.log /tmp/yolo26_in.log /tmp/yolo26_out.log; do echo "== $f"; tail -n 5 $f; done
  bash "$0" stop          # bring the desktop back
fi

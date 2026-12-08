"""Run the Genio .dla on every frame of a video (same GStreamer graph as genio.py, no leaky queues) and save
eval_map.py-style detections: npz with f<frame> -> (n, 5) x1 y1 x2 y2 score in source pixels."""
import sys
import time

import numpy as np

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from person_pipeline.backends.genio import decode_person, REG_MAX, NUM_CLASSES, STRIDES  # noqa: E402
from person_pipeline.capture import gst_parse_launch  # noqa: E402

video, model, iw, ih, src_w, src_h, out, dtype = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7]), sys.argv[7], sys.argv[8]
EVERY_FPS = int(sys.argv[9]) if len(sys.argv) > 9 else 6  # 30 = every frame
CONF = 0.01
heads_out = ",".join(f"{iw // s}:{ih // s}:{4 * REG_MAX + NUM_CLASSES}:1" for s in STRIDES)
pipe = (
    f'filesrc location="{video}" ! decodebin ! " + ("" if EVERY_FPS == 30 else f"videorate drop-only=true ! video/x-raw,framerate={EVERY_FPS}/1 ! ") + f"videoscale ! video/x-raw,width=1920,height=960 ! '
    f"videoconvert n-threads=4 ! videoscale ! video/x-raw,width={iw},height={ih},format=RGB ! tensor_converter ! "
    f"tensor_transform mode=transpose option=1:2:0:3 ! "
    + ("" if dtype == "uint8" else "tensor_transform mode=arithmetic option=typecast:float32,div:255.0 ! ")
    + f"tensor_filter framework=neuronsdk model={model} inputtype={dtype} input={iw}:{ih}:3:1 "
    f"outputtype=float32,float32,float32 output={heads_out} ! tensor_sink name=s sync=false"
)
import gi  # noqa: E402

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

res = {}


def on_data(sink, buf):
    heads = []
    for i in range(buf.n_memory()):
        ok, info = buf.peek_memory(i).map(Gst.MapFlags.READ)
        heads.append(np.frombuffer(info.data, np.float32).copy())
        buf.peek_memory(i).unmap(info)
    d = decode_person(heads, CONF, 0.7, src_w / iw, src_h / ih, (iw, ih))
    res[f"f{round(buf.pts * 30 / Gst.SECOND) + 1}"] = np.c_[d.xyxy, d.conf].astype(np.float32)  # 1-based frame number


p = gst_parse_launch(pipe)
p.get_by_name("s").connect("new-data", on_data)
t0 = time.time()
p.set_state(Gst.State.PLAYING)
msg = p.get_bus().timed_pop_filtered(Gst.CLOCK_TIME_NONE, Gst.MessageType.ERROR | Gst.MessageType.EOS)
if msg.type == Gst.MessageType.ERROR:
    print("error", msg.parse_error())
p.set_state(Gst.State.NULL)
np.savez_compressed(out, **res)
print(f"{video}: {len(res)} frames in {time.time() - t0:.0f}s -> {out}")

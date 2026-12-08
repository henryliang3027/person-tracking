"""Genio: fps of a YOLO .dla with the pipeline's preprocessing (1920x960 RGB in), on synthetic frames."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from person_pipeline.backends.genio import REG_MAX, NUM_CLASSES, STRIDES
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
Gst.init(None)
N = 300
for model, iw, ih, dtype in [("/py/NNstreamer/yolov8s_fp32.dla", 640, 640, "float32"),
                             ("/py/NNstreamer/yolov8s_1920_960_fp32.dla", 1920, 960, "float32"),
                             ("/py/NNstreamer/yolov8s_1920_960_int8.dla", 1920, 960, "uint8")]:
    heads = ",".join(f"{iw // s}:{ih // s}:{4 * REG_MAX + NUM_CLASSES}:1" for s in STRIDES)
    pipe = (f"videotestsrc num-buffers={N} pattern=solid-color ! video/x-raw,width=1920,height=960,format=RGB,framerate=30/1 ! "
            f"videoscale ! video/x-raw,width={iw},height={ih} ! tensor_converter ! tensor_transform mode=transpose option=1:2:0:3 ! "
            + ("" if dtype == "uint8" else "tensor_transform mode=arithmetic option=typecast:float32,div:255.0 ! ")
            + f"tensor_filter name=f framework=neuronsdk model={model} inputtype={dtype} input={iw}:{ih}:3:1 latency=1 "
            f"outputtype=float32,float32,float32 output={heads} ! tensor_sink name=s sync=false")
    p = Gst.parse_launch(pipe)
    n = [0, 0.0]
    def on(sink, buf):
        n[0] += 1
        if n[0] == 20: n[1] = time.perf_counter()  # skip warm-up
    p.get_by_name("s").connect("new-data", on)
    p.set_state(Gst.State.PLAYING)
    lat = []
    bus = p.get_bus()
    while True:
        m = bus.timed_pop_filtered(200 * Gst.MSECOND, Gst.MessageType.ERROR | Gst.MessageType.EOS)
        if n[0] > 20: lat.append(p.get_by_name("f").get_property("latency"))
        if m: break
    t = time.perf_counter() - n[1]
    print(m.type, n[0], (m.parse_error() if m.type == Gst.MessageType.ERROR else ""))
    p.set_state(Gst.State.NULL)
    inf = sorted(lat)[len(lat) // 2] / 1000 if lat else float("nan")
    print(f"{model.split('/')[-1]:32} in {iw}x{ih} {dtype:7}  model {inf:6.1f} ms ({1000/inf:5.1f} fps)   with preprocessing {(n[0]-20)/t:5.1f} fps", flush=True)

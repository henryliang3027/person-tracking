"""Cut an Ultralytics YOLO26 ONNX (exported with end2end=False) to two outputs for the NT98800 NPU.

  python cut_yolo26_nvt.py in.onnx out.onnx [--box decoded|ltrb]

  out0: class logits [1, NC, N]  (input of the final Sigmoid)
  out1: boxes        [1, 4,  N]
        --box decoded (default): cx, cy, w, h in model-input pixels (= /model.23/Mul_2).
                       Required by the Novatek nvtnpu YOLO26N plugin.
        --box ltrb   : raw l, t, r, b distances in grid units (= /model.23/Concat, before anchor decoding).
                       Much finer after INT8 quantisation (small value range); decode on the CPU:
                       x1 = (ax - l) * s, y1 = (ay - t) * s, x2 = (ax + r) * s, y2 = (ay + b) * s,
                       anchors (gx + 0.5, gy + 0.5) for strides 8, 16, 32 in that order (row-major).
                       Use with yolo26_npu --ltrb.
"""
import argparse, onnx
from onnx import shape_inference, utils

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('dst')
ap.add_argument('--box', choices=['decoded', 'ltrb'], default='decoded')
a = ap.parse_args()

m = shape_inference.infer_shapes(onnx.load(a.src))
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.value_info}
prod = {o: n for n in m.graph.node for o in n.output}
final = prod['output0']                       # Concat(decoded_box, sigmoid(cls))
box, cls_sig = final.input
cls = prod[cls_sig].input[0]                  # logits before Sigmoid
if a.box == 'ltrb':
    # walk back from the decoded box to the Concat that joins the 3 scales' raw box outputs
    stack, seen, raw = [box], set(), None
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or t in seen: continue
        seen.add(t)
        if n.op_type == 'Concat' and shapes.get(t, [0, 0])[1] == 4 and len(n.input) == 3:
            raw = t; break
        stack.extend(n.input)
    assert raw, 'raw box concat not found'
    box = raw
print('cls =', cls, shapes.get(cls))
print('box =', box, shapes.get(box), f'({a.box})')
assert shapes[cls][1] == 80 or shapes[cls][1] > 0
onnx.save(m, '/tmp/_inf.onnx')
utils.extract_model('/tmp/_inf.onnx', a.dst, ['images'], [cls, box])
o = onnx.load(a.dst)
for x in o.graph.output: print('OUT', x.name, [d.dim_value for d in x.type.tensor_type.shape.dim])

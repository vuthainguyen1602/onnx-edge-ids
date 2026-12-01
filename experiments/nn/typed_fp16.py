"""Write model_typed_fp16.onnx for every model dir: the folded scaler (Sub, Div) stays
float32, a Cast to float16 follows it, all later float weights are float16, and the
logit is cast back to float32. Built STRONGLY_TYPED, TensorRT must honour these types.

usage: typed_fp16.py <root>
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

KEEP32 = {"mean", "scale"}


def convert(src, dst):
    m = onnx.load(src)
    g = m.graph
    div = next(n for n in g.node if n.op_type == "Div")
    h32 = div.output[0]
    h16 = h32 + "_fp16"
    for n in g.node:
        n.input[:] = [h16 if i == h32 else i for i in n.input]
    g.node.insert(list(g.node).index(div) + 1, helper.make_node("Cast", [h32], [h16], to=TensorProto.FLOAT16))
    for i, init in enumerate(g.initializer):
        if init.data_type == TensorProto.FLOAT and init.name not in KEEP32:
            g.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name))
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == TensorProto.FLOAT:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float16)))
    out = g.output[0]
    last = next(n for n in g.node if out.name in n.output)
    last.output[:] = [out.name + "_fp16" if o == out.name else o for o in last.output]
    g.node.append(helper.make_node("Cast", [out.name + "_fp16"], [out.name], to=TensorProto.FLOAT))
    del g.value_info[:]
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def main():
    for d in sorted(p for p in Path(sys.argv[1]).iterdir() if (p / "model.onnx").exists()):
        convert(d / "model.onnx", d / "model_typed_fp16.onnx")
        try:
            import onnxruntime as ort
            x = np.load(d / "x_test.npy")[:4096]
            z = ort.InferenceSession(str(d / "model_typed_fp16.onnx"), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0][:, 0]
            ref = np.load(d / "ref_test.npy")[:4096]
            print(d.name, "ok; ORT CPU flips on 4096 rows:", int(((z > 0) != (ref > 0)).sum()),
                  "nonfinite:", int((~np.isfinite(z)).sum()))
        except Exception as e:  # ORT CPU may lack some fp16 kernels; TensorRT is the target
            print(d.name, "written; ORT CPU check skipped:", str(e).splitlines()[0][:100])


if __name__ == "__main__":
    main()

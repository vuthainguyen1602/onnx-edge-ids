"""Jetson ORT CPU on every model dir (run with a Python that has onnxruntime)."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

for d in sorted(p for p in Path(sys.argv[1]).iterdir() if (p / "model.onnx").exists()):
    s = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    for split in ("test", "probe"):
        x = np.load(d / f"x_{split}.npy")
        z = np.concatenate([s.run(None, {"x": x[i:i + 4096]})[0][:, 0] for i in range(0, len(x), 4096)])
        np.save(d / f"logit_{split}_jetson_ort_cpu.npy", z)
    print(d.name, "ort cpu done", flush=True)

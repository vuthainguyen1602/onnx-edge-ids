"""Run the exported MLP through ONNX Runtime execution providers; save logits per runtime.

usage: run_ort.py <dir> <tag> [cpu|coreml_gpu|coreml_all ...]
"""
import sys
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "coreml_gpu": [("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndGPU", "ModelFormat": "MLProgram"}),
                   "CPUExecutionProvider"],
    "coreml_all": [("CoreMLExecutionProvider", {"MLComputeUnits": "ALL", "ModelFormat": "MLProgram"}),
                   "CPUExecutionProvider"],
}
BATCH = 4096
STEM = os.environ.get("STEM", "test")  # x_<STEM>.npy -> logit_<prefix><name>.npy
PREFIX = "" if STEM == "test" else f"{STEM}_"


def main():
    d, tag, modes = Path(sys.argv[1]), sys.argv[2], sys.argv[3:] or ["cpu"]
    x = np.load(d / f"x_{STEM}.npy")
    for mode in modes:
        sess = ort.InferenceSession(str(d / "mlp_ids.onnx"), providers=PROVIDERS[mode])
        t = time.perf_counter()
        out = np.concatenate([sess.run(None, {"x": x[i:i + BATCH]})[0][:, 0] for i in range(0, len(x), BATCH)])
        dt = time.perf_counter() - t
        name = f"{tag}_ort_{mode}"
        np.save(d / f"logit_{PREFIX}{name}.npy", out.astype(np.float32))
        print(f"{name}: providers={sess.get_providers()} rows={len(out)} {dt:.2f}s")


if __name__ == "__main__":
    main()

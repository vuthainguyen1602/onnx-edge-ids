"""Mac: does the CoreML EP actually run the NN on the GPU, or fall back to the CPU?

CoreML gives no direct report of the compute unit it picked, so we compare outputs and time:
the same model under MLComputeUnits CPUOnly, CPUAndGPU and ALL. If CPUAndGPU is bit-identical
to CPUOnly on every input and no faster, the GPU claim cannot be made. ORT's profiler also says
which nodes CoreML took at all (the rest run on the CPU EP).

Writes results/nn/coreml_check.json.  usage: python experiments/nn/coreml_check.py [n_models]
"""
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

from analyze import ROOT

UNITS = ["CPUOnly", "CPUAndGPU", "ALL"]


def session(path, units):
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = os.path.join(tempfile.gettempdir(), "coreml_prof")
    prov = [("CoreMLExecutionProvider", {"MLComputeUnits": units, "ModelFormat": "MLProgram"}), "CPUExecutionProvider"]
    return ort.InferenceSession(str(path), so, providers=prov)


def run(s, x, batch=4096):
    t = time.perf_counter()
    z = np.concatenate([s.run(None, {"x": x[i:i + batch]})[0][:, 0] for i in range(0, len(x), batch)])
    return z, time.perf_counter() - t


def placement(s):
    prof = s.end_profiling()
    ev = json.loads(Path(prof).read_text()); Path(prof).unlink(missing_ok=True)
    seen = {e["name"]: e["args"].get("provider") for e in ev if e.get("cat") == "Node" and "provider" in e.get("args", {})}
    return dict(Counter(seen.values()))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    dirs = sorted(p for p in ROOT.iterdir() if (p / "model.onnx").exists())
    pick = [d for d in dirs if d.name.endswith("_s0")][:n]
    out = []
    for d in pick:
        x = np.load(d / "x_test.npy")[:100_000]
        r = {"model": d.name, "units": {}}
        base = None
        for u in UNITS:
            s = session(d / "model.onnx", u)
            run(s, x[:4096])  # warm-up
            z, sec = run(s, x)
            r["units"][u] = {"seconds": round(sec, 3), "placement": placement(s)}
            if base is None:
                base = z
            r["units"][u]["bit_identical_to_CPUOnly"] = bool(np.array_equal(z.view(np.uint32), base.view(np.uint32)))
            r["units"][u]["max_abs_diff_vs_CPUOnly"] = float(np.max(np.abs(z - base)))
        out.append(r)
        print(d.name, {u: (v["seconds"], v["bit_identical_to_CPUOnly"], v["placement"]) for u, v in r["units"].items()},
              flush=True)
    (ROOT / "coreml_check.json").write_text(json.dumps({"onnxruntime": ort.__version__, "models": out}, indent=1))


if __name__ == "__main__":
    main()

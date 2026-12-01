"""Jetson GPU runs that the first pass left out.

1. ONNX Runtime CUDA EP on every clean model, twice: with the provider's default (TF32 math
   allowed on Ampere) and with use_tf32=0. Node placement is read from ORT's profiler, so the
   result says which ops actually ran on the GPU.
2. Every seeded fault model (<dir>/faults/<fault>.onnx) through TensorRT (FP32 and TF32 by
   default) and through ORT CUDA (default), so the fault study is no longer ORT-CPU only.

Outputs (skipped when present, so the script can be re-run after an interruption):
  <dir>/logit_{test,probe}_jetson_ort_cuda.npy           clean model, ORT CUDA default
  <dir>/logit_{test,probe}_jetson_ort_cuda_notf32.npy    clean model, ORT CUDA use_tf32=0
  <dir>/logit_{test,probe}_jetson_ort_cuda[_notf32]_r<k>.npy  repeats k>0 (--ort-repeats)
  <dir>/faults/logit_{test,probe}_<fault>__trt_<mode>.npy
  <dir>/faults/logit_{test,probe}_<fault>__ort_cuda.npy
  <dir>/gpu_meta.json   versions, provider options accepted, op placement per session

usage (on the board, with a Python that has tensorrt and onnxruntime-gpu):
  python3 run_jetson_gpu.py <root> [--trt-modes fp32,tf32] [--ort-repeats N] [--skip-ort] [--skip-trt]
"""
import argparse
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

BATCH = 4096
ORT_VARIANTS = {"jetson_ort_cuda": {}, "jetson_ort_cuda_notf32": {"use_tf32": 0}}


# ---------------------------------------------------------------- ONNX Runtime CUDA

def ort_session(path, cuda_opts):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = os.path.join(tempfile.gettempdir(), "nn_gpu_prof")
    try:
        s = ort.InferenceSession(str(path), so, providers=[("CUDAExecutionProvider", cuda_opts),
                                                           "CPUExecutionProvider"])
        accepted = True
    except Exception as e:  # an option this ORT build does not know
        if not cuda_opts:
            raise
        print(f"  provider options {cuda_opts} rejected ({e}); not running this variant", flush=True)
        return None, False
    if "CUDAExecutionProvider" not in s.get_providers():
        raise RuntimeError(f"CUDA EP not active: {s.get_providers()}")
    return s, accepted


def ort_run(s, x):
    return np.concatenate([s.run(None, {"x": x[i:i + BATCH]})[0][:, 0] for i in range(0, len(x), BATCH)])


def placement(s):
    """op type -> provider counts, from the profiler's node events."""
    prof = s.end_profiling()
    events = json.loads(Path(prof).read_text())
    Path(prof).unlink(missing_ok=True)
    seen = {}
    for e in events:
        a = e.get("args", {})
        if e.get("cat") == "Node" and "provider" in a:
            seen[e["name"].rsplit("_kernel_time", 1)[0]] = (a.get("op_name", "?"), a["provider"])
    return {f"{op}@{prov}": n for (op, prov), n in Counter(seen.values()).items()}


def run_ort(d, xs, meta, repeats=1):
    """repeat 0 writes logit_<split>_<variant>.npy, repeat k>0 writes ..._<variant>_r<k>.npy,
    each from a fresh session so kernel selection is redone."""
    out = meta.setdefault("ort", {})
    for variant, opts in ORT_VARIANTS.items():
        for k in range(repeats):
            name = variant if k == 0 else f"{variant}_r{k}"
            if all((d / f"logit_{s}_{name}.npy").exists() for s in xs):
                continue
            s, ok = ort_session(d / "model.onnx", opts)
            out[name] = {"options": opts, "accepted": ok}
            if s is None:
                break
            t = time.perf_counter()
            for split, x in xs.items():
                np.save(d / f"logit_{split}_{name}.npy", ort_run(s, x))
            out[name]["placement"] = placement(s)
            out[name]["seconds"] = round(time.perf_counter() - t, 2)
            print(f"{d.name} {name} {out[name]['seconds']}s {out[name]['placement']}", flush=True)
    for f in sorted((d / "faults").glob("*.onnx")):
        tag = f"{f.stem}__ort_cuda"
        if all((d / "faults" / f"logit_{s}_{tag}.npy").exists() for s in xs):
            continue
        s, _ = ort_session(f, {})
        for split, x in xs.items():
            np.save(d / "faults" / f"logit_{split}_{tag}.npy", ort_run(s, x))
        meta.setdefault("fault_ort_cuda_placement", {})[f.stem] = placement(s)
        print(f"{d.name} {tag}", flush=True)


# ---------------------------------------------------------------- TensorRT on fault models

def run_trt(d, xs, modes, meta):
    import tensorrt as trt
    from run_jetson import build, run
    meta["tensorrt"] = trt.__version__
    calib = np.load(d / "x_calib.npy")
    for f in sorted((d / "faults").glob("*.onnx")):
        for mode in modes:
            tag = f"{f.stem}__trt_{mode}"
            if all((d / "faults" / f"logit_{s}_{tag}.npy").exists() for s in xs):
                continue
            t = time.perf_counter()
            eng = build(f, mode, xs["test"].shape[1], calib)
            for split, x in xs.items():
                np.save(d / "faults" / f"logit_{split}_{tag}.npy", run(eng, x))
            print(f"{d.name} {tag} {time.perf_counter() - t:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--trt-modes", default="fp32,tf32")
    ap.add_argument("--skip-ort", action="store_true")
    ap.add_argument("--skip-trt", action="store_true")
    ap.add_argument("--ort-repeats", type=int, default=1, help="fresh-session ORT CUDA runs per variant")
    a = ap.parse_args()
    modes = [m for m in a.trt_modes.split(",") if m]
    for d in sorted(p for p in a.root.iterdir() if (p / "model.onnx").exists()):
        xs = {s: np.load(d / f"x_{s}.npy") for s in ("test", "probe")}
        mp = d / "gpu_meta.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        if not a.skip_ort:
            import onnxruntime as ort
            meta["onnxruntime"] = ort.__version__
            run_ort(d, xs, meta, a.ort_repeats)
        if not a.skip_trt:
            run_trt(d, xs, modes, meta)
        mp.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

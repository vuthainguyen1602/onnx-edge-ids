"""exp51, board side: runtime outputs on the staged inputs of exp51_prepare.py.

  --numpy        NumPy traversal of the graph in float32 and float64 (edgeids.onnx_forest.raw_scores),
                 written as np32_score_<set>.npy / np64_score_<set>.npy (the margin, before any transform)
  --ort TAG      ONNX Runtime on model.onnx (probability of class 1) and model_margin.onnx (margin),
                 written as <TAG>_prob_<set>.npy / <TAG>_margin_<set>.npy
  --providers    comma list, e.g. CUDAExecutionProvider,CPUExecutionProvider; with CUDA the op placement
                 read from ORT's profiler goes to <TAG>_placement.json, so it shows what ran on the GPU

Sets: test (the dataset's x_test.npy), crossing, three. Existing outputs are skipped, so a rerun resumes.
Needs numpy and onnxruntime only (the `onnx` package is stubbed: only the graph loader uses it).
usage: python exp51_board.py <root> --numpy | --ort cpu123 | --ort cuda124 --providers CUDAExecutionProvider,CPUExecutionProvider
"""
import argparse
import json
import os
import pickle
import sys
import tempfile
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np

if "onnx" not in sys.modules:
    try:
        import onnx  # noqa: F401
    except ImportError:
        stub = types.ModuleType("onnx")
        stub.numpy_helper = types.ModuleType("onnx.numpy_helper")
        sys.modules["onnx"], sys.modules["onnx.numpy_helper"] = stub, stub.numpy_helper
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from edgeids.onnx_forest import raw_scores  # noqa: E402

BATCH = 50000


def inputs(model_dir):
    return {"test": np.load(model_dir.parent / "x_test.npy"),
            "crossing": np.load(model_dir / "probes_crossing.npy"),
            "three": np.load(model_dir / "probes_three.npy")}


def run_numpy(d):
    forest = pickle.loads((d / "forest.pkl").read_bytes())
    for s, x in inputs(d).items():
        for tag, dt in (("np32", np.float32), ("np64", np.float64)):
            out = d / f"{tag}_score_{s}.npy"
            if out.exists():
                continue
            t = time.perf_counter()
            np.save(out, np.concatenate([raw_scores(forest, x[i:i + BATCH], dt) for i in range(0, len(x), BATCH)]))
            print(f"{d.parent.name}/{d.name} {tag} {s} {len(x):,} rows {time.perf_counter() - t:.1f}s", flush=True)


def placement(sess):
    events = json.loads(Path(sess.end_profiling()).read_text())
    seen = {}
    for e in events:
        a = e.get("args", {})
        if e.get("cat") == "Node" and "provider" in a:
            seen[e["name"].rsplit("_kernel_time", 1)[0]] = (a.get("op_name", "?"), a["provider"])
    return {f"{op}@{prov}": n for (op, prov), n in Counter(seen.values()).items()}


def run_ort(d, tag, providers):
    import onnxruntime as ort
    meta = {"onnxruntime": ort.__version__, "providers_requested": providers, "graphs": {}}
    for graph, kind in (("model.onnx", "prob"), ("model_margin.onnx", "margin")):
        xs = inputs(d)
        if all((d / f"{tag}_{kind}_{s}.npy").exists() for s in xs):
            continue
        so = ort.SessionOptions()
        so.enable_profiling = "CUDAExecutionProvider" in providers
        so.profile_file_prefix = os.path.join(tempfile.gettempdir(), "exp51_prof")
        sess = ort.InferenceSession(str(d / graph), so, providers=providers)
        name = sess.get_inputs()[0].name
        outs = [o.name for o in sess.get_outputs()]
        col = outs.index("probabilities") if "probabilities" in outs else 1
        for s, x in xs.items():
            t = time.perf_counter()
            res = [np.asarray(sess.run(None, {name: x[i:i + BATCH]})[col]) for i in range(0, len(x), BATCH)]
            np.save(d / f"{tag}_{kind}_{s}.npy", np.concatenate(res)[:, -1])
            print(f"{d.parent.name}/{d.name} {tag} {kind} {s} {time.perf_counter() - t:.1f}s", flush=True)
        meta["graphs"][graph] = {"providers_active": sess.get_providers(),
                                 "placement": placement(sess) if so.enable_profiling else None}
    if meta["graphs"]:
        (d / f"{tag}_meta.json").write_text(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--numpy", action="store_true")
    ap.add_argument("--ort", default="")
    ap.add_argument("--providers", default="CPUExecutionProvider")
    a = ap.parse_args()
    dirs = sorted(p for p in a.root.glob("*/*") if (p / "forest.pkl").exists())
    for d in dirs:
        if a.ort:
            run_ort(d, a.ort, a.providers.split(","))
        if a.numpy:
            run_numpy(d)
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main()

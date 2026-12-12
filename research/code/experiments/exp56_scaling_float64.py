"""Does the crossing-pair gate still catch the float64 traversal on forests far larger than ours?

exp55 timed the shipped gate on synthetic random forests up to 3.0 million split nodes and found the
correct float32 NumPy engine in parity everywhere. This rebuilds the same forests (same data, seeds and
graph writer) and runs a faulty float64 traversal, and a float32 control, against ONNX Runtime on a
uniform sample of the crossing-pair probes (any failing probe fails the gate, so a sample can only
undercount). It records label flips and confidence deviations over the gate's 1e-5 tolerance.

    python exp56_scaling_float64.py
"""

import importlib.util
import json
import os
import sys
import tempfile
import time

import numpy as np

from edgeids.data import RESULTS
from edgeids.gates import TOL
from edgeids.onnx_forest import load_onnx_forest
from edgeids.runtime import numpy_probs, ort_probs

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, build_probes  # noqa: E402

_spec = importlib.util.spec_from_file_location("exp55", os.path.join(HERE, "exp55_gate_scaling.py"))
exp55 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp55)

SAMPLE = 200_000


def compare(p_ref, p):
    flips = int(((p_ref[:, 1] > 0.5) != (p[:, 1] > 0.5)).sum())
    dev = np.abs(p_ref.max(axis=1) - p.max(axis=1))
    return {"label_flips": flips, "confidence_deviations": int((dev > TOL).sum()), "max_deviation": float(dev.max()),
            "fails_gate": bool(flips or (dev > TOL).any())}


def main():
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    tmp = tempfile.mkdtemp()
    rows = []
    for name, trees, depth, feats, n in exp55.CONFIGS:
        x, y = make_classification(n_samples=n, n_features=feats, n_informative=min(feats, 20),
                                   weights=[0.85], flip_y=0.02, random_state=0)
        x = np.abs(x * 1000).astype(np.float32)
        scaler = StandardScaler().fit(x)
        rf = RandomForestClassifier(n_estimators=trees, max_depth=depth, n_jobs=-1, random_state=0)
        rf.fit(scaler.transform(x), y)
        path = os.path.join(tmp, f"{trees}_{depth}_{feats}.onnx")
        exp55.write_onnx(scaler, rf, feats, path)
        del rf
        probes = build_probes(path, CROSSING_VARIANTS)
        idx = np.sort(np.random.default_rng(0).choice(len(probes), min(SAMPLE, len(probes)), replace=False))
        sample = probes.rows[idx]
        forest = load_onnx_forest(path)
        p_ort = ort_probs(path, sample)
        t = time.perf_counter(); p64 = numpy_probs(forest, sample, np.float64); s64 = time.perf_counter() - t
        p32 = numpy_probs(forest, sample, np.float32)
        row = {"config": name, "trees": trees, "max_depth": depth, "features": feats,
               "internal_nodes": probes.internal_nodes, "probes": len(probes), "sampled": len(sample),
               "float64": compare(p_ort, p64), "float32": compare(p_ort, p32), "float64_seconds": round(s64, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    import onnxruntime
    with open(os.path.join(RESULTS, "exp56_scaling_float64.json"), "w") as f:
        json.dump({"onnxruntime": onnxruntime.__version__, "numpy": np.__version__, "tolerance": TOL,
                   "sample": SAMPLE, "configs": rows}, f, indent=1)


if __name__ == "__main__":
    main()

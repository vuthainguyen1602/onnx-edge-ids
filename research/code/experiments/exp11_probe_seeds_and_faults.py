"""Base-row seeds and six injected arithmetic faults, on the deployed forest.

(a) Redraws the probes' base rows with several seeds and once at the scaler offset (data-free).
(b) Compares six one-line faults of the float32 traversal with ONNX Runtime on probes and replay:
float64, float64_scaler, scaler_reordered, raw_thresholds, strict_less, decimal_thresholds.
Writes results/exp11_probe_seeds_and_faults.json.

    python research/code/experiments/exp11_probe_seeds_and_faults.py --data $DATA
"""

import argparse
import json
import os
import time

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS, load_test_split
from edgeids.faults import fault_labels
from edgeids.forest import load_forest, predict_lockstep
from edgeids.probes import artifact_probes
from edgeids.runtime import lockstep_labels, session_labels


def confidence_deltas(session, forests, probes, tolerance=1e-5, batch=20000):
    """Largest |P(class) - ONNX Runtime's| per traversal, and rows beyond the release gate's tolerance."""
    name = session.get_inputs()[0].name
    ref = np.concatenate([np.asarray(session.run(None, {name: probes[i:i + batch]})[1]) for i in range(0, len(probes), batch)])
    out = {}
    for key, forest in forests.items():
        scores = np.concatenate([predict_lockstep(forest, probes[i:i + 2000])[1] for i in range(0, len(probes), 2000)]).astype(np.float64)
        delta = np.abs(scores / scores.sum(axis=1, keepdims=True) - ref).max(axis=1)
        out[key] = {"max_delta": float(delta.max()), "rows_over_tolerance": int((delta > tolerance).sum()), "tolerance": tolerance}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="test_data.parquet directory")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(RESULTS, "exp11_probe_seeds_and_faults.json"))
    args = ap.parse_args()

    import onnxruntime as ort

    started = time.perf_counter()
    x, _, _ = load_test_split(args.data)
    npz = os.path.join(ARTIFACTS, "ids_rf_numpy.npz")
    f32, f64 = load_forest(npz, "float32"), load_forest(npz, "float64")
    session = ort.InferenceSession(os.path.join(ARTIFACTS, "ids_rf.onnx"), providers=["CPUExecutionProvider"])
    internal = np.flatnonzero(~f32.is_leaf)
    feat = f32.feature[internal]

    report = {"numpy": np.__version__, "onnxruntime": ort.__version__, "internal_nodes": int(len(internal)),
              "replay_rows": int(len(x))}

    # (a) base rows
    runs, probes0, ort0 = [], None, None
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        base = x[rng.choice(len(x), size=len(internal), replace=True)]
        probes = artifact_probes(f64, internal, feat, base)
        lab = session_labels(session, probes)
        r = {"seed": seed, "probes": int(len(probes)),
             "float32_flips": int((lockstep_labels(f32, probes) != lab).sum()),
             "float64_flips": int((lockstep_labels(f64, probes) != lab).sum())}
        runs.append(r)
        print("base rows", r, flush=True)
        if seed == 0:
            probes0, ort0 = probes, lab
    c = np.array([r["float64_flips"] for r in runs])
    base = np.repeat(f32.offset.reshape(1, -1), len(internal), axis=0)
    probes = artifact_probes(f64, internal, feat, base)
    lab = session_labels(session, probes)
    conf = confidence_deltas(session, {"float32": f32, "float64": f64}, probes)
    report["base_rows"] = {
        "runs": runs,
        "float64_flips_mean": float(c.mean()), "float64_flips_sd": float(c.std(ddof=1)),
        "float64_flips_min": int(c.min()), "float64_flips_max": int(c.max()),
        "float32_flips_max": int(max(r["float32_flips"] for r in runs)),
        "scaler_offset_base": {"probes": int(len(probes)),
                               "float32_flips": int((lockstep_labels(f32, probes) != lab).sum()),
                               "float64_flips": int((lockstep_labels(f64, probes) != lab).sum()),
                               "confidence_vs_onnx": conf},
    }
    print("offset base", report["base_rows"]["scaler_offset_base"], flush=True)

    # (b) injected faults, on the seed-0 probes and on replay
    ort_replay = session_labels(session, x)
    report["faults"] = {}
    for name, fn in fault_labels(f32, f64).items():
        p = int((fn(probes0) != ort0).sum())
        r = int((fn(x) != ort_replay).sum())
        rate = r / len(x)
        entry = {"probe_flips": p, "probes": int(len(probes0)), "replay_flips": r,
                 "prob_2000_row_replay_misses": float((1.0 - rate) ** 2000),
                 "probe_density_vs_replay": (p / len(probes0)) / rate if r else None}
        report["faults"][name] = entry
        print(name, entry, flush=True)

    report["seconds"] = round(time.perf_counter() - started, 1)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

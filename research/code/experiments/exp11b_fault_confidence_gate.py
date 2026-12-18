"""The six faults of exp11 against the gate's check: labels and confidences at 1e-5.

On replay, test-row probes and data-free probes: label flips, rows over the tolerance, the largest
deviation and the chance a 2,000-row replay passes. Writes results/exp11b_fault_confidence_gate.json.

    python research/code/experiments/exp11b_fault_confidence_gate.py --data $DATA
"""

import argparse
import json
import os
import time

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS, load_test_split
from edgeids.faults import fault_scorers
from edgeids.forest import load_forest
from edgeids.probes import artifact_probes


def onnx_ref(session, x, batch=20000):
    name = session.get_inputs()[0].name
    labels, probs = [], []
    for i in range(0, len(x), batch):
        lab, prob = session.run(None, {name: x[i:i + batch]})
        labels.append(np.asarray(lab).reshape(-1))
        probs.append(np.asarray(prob, dtype=np.float64).reshape(len(labels[-1]), -1))
    labels = np.concatenate(labels).astype(np.int64)
    probs = np.concatenate(probs)
    return labels, probs[np.arange(len(labels)), labels]


def compare(scores, ref_labels, ref_conf, tolerance, replay_rows):
    labels = np.argmax(scores, axis=1)
    conf = scores[np.arange(len(labels)), labels]
    delta = np.abs(conf - ref_conf)
    flips = labels != ref_labels
    over = delta > tolerance
    trips = flips | over
    n = len(labels)
    return {
        "rows": int(n),
        "label_flips": int(flips.sum()),
        "rows_over_tolerance": int(over.sum()),
        "rows_tripping_gate": int(trips.sum()),
        "max_confidence_delta": float(delta.max()),
        "prob_replay_passes_labels_only": float((1.0 - flips.mean()) ** replay_rows),
        "prob_replay_passes_labels_and_confidence": float((1.0 - trips.mean()) ** replay_rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="test_data.parquet directory")
    ap.add_argument("--tolerance", type=float, default=1e-5, help="the gate's --max-confidence-delta")
    ap.add_argument("--replay-rows", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(RESULTS, "exp11b_fault_confidence_gate.json"))
    args = ap.parse_args()

    import onnxruntime as ort

    started = time.perf_counter()
    x, _, _ = load_test_split(args.data)
    npz = os.path.join(ARTIFACTS, "ids_rf_numpy.npz")
    f32, f64 = load_forest(npz, "float32"), load_forest(npz, "float64")
    session = ort.InferenceSession(os.path.join(ARTIFACTS, "ids_rf.onnx"), providers=["CPUExecutionProvider"])
    internal = np.flatnonzero(~f32.is_leaf)
    feat = f32.feature[internal]

    rng = np.random.default_rng(0)  # same draw as exp11 seed 0
    probes = artifact_probes(f64, internal, feat, x[rng.choice(len(x), size=len(internal), replace=True)])
    offset = artifact_probes(f64, internal, feat, np.repeat(f32.offset.reshape(1, -1), len(internal), axis=0))

    sets = {"replay": x, "probes": probes, "offset_probes": offset}
    refs = {k: onnx_ref(session, v) for k, v in sets.items()}

    report = {"numpy": np.__version__, "onnxruntime": ort.__version__, "tolerance": args.tolerance,
              "replay_rows": args.replay_rows, "faults": {}}
    for name, fn in fault_scorers(f32, f64).items():
        report["faults"][name] = {k: compare(fn(v), *refs[k], args.tolerance, args.replay_rows) for k, v in sets.items()}
        print(name, json.dumps(report["faults"][name]), flush=True)

    report["seconds"] = round(time.perf_counter() - started, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

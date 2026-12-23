"""Time and false alarms of the gate's structure check on the thirteen correct artifacts, and whether it
fails the forty moved-threshold faults of exp30 (the "Moved threshold" row of the fault-class table).

Writes results/exp57_structure_check.json.

    python research/code/experiments/exp57_structure_check.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS
from edgeids.faults import single_node_mutants
from edgeids.models import MODEL_KEYS

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids.onnx_artifact import check_npz_matches_onnx  # noqa: E402

SEED = 0  # exp30's seed, so these are the same faults


def moved_thresholds(npz, onnx_path, tmp):
    """Structure check on exp30's single_node faults: one node's threshold moved in the artifact."""
    with np.load(npz, allow_pickle=False) as z:
        base = {k: z[k] for k in z.files}
    path = os.path.join(tmp, "mutant.npz")
    faults = {}
    for name, arrays in single_node_mutants(base, onnx_path, SEED).items():
        np.savez(path, **arrays)
        faults[f"single_node/{name}"] = list(check_npz_matches_onnx(path, onnx_path))
    return {"faults": len(faults), "detected": sum(bool(m) for m in faults.values()), "mismatches": faults}


def main():
    jobs = [("CICIDS2017", "deployed_rf", os.path.join(ARTIFACTS, "ids_rf.onnx"))]
    for ds, d in (("CICIDS2017", "exp5_models"), ("UNSW-NB15", os.path.join("exp10_models", "unsw_nb15")),
                  ("ToN-IoT", os.path.join("exp10_models", "ton_iot"))):
        jobs += [(ds, k, os.path.join(RESULTS, d, f"{k}.onnx")) for k in MODEL_KEYS]
    tmp = tempfile.mkdtemp()
    rows, moved = [], {}
    for ds, key, path in jobs:
        npz = os.path.join(tmp, f"{ds}_{key}.npz")
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "export_numpy.py"), "--model", path, "--out", npz],
                       check=True, capture_output=True)
        times, mismatches = [], None
        for _ in range(3):
            t = time.perf_counter(); mismatches = check_npz_matches_onnx(npz, path); times.append(time.perf_counter() - t)
        nodes = int(len(np.load(npz)["left"]))
        rows.append({"dataset": ds, "model": key, "nodes": nodes, "seconds_median": round(float(np.median(times)), 3),
                     "mismatches": list(mismatches)})
        print(rows[-1], flush=True)
        if ds == "CICIDS2017" and key in ("deployed_rf", "xgboost_hist"):  # the two models of exp30
            moved[key] = moved_thresholds(npz, path, tmp)
            print(key, "moved thresholds:", moved[key]["detected"], "of", moved[key]["faults"], "detected", flush=True)
    with open(os.path.join(RESULTS, "exp57_structure_check.json"), "w") as f:
        json.dump({"models": rows, "false_alarms": sum(bool(r["mismatches"]) for r in rows),
                   "max_seconds": max(r["seconds_median"] for r in rows),
                   "moved_thresholds": moved}, f, indent=1)


if __name__ == "__main__":
    main()

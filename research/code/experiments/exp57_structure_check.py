"""Cost and false alarms of the gate's structure check on the thirteen models.

The structure check compares every array of the NumPy artifact with the ONNX graph after casting both
to float32. This exports each correct artifact with the shipped exporter, runs the check three times and
records the median time and the number of mismatches it reports (any mismatch on a correct artifact is
a false alarm). Detection of exporter faults is measured elsewhere (fourteen injected faults).

    python exp57_structure_check.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS
from edgeids.models import MODEL_KEYS

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids.onnx_artifact import check_npz_matches_onnx  # noqa: E402


def main():
    jobs = [("CICIDS2017", "deployed_rf", os.path.join(ARTIFACTS, "ids_rf.onnx"))]
    for ds, d in (("CICIDS2017", "exp5_models"), ("UNSW-NB15", os.path.join("exp10_models", "unsw_nb15")),
                  ("ToN-IoT", os.path.join("exp10_models", "ton_iot"))):
        jobs += [(ds, k, os.path.join(RESULTS, d, f"{k}.onnx")) for k in MODEL_KEYS]
    tmp = tempfile.mkdtemp()
    rows = []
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
    with open(os.path.join(RESULTS, "exp57_structure_check.json"), "w") as f:
        json.dump({"models": rows, "false_alarms": sum(bool(r["mismatches"]) for r in rows),
                   "max_seconds": max(r["seconds_median"] for r in rows)}, f, indent=1)


if __name__ == "__main__":
    main()

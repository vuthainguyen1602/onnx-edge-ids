"""What a tie band of width epsilon costs: genuine divergences it would excuse.

The gate's --tie-band eps reports a label difference as indeterminate when both runtimes put
P(class 1) within eps of 0.5. exp27 measured the benefit (every label difference of a correct
float32 traversal across machines and releases lies within 1e-6). This measures the cost: on the
data-free probes of all thirteen models (three-probe set and crossing pair), how many label flips of
the float64 traversal against ONNX Runtime a band would excuse, how close to 0.5 those flips lie, and
whether the faulty traversal still fails the gate (an unexcused flip, or a confidence deviation over
1e-5, which the band never excuses). The float32 traversal is run as the correct control.

    python exp54_tie_band_tradeoff.py
"""

import json
import os
import sys

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS
from edgeids.gates import TOL
from edgeids.models import MODEL_KEYS
from edgeids.onnx_forest import load_onnx_forest
from edgeids.probes import datafree_probes
from edgeids.runtime import numpy_probs, ort_probs

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, build_probes  # noqa: E402

BANDS = [0.0, 1e-8, 1e-7, 3e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]


def conf(p):
    return p.max(axis=1)


def compare(p_ref, p_cand):
    lab_r, lab_c = p_ref[:, 1] > 0.5, p_cand[:, 1] > 0.5
    flip = lab_r != lab_c
    dist = np.maximum(np.abs(p_ref[:, 1] - 0.5), np.abs(p_cand[:, 1] - 0.5))   # band needed to excuse
    conf_dev = np.abs(conf(p_ref) - conf(p_cand)) > TOL
    out = {"label_flips": int(flip.sum()), "confidence_deviations": int(conf_dev.sum()),
           "closest_flip_to_half": float(dist[flip].min()) if flip.any() else None, "by_band": {}}
    for eps in BANDS:
        excused = flip & (dist <= eps)
        left = int((flip & ~excused).sum())
        out["by_band"][f"{eps:g}"] = {"excused": int(excused.sum()), "unexcused_flips": left,
                                      "fails_gate": bool(left or conf_dev.any())}
    return out


def main():
    jobs = [("CICIDS2017", "deployed_rf", os.path.join(ARTIFACTS, "ids_rf.onnx"))]
    for ds, d in (("CICIDS2017", "exp5_models"), ("UNSW-NB15", os.path.join("exp10_models", "unsw_nb15")),
                  ("ToN-IoT", os.path.join("exp10_models", "ton_iot"))):
        jobs += [(ds, k, os.path.join(RESULTS, d, f"{k}.onnx")) for k in MODEL_KEYS]
    rows = []
    for ds, key, path in jobs:
        forest = load_onnx_forest(path)
        sets = {"three": datafree_probes(forest)[1], "crossing": build_probes(path, CROSSING_VARIANTS).rows}
        for name, x in sets.items():
            p_ort = ort_probs(path, x)
            row = {"dataset": ds, "model": key, "probe_set": name, "probes": int(len(x)),
                   "float32": compare(p_ort, numpy_probs(forest, x, np.float32)),
                   "float64": compare(p_ort, numpy_probs(forest, x, np.float64))}
            rows.append(row)
            print(ds, key, name, len(x), "f64 flips", row["float64"]["label_flips"],
                  "closest", row["float64"]["closest_flip_to_half"], "f32 flips", row["float32"]["label_flips"], flush=True)
    summary = {}
    for eps in BANDS:
        k = f"{eps:g}"
        summary[k] = {
            "float64_flips_excused": sum(r["float64"]["by_band"][k]["excused"] for r in rows),
            "float64_flips_total": sum(r["float64"]["label_flips"] for r in rows),
            "float64_candidates_failing": sum(r["float64"]["by_band"][k]["fails_gate"] for r in rows),
            "float64_candidates_failing_on_labels_alone": sum(r["float64"]["by_band"][k]["unexcused_flips"] > 0 for r in rows),
            "float32_false_alarms": sum(r["float32"]["by_band"][k]["fails_gate"] for r in rows),
            "candidates": len(rows)}
    with open(os.path.join(RESULTS, "exp54_tie_band_tradeoff.json"), "w") as f:
        json.dump({"tolerance": TOL, "bands": BANDS, "summary": summary, "models": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

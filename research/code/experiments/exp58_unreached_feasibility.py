"""Unreached nodes: can any float32 row reach them, and does float32-order routing reach those that can?

exp52 finds 57 split nodes (three CICIDS2017 models) that no crossing-pair probe reaches, because
step (i) writes the midpoint of each path interval in scaled space and inverts the scaler, which
can land outside an interval narrower than float32 resolves. For each of the thirteen models and
both probe sets this experiment reports:

  * unreached nodes with midpoint routing (the probes of the paper's tables);
  * how many of them no finite float32 row reaches under the reference arithmetic (float32
    scaling, then each split's comparison): a fault confined to such a node changes no output;
  * unreached nodes after the gate's float32-order rerouting (``build_probes(..., reroute=True)``),
    and whether ``--require-reach`` would fail the release before and after;
  * for the crossing pair, the gate verdicts on the rerouted probes: label flips and the largest
    confidence deviation of the float32 and float64 traversals against ONNX Runtime.

    python exp58_unreached_feasibility.py
"""

import json
import os
import sys

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS
from edgeids.models import MODEL_KEYS
from edgeids.onnx_forest import load_onnx_forest
from edgeids.runtime import numpy_probs, ort_probs

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, VARIANTS, build_probes, reach_report  # noqa: E402


def jobs():
    out = [("CICIDS2017", "deployed_rf", os.path.join(ARTIFACTS, "ids_rf.onnx"))]
    for ds, d in (("CICIDS2017", "exp5_models"), ("UNSW-NB15", os.path.join("exp10_models", "unsw_nb15")),
                  ("ToN-IoT", os.path.join("exp10_models", "ton_iot"))):
        out += [(ds, k, os.path.join(RESULTS, d, f"{k}.onnx")) for k in MODEL_KEYS]
    return out


def main():
    report = {}
    for set_name, variants in (("crossing", CROSSING_VARIANTS), ("three", VARIANTS)):
        rows = []
        for ds, key, path in jobs():
            plain = reach_report(path, build_probes(path, variants))
            rerouted_probes = build_probes(path, variants, reroute=True)
            rerouted = reach_report(path, rerouted_probes)
            row = {"dataset": ds, "model": key, "internal_nodes": rerouted_probes.internal_nodes,
                   "unreached_midpoint": len(plain["unreached_nodes"]),
                   "unreachable_in_float32": len(plain["unreachable_in_float32"]),
                   "unreached_but_reachable_midpoint": len(plain["unreached_but_reachable"]),
                   "unreached_rerouted": len(rerouted["unreached_nodes"]),
                   "unreached_but_reachable_rerouted": len(rerouted["unreached_but_reachable"]),
                   "require_reach_fails_midpoint_old_rule": bool(plain["unreached_nodes"]),
                   "require_reach_fails_rerouted": bool(rerouted["unreached_but_reachable"]),
                   "unreachable_nodes": plain["unreachable_in_float32"]}
            if set_name == "crossing":
                x = rerouted_probes.rows
                ref = ort_probs(path, x)
                forest = load_onnx_forest(path)
                for dt in ("float32", "float64"):
                    got = numpy_probs(forest, x, getattr(np, dt))
                    row[f"{dt}_label_flips"] = int(np.sum(np.argmax(got, 1) != np.argmax(ref, 1)))
                    row[f"{dt}_max_confidence_delta"] = float(np.abs(got - ref).max())
            rows.append(row)
            print(set_name, json.dumps({k: v for k, v in row.items() if k != "unreachable_nodes"}), flush=True)
        keys = ("internal_nodes", "unreached_midpoint", "unreachable_in_float32", "unreached_but_reachable_midpoint",
                "unreached_rerouted", "unreached_but_reachable_rerouted", "require_reach_fails_midpoint_old_rule",
                "require_reach_fails_rerouted")
        total = {k: int(sum(r[k] for r in rows)) for k in keys}
        report[set_name] = {"models": rows, "total": total}
        print(set_name, json.dumps(total))
    out = os.path.join(RESULTS, "exp58_unreached_feasibility.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

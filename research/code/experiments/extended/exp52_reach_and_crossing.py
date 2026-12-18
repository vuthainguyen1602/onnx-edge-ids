"""Edge cases of the crossing pair on all thirteen models, as the shipped gate reports them.

For each graph, with the gate's default crossing-pair probes built from the graph:

  * nodes with a non-positive scale, and nodes whose float32 decision is the same for
    every finite input (no crossing exists: {r : A(r)} is empty or every float32), where
    the gate falls back to float32(x*) and the completeness theorem does not apply;
  * nodes that none of their probes reaches under float32, and how many of those have
    their (feature, threshold) pair exercised at a reached node.

    python exp52_reach_and_crossing.py
"""

import json
import os
import sys

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS
from edgeids.models import MODEL_KEYS

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids.boundary_probe import (  # noqa: E402
    CROSSING_VARIANTS, _goes_true, build_probes, load_forest_arrays, reach_report)


def main():
    jobs = [("CICIDS2017", "deployed_rf", os.path.join(ARTIFACTS, "ids_rf.onnx"))]
    for ds, d in (("CICIDS2017", "exp5_models"), ("UNSW-NB15", os.path.join("exp10_models", "unsw_nb15")),
                  ("ToN-IoT", os.path.join("exp10_models", "ton_iot"))):
        jobs += [(ds, k, os.path.join(RESULTS, d, f"{k}.onnx")) for k in MODEL_KEYS]
    rows = []
    for ds, key, path in jobs:
        forest = load_forest_arrays(path, np.float64)
        internal = np.flatnonzero(~forest.is_leaf)
        nonpos = forest.scale[forest.feature[internal]] <= 0
        probes = build_probes(path, CROSSING_VARIANTS)
        no_cross = np.isin(internal, probes.no_crossing_nodes) & ~nonpos
        big = np.full(len(internal), np.finfo(np.float32).max, dtype=np.float32)
        always_true = no_cross & _goes_true(forest, internal, big)
        never_true = no_cross & ~_goes_true(forest, internal, -big)
        reach = reach_report(path, probes)
        row = {"dataset": ds, "model": key, "internal_nodes": int(len(internal)),
               "nonpositive_scale": int(nonpos.sum()), "no_crossing": int(no_cross.sum()),
               "decision_always_true": int(always_true.sum()), "decision_never_true": int(never_true.sum()),
               "probes": int(len(probes)), "fraction_of_probes_reaching": reach["fraction_of_probes_reaching"],
               "unreached_nodes": len(reach["unreached_nodes"]),
               "unreached_pair_exercised_elsewhere": reach["unreached_pair_exercised_elsewhere"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    total = {k: sum(r[k] for r in rows) for k in ("internal_nodes", "nonpositive_scale", "no_crossing",
                                                  "decision_always_true", "decision_never_true", "probes",
                                                  "unreached_nodes", "unreached_pair_exercised_elsewhere")}
    total["models_reaching_every_node"] = sum(r["unreached_nodes"] == 0 for r in rows)
    out = os.path.join(RESULTS, "exp52_reach_and_crossing.json")
    with open(out, "w") as f:
        json.dump({"probe_set": "crossing", "models": rows, "total": total}, f, indent=1)
    print(json.dumps(total))


if __name__ == "__main__":
    main()

"""Replay at the probes' row count: how often does it pass each runtime and converter divergence?

The paper's replay gate draws 2,000 rows; the traffic-free crossing pair runs 10,980 to 484,174
rows per model. Both run through the same two runtimes, so equal rows cost equal execution time
(the probes add at most 10 s of building, exp32; replay needs a recording of that size). From
the fraction q of the test split that trips each check (exp16, exp17) and the crossing-pair size
(exp32), this reports the probability (1 - q)^N that a uniform replay of N rows passes, for N =
2,000 and N = the crossing pair's size, comparing labels or also confidences at 1e-5.

    python exp60_replay_equal_rows.py
"""

import json
import os

from edgeids.data import RESULTS


def main():
    rt = json.load(open(os.path.join(RESULTS, "exp16_confidence_replay.json")))
    cv = json.load(open(os.path.join(RESULTS, "exp17_converter_confidence.json")))
    timing = json.load(open(os.path.join(RESULTS, "exp32_gate_timing.json")))
    rows = []
    for ds, dd in rt["datasets"].items():
        for model, e in dd["models"].items():
            n_probe = timing["models"][f"{ds}/{model}"]["crossing"]["probes"]
            seconds = timing["models"][f"{ds}/{model}"]["crossing"]["seconds"]
            row = {"dataset": ds, "model": model, "crossing_probes": n_probe, "gate_seconds": seconds}
            checks = {"runtime": (e["float64"], e["rows"])}
            c = cv["datasets"].get(ds, {}).get("models", {}).get(model)
            if c:
                checks["converter"] = (c["float64_scaler"], cv["datasets"][ds]["test_rows"])
            for question, (r, n) in checks.items():
                q_lab = r["label_flips"] / n
                q_conf = r["tolerances"]["1e-05"]["rows_tripping_gate"] / n
                row[question] = {"q_labels": q_lab, "q_confidence": q_conf,
                                 "pass_labels@2000": (1 - q_lab) ** 2000, "pass_labels@N": (1 - q_lab) ** n_probe,
                                 "pass_confidence@2000": (1 - q_conf) ** 2000,
                                 "pass_confidence@N": (1 - q_conf) ** n_probe}
            rows.append(row)
            print(json.dumps(row))
    with open(os.path.join(RESULTS, "exp60_replay_equal_rows.json"), "w") as f:
        json.dump({"models": rows}, f, indent=1)


if __name__ == "__main__":
    main()

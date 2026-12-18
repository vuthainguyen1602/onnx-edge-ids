"""Case study outside intrusion detection: just-in-time defect prediction on ApacheJIT.

ApacheJIT (Keshavarz and Nagappan, MSR 2022) labels 106,674 commits of 15 Apache projects as
bug-inducing or not, with 13 of the 14 change metrics of Kamei et al. (fix, la, ld, nf, nd,
ns, ent, ndev, age, nuc, aexp, arexp, asexp; ApacheJIT has no lt). We use its published split: apachejit_train.csv (44,834
commits, balanced) for training and apachejit_test_large.csv (30,111 later commits, 19.3%
buggy) for testing; commit id, project, year and date are left out.

The four families of exp5/exp10 are trained with the same StandardScaler front end, seed and
exporters, and every gate of the paper is run on them:

  * runtime parity on the test commits: the float32 and float64 traversals of each graph against
    ONNX Runtime, and the probability that a 2,000-row replay passes, comparing labels or also
    confidences (exp16);
  * converter parity: the training framework against ONNX Runtime on the same commits (exp17);
  * the traffic-free crossing pair (the shipped gate's default, with float32 rerouting): reach,
    and the gate verdict of the float32 traversal, the float64 traversal and the framework (exp19);
  * label flips on test-row-based three-probe sets, as exp5 and exp10 count them (exp10's probe_model);
  * with --faults, the ten-seed one-node fault comparison of exp59 on the LightGBM and XGBoost
    models, with the test commits as the replay and fuzzing corpus (the random forest, 551,047
    split nodes, would take hours); --faults-only reuses the saved models and results.

    python exp61_defect_prediction.py --data /path/to/apachejit [--faults | --faults-only]
"""

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time

import numpy as np

from edgeids.data import RESULTS
from edgeids.gates import probe_gate, replay_gate
from edgeids.models import MODEL_KEYS, build_models, export_pipeline
from edgeids.onnx_forest import load_onnx_forest
from edgeids.probes import probe_model
from edgeids.runtime import numpy_probs, ort_probs

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, build_probes, reach_report  # noqa: E402

FEATURES = ["fix", "la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp"]
LABEL = "buggy"
MODEL_DIR = os.path.join(RESULTS, "exp61_models")


def load(path):
    import pandas as pd
    df = pd.read_csv(path)
    x = df[FEATURES].astype(np.float64).to_numpy()
    x[~np.isfinite(x)] = 0.0
    return x, df[LABEL].astype(bool).astype(np.int64).to_numpy()


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, round(time.perf_counter() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with apachejit_train.csv and apachejit_test_large.csv")
    ap.add_argument("--faults", action="store_true", help="also run exp59's one-node fault comparison")
    ap.add_argument("--faults-only", action="store_true", help="only the fault comparison, on the saved models")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import lightgbm
    import onnxmltools
    import onnxruntime
    import skl2onnx
    import sklearn
    import xgboost
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    x_train, y_train = load(os.path.join(args.data, "apachejit_train.csv"))
    x_test, y_test = load(os.path.join(args.data, "apachejit_test_large.csv"))
    x_test32 = np.ascontiguousarray(x_test, dtype=np.float32)
    os.makedirs(MODEL_DIR, exist_ok=True)
    report = {"dataset": "ApacheJIT", "features": FEATURES, "train_rows": int(len(x_train)),
              "test_rows": int(len(x_test)), "train_buggy_share": float(y_train.mean()),
              "test_buggy_share": float(y_test.mean()), "seed": args.seed, "replay_rows": 2000,
              "versions": {"numpy": np.__version__, "onnxruntime": onnxruntime.__version__,
                           "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                           "xgboost": xgboost.__version__, "skl2onnx": skl2onnx.__version__,
                           "onnxmltools": onnxmltools.__version__},
              "models": {}}
    out = os.path.join(RESULTS, "exp61_defect_prediction.json")
    catalogue = build_models(args.seed)
    if args.faults_only:
        with open(out) as f:
            report = json.load(f)
    for key in ([] if args.faults_only else MODEL_KEYS):
        desc, est = catalogue[key]
        pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
        _, t_train = timed(lambda: pipe.fit(x_train, y_train))
        path = os.path.join(MODEL_DIR, f"{key}.onnx")
        export_pipeline(pipe, x_train.shape[1], path)
        proba = pipe.predict_proba(x_test)
        m = {"description": desc, "train_seconds": t_train,
             "test_f1": float(f1_score(y_test, proba.argmax(1))), "test_auc": float(roc_auc_score(y_test, proba[:, 1]))}

        forest = load_onnx_forest(path)
        ref = ort_probs(path, x_test32)
        m["replay_runtime"] = {dt: replay_gate(numpy_probs(forest, x_test32, getattr(np, dt)), ref, 2000)
                               for dt in ("float32", "float64")}
        m["replay_converter"] = replay_gate(proba, ref, 2000)

        probes, t_build = timed(lambda: build_probes(path, CROSSING_VARIANTS, reroute=True))
        reach = reach_report(path, probes)
        x = probes.rows
        pref, t_ort = timed(lambda: ort_probs(path, x))
        p32, t_32 = timed(lambda: numpy_probs(forest, x, np.float32))
        m["traffic_free_crossing"] = {
            "internal_nodes": probes.internal_nodes, "probes": int(len(x)),
            "unreached_nodes": len(reach["unreached_nodes"]),
            "unreachable_in_float32": len(reach["unreachable_in_float32"]),
            "unreached_but_reachable": len(reach["unreached_but_reachable"]),
            "seconds": {"build": t_build, "onnxruntime": t_ort, "numpy_float32": t_32},
            "float32": probe_gate(p32, pref), "float64": probe_gate(numpy_probs(forest, x, np.float64), pref),
            "framework": probe_gate(pipe.predict_proba(x.astype(np.float64)), pref)}

        native = lambda rows, p=pipe: np.asarray(p.predict(rows.astype(np.float64))).astype(np.int64)
        m["test_row_probes"] = probe_model(path, native, x_test32, 100000, args.seed)["probes"]["total"]
        report["models"][key] = m
        tf = m["traffic_free_crossing"]
        print(key, f"F1 {m['test_f1']:.3f} AUC {m['test_auc']:.3f}",
              "replay f64 labels/+conf", round(m["replay_runtime"]["float64"]["prob_replay_passes_labels_only"], 4),
              round(m["replay_runtime"]["float64"]["tolerances"]["1e-05"]["prob_replay_passes"], 4),
              "conv", round(m["replay_converter"]["prob_replay_passes_labels_only"], 4),
              round(m["replay_converter"]["tolerances"]["1e-05"]["prob_replay_passes"], 4),
              "TF f32/f64/fw fails", tf["float32"]["gate_fails"], tf["float64"]["gate_fails"], tf["framework"]["gate_fails"],
              "unreached", tf["unreached_nodes"], tf["unreached_but_reachable"], flush=True)
        with open(out, "w") as f:
            json.dump(report, f, indent=2)

    if args.faults or args.faults_only:
        spec = importlib.util.spec_from_file_location(
            "exp59", os.path.join(os.path.dirname(__file__), "exp59_baselines_seeds_distance.py"))
        exp59 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exp59)
        tmp = tempfile.mkdtemp()
        report["one_node_faults"] = {"seeds": list(exp59.SEEDS), "distances": list(exp59.DISTANCES), "models": {}}
        for key in ("lightgbm", "xgboost_hist"):
            report["one_node_faults"]["models"][key] = exp59.evaluate(
                key, os.path.join(MODEL_DIR, f"{key}.onnx"), x_test32, tmp)
            with open(out, "w") as f:
                json.dump(report, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()

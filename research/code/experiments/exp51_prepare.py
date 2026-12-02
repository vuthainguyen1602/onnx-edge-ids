"""exp51, Mac side: stage the inputs of the margin / contiguous-replay / saturation study.

For the thirteen models of Table 3 (seed 0) this retrains each framework model exactly as exp5/exp10
do, checks that its export matches the saved graph, and writes per model:

  model.onnx           the saved graph (probabilities, ONNX Runtime's post-transform)
  model_margin.onnx    the same graph with post_transform NONE (ONNX Runtime returns the margin)
  forest.pkl           the graph read by edgeids.onnx_forest, for the NumPy traversals on the board
  probes_crossing.npy  data-free crossing pair (the gate default), float32
  probes_three.npy     data-free three-probe set, float32
  fw_{prob,margin,label}_{test,crossing,three}.npy   the training framework's own outputs
and per dataset x_test.npy (file order). The board script (exp51_board.py) adds the runtime outputs.

usage: python research/code/experiments/exp51_prepare.py --out results/exp51 \
           --cicids-train .../data/train_data.parquet --cicids-test .../data/test_data.parquet \
           --unsw .../unsw_nb15 --ton .../train_test_network.csv
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "..", "src"))

from edgeids.data import ARTIFACTS, RESULTS  # noqa: E402
from edgeids.datasets import load_cicids, load_ton_iot, load_unsw  # noqa: E402
from edgeids.models import build_models, export_pipeline  # noqa: E402
from edgeids.onnx_forest import load_onnx_forest  # noqa: E402
from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, VARIANTS, build_probes  # noqa: E402

KEYS = ["sklearn_rf", "sklearn_hgb", "lightgbm", "xgboost_hist"]


def margin_graph(src, dst):
    import onnx
    m = onnx.load(src)
    for n in m.graph.node:
        if n.op_type.startswith("TreeEnsemble"):
            for a in n.attribute:
                if a.name == "post_transform":
                    a.s = b"NONE"
    onnx.save(m, dst)


def arrays_equal(a, b):
    fa, fb = load_onnx_forest(a), load_onnx_forest(b)
    keys = ["offset", "scale", "left", "right", "feature", "threshold", "mode", "leaf_scores", "base_values"]
    return all(np.array_equal(getattr(fa, k), getattr(fb, k)) for k in keys)


def framework_outputs(key, pipe, x):
    x64 = x.astype(np.float64)
    prob = pipe.predict_proba(x64)[:, 1]
    label = np.asarray(pipe.predict(x64)).astype(np.int64)
    est, z = pipe.named_steps["model"], pipe.named_steps["scaler"].transform(x64)
    if key == "sklearn_hgb":
        margin = est.decision_function(z)
    elif key == "lightgbm":
        margin = est.predict(z, raw_score=True)
    elif key == "xgboost_hist":
        margin = est.predict(z, output_margin=True)
    else:                       # random forest: no transform, the margin is the probability
        margin = prob
    return prob, np.asarray(margin, dtype=np.float64), label


def stage_model(out, name, onnx_path, x_test, pipe=None, key=None):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    with open(onnx_path, "rb") as f, open(os.path.join(d, "model.onnx"), "wb") as g:
        g.write(f.read())
    margin_graph(onnx_path, os.path.join(d, "model_margin.onnx"))
    with open(os.path.join(d, "forest.pkl"), "wb") as f:
        pickle.dump(load_onnx_forest(onnx_path), f)
    sets = {"test": x_test,
            "crossing": build_probes(onnx_path, CROSSING_VARIANTS).rows,
            "three": build_probes(onnx_path, VARIANTS).rows}
    np.save(os.path.join(d, "probes_crossing.npy"), sets["crossing"])
    np.save(os.path.join(d, "probes_three.npy"), sets["three"])
    if pipe is not None:
        for s, x in sets.items():
            p, m, lab = framework_outputs(key, pipe, x)
            np.save(os.path.join(d, f"fw_prob_{s}.npy"), p)
            np.save(os.path.join(d, f"fw_margin_{s}.npy"), m)
            np.save(os.path.join(d, f"fw_label_{s}.npy"), lab)
    print(f"  staged {name}: probes {len(sets['crossing']):,} crossing / {len(sets['three']):,} three", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cicids-train", required=True)
    ap.add_argument("--cicids-test", required=True)
    ap.add_argument("--unsw", required=True)
    ap.add_argument("--ton", required=True)
    args = ap.parse_args()
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    saved = {"cicids2017": os.path.join(RESULTS, "exp5_models"),
             "unsw_nb15": os.path.join(RESULTS, "exp10_models", "unsw_nb15"),
             "ton_iot": os.path.join(RESULTS, "exp10_models", "ton_iot")}
    loaders = {"cicids2017": lambda: load_cicids(args.cicids_train, args.cicids_test),
               "unsw_nb15": lambda: load_unsw(args.unsw),
               "ton_iot": lambda: load_ton_iot(args.ton)}
    report = {"retrained_export_matches_saved_graph": {}}
    tmp = tempfile.mkdtemp()
    for ds, load in loaders.items():
        x_train, y_train, x_test = load()
        print(f"{ds}: train {len(x_train):,} test {len(x_test):,}", flush=True)
        os.makedirs(os.path.join(args.out, ds), exist_ok=True)
        np.save(os.path.join(args.out, ds, "x_test.npy"), x_test.astype(np.float32))
        if ds == "cicids2017":
            stage_model(args.out, f"{ds}/deployed_rf", os.path.join(ARTIFACTS, "ids_rf.onnx"), x_test)
        catalogue = build_models(0)
        for key in KEYS:
            pipe = Pipeline([("scaler", StandardScaler()), ("model", catalogue[key][1])])
            pipe.fit(x_train.astype(np.float64), y_train)
            fresh = os.path.join(tmp, f"{ds}_{key}.onnx")
            export_pipeline(pipe, x_train.shape[1], fresh)
            ref = os.path.join(saved[ds], f"{key}.onnx")
            same = arrays_equal(fresh, ref)
            report["retrained_export_matches_saved_graph"][f"{ds}/{key}"] = same
            print(f"  {key}: retrained export {'matches' if same else 'DIFFERS FROM'} the saved graph", flush=True)
            stage_model(args.out, f"{ds}/{key}", ref, x_test, pipe, key)
    with open(os.path.join(args.out, "prepare.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()

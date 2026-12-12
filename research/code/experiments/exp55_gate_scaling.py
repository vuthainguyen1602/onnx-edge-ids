"""How the shipped gate's probe check scales with forest size: more trees, deeper trees, more features.

The thirteen models of the paper have 200 trees, depth at most 15 and 14 to 39 features (at most
242,087 split nodes). This trains scikit-learn random forests behind a StandardScaler on synthetic
data (make_classification), writes each as a Scaler + TreeEnsembleClassifier graph directly from the
fitted tree arrays (skl2onnx's per-node Python conversion takes tens of minutes at millions of nodes;
the graph has the same form as a skl2onnx random-forest export with two class columns), converts it
with the shipped exporter, and times the gate's
default crossing-pair check: probe construction, ONNX Runtime and the NumPy engine on the probes. It
also records reach, the probe matrix size (probes x features x 4 bytes, the gate's memory floor) and
whether the float32 NumPy engine agrees with ONNX Runtime.

    python exp55_gate_scaling.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from edgeids.data import RESULTS

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids import create_inference_engine  # noqa: E402
from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, build_probes, reach_report  # noqa: E402

CONFIGS = [  # name, trees, max_depth, features, training rows
    ("baseline", 200, 15, 29, 200_000),
    ("5x trees", 1000, 15, 29, 200_000),
    ("depth 25", 200, 25, 29, 100_000),
    ("1,000 features", 100, 15, 1000, 20_000),
]


def write_onnx(scaler, forest, n_features, out):
    """Scaler + TreeEnsembleClassifier (ai.onnx.ml opset 3, BRANCH_LEQ, two class columns, NONE) + ArgMax label."""
    import onnx
    from onnx import TensorProto, helper
    cols = {k: [] for k in ("treeids", "nodeids", "featureids", "values", "modes", "true", "false")}
    ctree, cnode, cid, cw = [], [], [], []
    n_trees = len(forest.estimators_)
    for t, est in enumerate(forest.estimators_):
        tr = est.tree_
        n = tr.node_count
        leaf = tr.children_left == -1
        ids = np.arange(n)
        cols["treeids"].append(np.full(n, t)); cols["nodeids"].append(ids)
        cols["featureids"].append(np.where(leaf, 0, tr.feature))
        cols["values"].append(np.where(leaf, 0.0, tr.threshold).astype(np.float32))
        cols["modes"].append(leaf)
        cols["true"].append(np.where(leaf, 0, tr.children_left)); cols["false"].append(np.where(leaf, 0, tr.children_right))
        v = tr.value[leaf][:, 0, :]
        v = v / v.sum(axis=1, keepdims=True) / n_trees
        li = ids[leaf]
        for c in (0, 1):
            ctree.append(np.full(len(li), t)); cnode.append(li); cid.append(np.full(len(li), c)); cw.append(v[:, c])
    cat = {k: np.concatenate(v) for k, v in cols.items()}
    modes = [b"LEAF" if m else b"BRANCH_LEQ" for m in cat["modes"]]
    scale = (1.0 / scaler.scale_).astype(np.float32)
    nodes = [
        helper.make_node("Scaler", ["input"], ["scaled"], domain="ai.onnx.ml",
                         offset=scaler.mean_.astype(np.float32).tolist(), scale=scale.tolist()),
        helper.make_node("TreeEnsembleClassifier", ["scaled"], ["label_raw", "probabilities"], domain="ai.onnx.ml",
                         nodes_treeids=cat["treeids"].tolist(), nodes_nodeids=cat["nodeids"].tolist(),
                         nodes_featureids=cat["featureids"].tolist(), nodes_values=cat["values"].tolist(),
                         nodes_modes=modes, nodes_truenodeids=cat["true"].tolist(),
                         nodes_falsenodeids=cat["false"].tolist(),
                         nodes_missing_value_tracks_true=[0] * len(modes),
                         class_treeids=np.concatenate(ctree).tolist(), class_nodeids=np.concatenate(cnode).tolist(),
                         class_ids=np.concatenate(cid).tolist(), class_weights=np.concatenate(cw).astype(np.float32).tolist(),
                         classlabels_int64s=[0, 1], post_transform="NONE"),
        # as in the deployed graph: the label is the argmax of the probabilities, since ONNX Runtime's own
        # label output for a two-column binary ensemble does not follow them
        helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0),
    ]
    graph = helper.make_graph(nodes, "rf", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_features])],
                              [helper.make_tensor_value_info("label", TensorProto.INT64, [None]),
                               helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, 2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)])
    model.ir_version = 8
    onnx.save_model(model, out)


def run(engine, x, batch=20000):
    p, c = [], []
    for i in range(0, len(x), batch):
        r = engine.predict_batch(x[i:i + batch])
        p.append(r.predictions); c.append(r.confidences)
    return np.concatenate(p), np.concatenate(c)


def main():
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    tmp = tempfile.mkdtemp()
    rows = []
    for name, trees, depth, feats, n in CONFIGS:
        x, y = make_classification(n_samples=n, n_features=feats, n_informative=min(feats, 20),
                                   weights=[0.85], flip_y=0.02, random_state=0)
        x = np.abs(x * 1000).astype(np.float32)          # non-negative, flow-like magnitudes
        scaler = StandardScaler().fit(x)
        rf = RandomForestClassifier(n_estimators=trees, max_depth=depth, n_jobs=-1, random_state=0)
        t = time.perf_counter(); rf.fit(scaler.transform(x), y); train_s = time.perf_counter() - t
        onnx_path, npz = os.path.join(tmp, f"{trees}_{depth}_{feats}.onnx"), os.path.join(tmp, f"{trees}_{depth}_{feats}.npz")
        t = time.perf_counter(); write_onnx(scaler, rf, feats, onnx_path); export_s = time.perf_counter() - t
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "export_numpy.py"), "--model", onnx_path,
                        "--out", npz], check=True, capture_output=True)
        t = time.perf_counter(); probes = build_probes(onnx_path, CROSSING_VARIANTS); build_s = time.perf_counter() - t
        reach = reach_report(onnx_path, probes)
        ort, eng = create_inference_engine("onnx", onnx_path), create_inference_engine("numpy", npz)
        t = time.perf_counter(); po, co = run(ort, probes.rows); ort_s = time.perf_counter() - t
        t = time.perf_counter(); pn, cn = run(eng, probes.rows, 2000); np_s = time.perf_counter() - t
        row = {"config": name, "trees": trees, "max_depth": depth, "features": feats, "training_rows": n,
               "internal_nodes": probes.internal_nodes, "probes": len(probes),
               "probe_matrix_mb": round(probes.rows.nbytes / 2**20, 1),
               "onnx_mb": round(os.path.getsize(onnx_path) / 2**20, 1),
               "seconds": {"train": round(train_s, 1), "write_onnx": round(export_s, 1), "build": round(build_s, 1), "onnxruntime": round(ort_s, 1),
                           "numpy_engine": round(np_s, 1), "gate_total": round(build_s + ort_s + np_s, 1)},
               "unreached_nodes": len(reach["unreached_nodes"]), "no_crossing_nodes": int(len(probes.no_crossing_nodes)),
               "label_flips": int((po != pn).sum()), "max_confidence_delta": float(np.abs(co - cn).max())}
        rows.append(row)
        print(json.dumps(row), flush=True)
        del probes, po, pn, co, cn, rf
    import onnxruntime
    import sklearn
    with open(os.path.join(RESULTS, "exp55_gate_scaling.json"), "w") as f:
        json.dump({"machine": "Apple M3, 16 GB", "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
                   "scikit_learn": sklearn.__version__, "configs": rows}, f, indent=1)


if __name__ == "__main__":
    main()

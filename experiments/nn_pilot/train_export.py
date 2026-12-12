"""RQ1 pilot, step 1 (Mac): train a small MLP IDS, export to ONNX, write test inputs
and float64 reference logits.

The scaler is folded into the ONNX graph (Sub, Div) as a deployed detector would
ship it. Output is a single logit; verdict = logit > 0.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
from onnx import TensorProto, helper, numpy_helper
from sklearn.neural_network import MLPClassifier

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NN_CICIDS2017_DIR", REPO.parent / "Thesis_IDS" / "data"))
OUT = REPO / "results" / "nn_pilot"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = json.loads((REPO / "artifacts" / "feature_columns.json").read_text())
HIDDEN = (64, 32)
TRAIN_ROWS = 400_000
SEED = 0


def load(split):
    df = pd.read_parquet(DATA / f"{split}_data.parquet", columns=FEATURES + ["label_binary"])
    x = df[FEATURES].to_numpy(dtype=np.float64)
    x[~np.isfinite(x)] = 0.0  # same cleaning as FeatureMatrixBuilder.clean_value
    y = df["label_binary"].to_numpy().astype(np.int64)
    return x, y


def forward64(x, mean, scale, ws, bs):
    h = (x.astype(np.float64) - mean) / scale
    for i, (w, b) in enumerate(zip(ws, bs)):
        h = h @ w + b
        if i < len(ws) - 1:
            h = np.maximum(h, 0.0)
    return h[:, 0]


def build_onnx(mean, scale, ws, bs, path):
    nodes, inits = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(arr.astype(np.float32), name))
        return name

    nodes.append(helper.make_node("Sub", ["x", const("mean", mean[None, :])], ["xc"]))
    nodes.append(helper.make_node("Div", ["xc", const("scale", scale[None, :])], ["h0"]))
    prev = "h0"
    for i, (w, b) in enumerate(zip(ws, bs)):
        nodes.append(helper.make_node("MatMul", [prev, const(f"W{i}", w)], [f"m{i}"]))
        last = i == len(ws) - 1
        add_out = "logit" if last else f"a{i}"
        nodes.append(helper.make_node("Add", [f"m{i}", const(f"b{i}", b[None, :])], [add_out]))
        if not last:
            nodes.append(helper.make_node("Relu", [add_out], [f"h{i + 1}"]))
            prev = f"h{i + 1}"
    graph = helper.make_graph(
        nodes, "mlp_ids", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", len(mean)])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["N", 1])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    xtr, ytr = load("train")
    xte, yte = load("test")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(xtr), size=min(TRAIN_ROWS, len(xtr)), replace=False)
    xtr, ytr = xtr[idx], ytr[idx]

    mean = xtr.mean(axis=0)
    scale = xtr.std(axis=0)
    scale[scale == 0] = 1.0

    clf = MLPClassifier(hidden_layer_sizes=HIDDEN, max_iter=30, random_state=SEED,
                        early_stopping=True, verbose=False)
    clf.fit((xtr - mean) / scale, ytr)
    ws = [w.astype(np.float32).astype(np.float64) for w in clf.coefs_]
    bs = [b.astype(np.float32).astype(np.float64) for b in clf.intercepts_]
    mean32 = mean.astype(np.float32).astype(np.float64)
    scale32 = scale.astype(np.float32).astype(np.float64)

    # Inputs as the runtimes see them: float32. Reference = same float32 weights/inputs
    # evaluated in float64, so only arithmetic differs.
    xte32 = xte.astype(np.float32)
    ref = forward64(xte32, mean32, scale32, ws, bs)

    build_onnx(mean32, scale32, ws, bs, OUT / "mlp_ids.onnx")
    np.save(OUT / "x_test.npy", xte32)
    np.save(OUT / "y_test.npy", yte)
    np.save(OUT / "ref_logit_f64.npy", ref)
    np.save(OUT / "x_calib.npy", xtr[:4096].astype(np.float32))

    pred = ref > 0
    tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
    fn = int(((pred == 0) & (yte == 1)).sum())
    meta = {
        "hidden": HIDDEN, "train_rows": int(len(xtr)), "test_rows": int(len(xte)),
        "iters": int(clf.n_iter_), "f1_ref": 2 * tp / (2 * tp + fp + fn),
        "max_abs_input": float(np.abs(xte32).max()),
        "features_over_fp16_max": [f for f, m in zip(FEATURES, np.abs(xte32).max(0)) if m > 65504],
    }
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    sys.exit(main())

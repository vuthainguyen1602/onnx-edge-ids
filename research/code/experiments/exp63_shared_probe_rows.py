"""Shared probe rows: how far the crossing pair shrinks when one row may serve several splits.

A row exercises one side of a split if it reaches the split in float32 with the split's feature on that side
of the crossing. Pairs are taken in random order, 256 at a time, and a pair whose split is already
exercised on both sides is dropped, so the kept rows exercise every (split, side) the full set does.
Reports rows, time and the one-node faults of exp62 caught by the full and the shared set.
--shards instead times the gate's checks on the full set in 1, 2 and 4 processes, each with one ONNX Runtime
thread and its share of the splits, and checks that the shards together report what one process reports.
Writes results/exp63_shared_probe_rows.json (--shards adds to it).

    python research/code/experiments/exp63_shared_probe_rows.py [--only jit/sklearn_rf ...] [--shards]
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS
from edgeids.models import MODEL_KEYS

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("exp62", os.path.join(HERE, "exp62_random_faults.py"))
exp62 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp62)
from onnx_edge_ids import create_inference_engine  # noqa: E402
from onnx_edge_ids.boundary_probe import (  # noqa: E402
    CROSSING_VARIANTS, build_probes, crossing_values, load_forest_arrays)

BATCH = 256


class Coverage:
    def __init__(self, tree):
        f, self.tree = tree.f, tree
        n = tree.internal
        start = (f.threshold[n] / f.scale[f.feature[n]] + f.offset[f.feature[n]]).astype(np.float32)
        ok, v = crossing_values(f, n, start)
        self.at = np.full((2, len(f.left)), np.nan, dtype=np.float32)
        self.at[0, n[ok]] = v[ok]
        self.at[1, n[ok]] = np.nextafter(v[ok], np.float32(np.inf))
        self.seen = np.zeros((2, len(f.left)), dtype=bool)

    def add(self, rows):
        """Mark every (split, side) that ``rows`` exercise."""
        t, f = self.tree, self.tree.f
        z = t.scaled(rows)
        r = np.repeat(np.arange(len(rows)), len(f.tree_offsets) - 1)
        cur = np.tile(np.asarray(f.tree_offsets[:-1]), len(rows))
        while len(cur):
            keep = ~f.is_leaf[cur]
            r, cur = r[keep], cur[keep]
            g = f.feature[cur]
            raw = rows[r, g]
            for side in (0, 1):
                self.seen[side, cur[raw == self.at[side, cur]]] = True
            v = z[r, g]
            cur = np.where(np.where(f.strict[cur], v < t.thr[cur], v <= t.thr[cur]), f.left[cur], f.right[cur])


def shared_rows(tree, probes, seed=0):
    """Rows of the crossing pair kept by the random-order cover."""
    n = probes.internal_nodes
    pair = np.stack([np.arange(n), np.arange(n) + n], axis=1)
    cov, kept = Coverage(tree), []
    order = np.random.default_rng(seed).permutation(n)
    while len(order):
        order = order[~cov.seen[:, probes.node[order]].all(axis=0)]
        take, order = order[:BATCH], order[BATCH:]
        if len(take):
            idx = pair[take].ravel()
            kept.append(idx)
            cov.add(probes.rows[idx])
    return np.concatenate(kept), cov.seen


def run_gate(ort, npy, rows):
    """Both engines on ``rows``; seconds, label differences and largest confidence difference."""
    t0 = time.perf_counter()
    la, pa = exp62.exp30.probs_of(ort, rows, 20000)
    lb, pb = exp62.exp30.probs_of(npy, rows)
    return round(time.perf_counter() - t0, 2), int((la != lb).sum()), float(np.abs(pa - pb).max())


def evaluate(name, path, tmp):
    npz = os.path.join(tmp, "m.npz")
    subprocess.run([sys.executable, os.path.join(exp62.exp59.REPO, "scripts", "export_numpy.py"), "--model", path,
                    "--out", npz], check=True, capture_output=True)
    art = dict(np.load(npz, allow_pickle=False))
    logistic = json.loads(str(art["metadata_json"])).get("post_transform") == "LOGISTIC"
    leaf = art["leaf_scores"].astype(np.float64)
    leaf = leaf.reshape(len(leaf), -1)
    ort, npy = create_inference_engine("onnx", path), create_inference_engine("numpy", npz)
    ort_m = create_inference_engine("onnx", exp62.exp30.none_graph(path, os.path.join(tmp, "none.onnx")))
    f = load_forest_arrays(path, np.float64)
    tree = exp62.Tree(f)
    t0 = time.perf_counter()
    probes = build_probes(path, CROSSING_VARIANTS, reroute=True)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    kept, seen = shared_rows(tree, probes)
    t_select = time.perf_counter() - t0
    full = Coverage(tree)
    for i in range(0, len(probes.rows), 4096):
        full.add(probes.rows[i:i + 4096])
    sets = {"full": probes.rows, "shared": np.ascontiguousarray(probes.rows[kept])}
    rep = {"split_nodes": len(tree.internal), "rows": {k: len(v) for k, v in sets.items()},
           "split_sides_exercised": {"full": int(full.seen.sum()), "shared": int(seen.sum())},
           "shared_covers_full": bool(np.all(seen[full.seen])),
           "seconds": {"build": round(t_build, 2), "select": round(t_select, 2)}, "faults": {}}
    # two fault sets: at the crossing (exp59's draws) and independent of it (exp62's shift)
    faults = {"crossing": [], "shift": []}
    for s in range(10):
        faults["crossing"] += [(v, int(f.feature[v]), t) for v, _, t in exp62.exp59.faults_for_seed(f, s, ("ulp",))["ulp"]]
        faults["shift"] += exp62.draw(tree, probes.rows, s, "shift", {"shift": 0})
    for k, rows in sets.items():
        rep["seconds"][f"run_{k}"], flips, delta = run_gate(ort, npy, rows)
        rep[f"float32_{k}"] = {"label_differences": flips, "max_confidence_delta": delta}
        label, score = exp62.exp30.probs_of(ort, rows, 20000)
        if logistic:
            score = np.concatenate([np.asarray(ort_m._infer(rows[i:i + 20000])[1], dtype=np.float64)
                                    for i in range(0, len(rows), 20000)])[:, -1]
        z = tree.scaled(rows)
        for d, fl in faults.items():
            hits = np.array([exp62.caught(tree, z, x, leaf, logistic, label, score) for x in fl])
            rep["faults"].setdefault(d, {"n": len(fl)})[k] = {"conf": int(hits[:, 0].sum()), "margin": int(hits[:, 1].sum())}
    return rep


def shard_worker(job):
    path, npz, rows_path, k, of = job
    import onnxruntime as rt
    rows = np.load(rows_path, mmap_mode="r")
    n = len(rows) // 2                       # true-side rows, then false-side rows, in split order
    part = np.r_[n * k // of:n * (k + 1) // of]
    x = np.ascontiguousarray(rows[np.r_[part, part + n]])
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 1
    sess = rt.InferenceSession(path, opt, providers=["CPUExecutionProvider"])
    npy = create_inference_engine("numpy", npz)
    la, pa = [], []
    for i in range(0, len(x), 20000):
        label, prob = sess.run(None, {sess.get_inputs()[0].name: x[i:i + 20000]})
        la.append(label)
        pa.append(prob)
    lb, pb = exp62.exp30.probs_of(npy, x)
    return len(x), int((np.concatenate(la) != lb).sum()), float(np.abs(np.concatenate(pa) - pb).max())


def sharding(path, tmp):
    from multiprocessing import get_context
    npz, rows_path = os.path.join(tmp, "m.npz"), os.path.join(tmp, "rows.npy")
    subprocess.run([sys.executable, os.path.join(exp62.exp59.REPO, "scripts", "export_numpy.py"), "--model", path,
                    "--out", npz], check=True, capture_output=True)
    t0 = time.perf_counter()
    np.save(rows_path, build_probes(path, CROSSING_VARIANTS, reroute=True).rows)
    rep = {"build_seconds": round(time.perf_counter() - t0, 2), "run_seconds": {}, "outcome": {}}
    for of in (1, 2, 4):
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            with get_context("spawn").Pool(of) as pool:
                out = pool.map(shard_worker, [(path, npz, rows_path, k, of) for k in range(of)])
            times.append(time.perf_counter() - t0)
        rep["run_seconds"][of] = [round(t, 2) for t in times]
        rep["outcome"][of] = [sum(o[0] for o in out), sum(o[1] for o in out), max(o[2] for o in out)]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--shards", action="store_true")
    ap.add_argument("--out", default=os.path.join(RESULTS, "exp63_shared_probe_rows.json"))
    args = ap.parse_args()
    paths = {"cicids/deployed_rf": os.path.join(ARTIFACTS, "ids_rf.onnx")}
    for group, folder in (("cicids", "exp5_models"), ("unsw", "exp10_models/unsw_nb15"), ("ton", "exp10_models/ton_iot"),
                          ("jit", "exp61_models")):
        paths.update({f"{group}/{m}": os.path.join(RESULTS, folder, f"{m}.onnx") for m in MODEL_KEYS})
    import onnxruntime
    report = {"onnxruntime": onnxruntime.__version__, "numpy": np.__version__, "models": {}}
    if args.shards:
        with open(args.out) as fh:
            report = json.load(fh)
        report["sharding"] = {}
    for name, path in paths.items():
        if args.only and name not in args.only:
            continue
        if args.shards:
            with tempfile.TemporaryDirectory() as tmp:
                r = report["sharding"][name] = sharding(path, tmp)
            print(name, json.dumps(r), flush=True)
            with open(args.out, "w") as fh:
                json.dump(report, fh, indent=1)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            r = report["models"][name] = evaluate(name, path, tmp)
        print(name, json.dumps(r), flush=True)
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()

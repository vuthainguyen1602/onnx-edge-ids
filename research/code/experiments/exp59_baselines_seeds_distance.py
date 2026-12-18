"""Generators against one-node faults: ten seeds, equal rows and time, a fault-distance sweep, paired tests.

exp30 compares six input generators on twenty one-node faults per model, from one seed, with each
fault placed so that only the FIRST raw float32 value past ONNX Runtime's crossing changes branch.
That placement is the hardest case for every generator except the crossing pair. This experiment:

  * repeats the comparison over ten seeds (seed s draws the twenty faulted nodes and seeds every
    random generator), so each (model, distance, budget) cell has 200 faults;
  * sweeps the fault size: the threshold is moved so that only the first raw float32 value past the
    crossing changes branch (``ulp``, exp30's fault), or by d = 0.001, 0.01 or 0.1 scaled units, i.e.
    standard deviations of the feature on the training split (the scaler standardizes), whichever
    moves it further;
  * gives every generator the same number of rows, either 2,000 (a replay gate's size) or the
    crossing pair's size, and records each generator's generation time and the time to run its
    rows through ONNX Runtime and the NumPy engine (equal rows are then equal execution time);
  * tests the crossing pair against every other generator with an exact McNemar test paired on
    the faults, Holm-corrected over all comparisons.

A fault changes only the leaf one tree returns, so its outputs are computed as ONNX Runtime's
outputs plus that tree's leaf change (probabilities for the random forest; margins, then the
logistic, for XGBoost). Detection as in exp30: a changed label or a probability moved by more
than 1e-5 (``conf``), and for XGBoost also a margin moved by more than 1e-4 (``margin``).

    python exp59_baselines_seeds_distance.py --data $DATA
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from math import comb

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS, load_test_split

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from onnx_edge_ids import create_inference_engine  # noqa: E402
from onnx_edge_ids.boundary_probe import (  # noqa: E402
    CROSSING_VARIANTS, build_probes, crossing_values, load_forest_arrays)

_spec = importlib.util.spec_from_file_location("exp30", os.path.join(os.path.dirname(__file__),
                                                                    "exp30_testing_baselines.py"))
exp30 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp30)

TOL, MARGIN_TOL = 1e-5, 1e-4
SEEDS = range(int(os.environ.get("EXP59_SEEDS", 10)))
DISTANCES = tuple(os.environ.get("EXP59_DISTANCES", "ulp,0.001,0.01,0.1").split(","))
FAULTS_PER_SEED = 20
MODELS = {"deployed_rf": os.path.join(ARTIFACTS, "ids_rf.onnx"),
          "xgboost_hist": os.path.join(RESULTS, "exp5_models", "xgboost_hist.onnx")}


def mcnemar(a, b):
    """Exact two-sided McNemar p-value for paired booleans a, b."""
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def tree_leaf(f, z, thr, root):
    """Leaf of the tree at ``root`` for every row of scaled float32 ``z`` (thresholds ``thr``)."""
    cur = np.full(len(z), root, dtype=np.int64)
    idx = np.arange(len(z))
    active = ~f.is_leaf[cur]
    while active.any():
        a = np.flatnonzero(active)
        c = cur[a]
        v = z[idx[a], f.feature[c]]
        go = np.where(f.strict[c], v < thr[c], v <= thr[c])
        cur[a] = np.where(go, f.left[c], f.right[c])
        active[a] = ~f.is_leaf[cur[a]]
    return cur


def faults_for_seed(f, seed, distances):
    """{size: [(node, root, new float32 threshold)]} for twenty random nodes with a positive scale."""
    internal = np.flatnonzero(~f.is_leaf)
    internal = internal[f.scale[f.feature[internal]] > 0]
    nodes = np.sort(np.random.default_rng(seed).choice(internal, FAULTS_PER_SEED, replace=False))
    g = f.feature[nodes]
    start = (f.threshold[nodes] / f.scale[g] + f.offset[g]).astype(np.float32)
    ok, last_true = crossing_values(f, nodes, start)
    roots = f.tree_offsets[np.searchsorted(f.tree_offsets, nodes, side="right") - 1]
    out = {}
    first_false = np.nextafter(last_true, np.float32(np.inf))
    z = ((first_false - f.offset[g].astype(np.float32)) * f.scale[g].astype(np.float32)).astype(np.float32)
    for k in distances:
        zk = z if k == "ulp" else np.maximum(z, (f.threshold[nodes] + float(k)).astype(np.float32))
        new = np.where(f.strict[nodes], np.nextafter(zk, np.float32(np.inf)), zk)
        out[k] = [(int(v), int(r), np.float32(t)) for v, r, t, good in zip(nodes, roots, new, ok) if good]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    x, _, _ = load_test_split(args.data)
    x = np.ascontiguousarray(x, dtype=np.float32)
    tmp = tempfile.mkdtemp()
    report = {"tolerance": TOL, "margin_tolerance": MARGIN_TOL, "seeds": list(SEEDS), "distances": list(DISTANCES),
              "faults_per_seed": FAULTS_PER_SEED, "models": {}}
    for model, onnx_path in MODELS.items():
        npz = os.path.join(tmp, f"{model}.npz")
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "export_numpy.py"), "--model", onnx_path,
                        "--out", npz], check=True, capture_output=True)
        art = dict(np.load(npz, allow_pickle=False))
        meta = json.loads(str(art["metadata_json"]))
        logistic = meta.get("post_transform") == "LOGISTIC"
        leaf = art["leaf_scores"].astype(np.float64)
        f = load_forest_arrays(onnx_path, np.float64)
        thr32 = f.threshold.astype(np.float32)
        off32, sc32 = f.offset.astype(np.float32), f.scale.astype(np.float32)
        ort = create_inference_engine("onnx", onnx_path)
        ort_m = create_inference_engine("onnx", exp30.none_graph(onnx_path, os.path.join(tmp, f"{model}_none.onnx")))
        numpy_eng = create_inference_engine("numpy", npz)
        t0 = time.perf_counter()
        three = build_probes(onnx_path).rows
        t_three = time.perf_counter() - t0
        t0 = time.perf_counter()
        crossing = build_probes(onnx_path, CROSSING_VARIANTS, reroute=True).rows
        t_cross = time.perf_counter() - t0
        ctx = {"x": x, "lo": x.min(axis=0), "hi": x.max(axis=0), "forest": f,
               "internal": np.flatnonzero(~f.is_leaf), "probes": three, "crossing": crossing}
        # EXP59_CHECK=1: exp30's budget (the three-probe count) to reproduce its seed-0 counts
        budgets = [2000, len(three) if os.environ.get("EXP59_CHECK") else len(crossing)]
        gens = list(exp30.GENERATORS)
        det = {(k, b, gname, mode): [] for k in DISTANCES for b in budgets for gname in gens
               for mode in (("conf", "margin") if logistic else ("conf",))}
        timing = {}
        for seed in SEEDS:
            faults = faults_for_seed(f, seed, DISTANCES)
            for b in budgets:
                for gname, gen in exp30.GENERATORS.items():
                    rng = np.random.default_rng(seed)
                    t0 = time.perf_counter()
                    xin = np.ascontiguousarray(gen(rng, b, ctx), dtype=np.float32)
                    t_gen = time.perf_counter() - t0
                    if gname == "probes":
                        t_gen += t_three
                    elif gname == "crossing":
                        t_gen += t_cross
                    t0 = time.perf_counter()
                    lab, prob = exp30.probs_of(ort, xin, 50000)
                    t_ort = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    exp30.probs_of(numpy_eng, xin)
                    t_np = time.perf_counter() - t0
                    timing.setdefault(f"{gname}@{b}", []).append([t_gen, t_ort, t_np])
                    margin = (np.concatenate([np.asarray(ort_m._infer(xin[i:i + 50000])[1], dtype=np.float64)
                                              for i in range(0, len(xin), 50000)])[:, -1] if logistic else None)
                    z = ((xin - off32) * sc32).astype(np.float32)
                    for k, flist in faults.items():
                        for node, root, new_t in flist:
                            ref_leaf = tree_leaf(f, z, thr32, root)
                            bad_thr = thr32.copy()
                            bad_thr[node] = new_t
                            bad_leaf = tree_leaf(f, z, bad_thr, root)
                            rows = np.flatnonzero(ref_leaf != bad_leaf)
                            delta = leaf[bad_leaf[rows]] - leaf[ref_leaf[rows]]
                            if logistic:
                                d = delta[:, -1]
                                m = margin[rows]
                                p_old, p_new = 1 / (1 + np.exp(-m)), 1 / (1 + np.exp(-(m + d)))
                                conf = bool(np.any((np.abs(p_new - p_old) > TOL) | ((p_new > 0.5) != (lab[rows] == 1))))
                                det[(k, b, gname, "conf")].append(conf)
                                det[(k, b, gname, "margin")].append(bool(np.any(np.abs(d) > MARGIN_TOL)))
                            else:
                                new_p = prob[rows] + delta
                                conf = bool(np.any((np.abs(delta).max(axis=1) > TOL)
                                                   | (np.argmax(new_p, axis=1) != lab[rows])))
                                det[(k, b, gname, "conf")].append(conf)
                print(model, "seed", seed, "done", flush=True)
        cells = {}
        pvals, keys = [], []
        for (k, b, gname, mode), v in det.items():
            v = np.asarray(v)
            cells.setdefault(f"k={k}|n={b}|{mode}", {})[gname] = {
                "caught": int(v.sum()), "faults": int(len(v)), "rate": round(float(v.mean()), 4),
                "wilson95": wilson(int(v.sum()), len(v)),
                "per_seed": [int(s.sum()) for s in np.split(v, len(SEEDS))]}
            if gname != "crossing":
                ref = np.asarray(det[(k, b, "crossing", mode)])
                pvals.append(mcnemar(ref, v))
                keys.append((f"k={k}|n={b}|{mode}", gname))
        for (cell, gname), p, pa in zip(keys, pvals, holm(np.asarray(pvals))):
            cells[cell][gname]["mcnemar_vs_crossing"] = p
            cells[cell][gname]["holm_vs_crossing"] = float(pa)
        report["models"][model] = {
            "budgets": budgets, "cells": cells,
            "seconds_median": {key: [round(float(np.median([t[i] for t in v])), 3) for i in range(3)]
                               for key, v in timing.items()},
            "seconds_fields": ["generation (probe sets: build included)", "ONNX Runtime", "NumPy engine"]}
        for cell, gs in cells.items():
            print(model, cell, {g: (r["caught"], r["faults"]) for g, r in gs.items()}, flush=True)
    out = os.path.join(RESULTS, "exp59_check.json" if os.environ.get("EXP59_CHECK") else "exp59_baselines_seeds_distance.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

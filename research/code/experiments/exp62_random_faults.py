"""One-node faults drawn without reference to the crossing: four distributions, all models, equal rows.

exp59 moves a threshold upward from ONNX Runtime's crossing. Here no draw looks at the crossing:
  shift    a uniformly drawn split, threshold moved up or down by 10^U(-6, 0) scaled units
  traffic  the same move, at a split on the path of a random test row in a random tree
  swap     the split takes the threshold of another split on the same feature
  feature  the split tests another feature (outside the single-switch guarantee)
A draw that routes every float32 value as before is an equivalent mutant: counted and redrawn.
200 faults per distribution and model (ten seeds), the six generators of exp30 at 2,000 rows and at the
crossing pair's count, exact McNemar against the crossing pair, Holm-corrected over the whole report.

    python research/code/experiments/exp62_random_faults.py --check --cicids $DATA      # reproduces exp59 counts
    python research/code/experiments/exp62_random_faults.py --only cicids --cicids $DATA
    python research/code/experiments/exp62_random_faults.py --only unsw --unsw $UNSW     # likewise ton, jit
    python research/code/experiments/exp62_random_faults.py --merge
"""

import argparse
import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from edgeids.data import ARTIFACTS, RESULTS, load_test_split
from edgeids.models import MODEL_KEYS

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp59 = _module("exp59", "exp59_baselines_seeds_distance.py")
exp30 = exp59.exp30
from onnx_edge_ids import create_inference_engine  # noqa: E402
from onnx_edge_ids.boundary_probe import (  # noqa: E402
    CROSSING_VARIANTS, _parents, build_probes, crossing_values, load_forest_arrays)

TOL, MARGIN_TOL = exp59.TOL, exp59.MARGIN_TOL
SEEDS, PER_SEED = range(10), 20
DISTRIBUTIONS = ("shift", "traffic", "swap", "feature")
OUT = os.path.join(RESULTS, "exp62_random_faults.json")


LEAVES_C = """
void leaves(const float *z, long n, long d, long trees, const long *root, const long *left, const long *right,
            const long *feat, const float *thr, const unsigned char *strict, const unsigned char *leaf, long *out) {
  for (long t = 0; t < trees; t++)
    for (long i = 0; i < n; i++) {
      long c = root[t];
      while (!leaf[c]) {
        float v = z[i * d + feat[c]];
        c = (strict[c] ? v < thr[c] : v <= thr[c]) ? left[c] : right[c];
      }
      out[i * trees + t] = c;
    }
}
"""


def compile_leaves(tmp):
    """exp30.leaves in C, for the coverage-guided generator; the NumPy version stays if there is no compiler."""
    cc = shutil.which("cc")
    if cc is None:
        return
    src, lib = os.path.join(tmp, "leaves.c"), os.path.join(tmp, "leaves.so")
    with open(src, "w") as fh:
        fh.write(LEAVES_C)
    subprocess.run([cc, "-O2", "-shared", "-fPIC", src, "-o", lib], check=True)
    fn, slow, cache = ctypes.CDLL(lib).leaves, exp30.leaves, {}

    def ptr(a):
        return a.ctypes.data_as(ctypes.c_void_p)

    def fast(ctx, x):
        f = ctx["forest"]
        if cache.get("id") is not f:
            cache.update(id=f, a=[np.ascontiguousarray(v, dtype=t) for v, t in (
                (f.tree_offsets[:-1], np.int64), (f.left, np.int64), (f.right, np.int64), (f.feature, np.int64),
                (f.threshold, np.float32), (f.strict, np.uint8), (f.is_leaf, np.uint8))])
        z = np.ascontiguousarray(((x - f.offset.astype(np.float32)) * f.scale.astype(np.float32)).astype(np.float32))
        out = np.empty((len(x), len(f.tree_offsets) - 1), dtype=np.int64)
        fn(ptr(z), *map(ctypes.c_long, (*z.shape, out.shape[1])), *map(ptr, cache["a"]), ptr(out))
        if not cache.get("same") is f:   # the first batch of every model is checked against NumPy
            assert np.array_equal(out, slow(ctx, x))
            cache["same"] = f
        return out
    exp30.leaves = fast


def gen_coverage(rng, n, ctx, batch=1000):
    """exp30.gen_coverage, same draws and same rows, without copying the corpus for every batch."""
    f = ctx["forest"]
    first = exp30.gen_replay(rng, 100, ctx)
    corpus = np.empty((n + len(first), first.shape[1]), dtype=first.dtype)
    corpus[:len(first)], size = first, len(first)
    seen = np.zeros(len(f.left), dtype=bool)
    seen[exp30.leaves(ctx, first)] = True
    produced = np.empty((n, first.shape[1]), dtype=first.dtype)
    for start in range(0, n, batch):
        m = min(batch, n - start)
        parents = corpus[rng.integers(0, size, m)]
        on_threshold = rng.random(m) < 0.5
        g, raw = exp30.boundary_values(ctx, rng, m)
        feat = np.where(on_threshold, g, rng.integers(0, parents.shape[1], m))
        noise = (parents[np.arange(m), feat] * rng.normal(1.0, 0.1, m)).astype(np.float32)
        parents[np.arange(m), feat] = np.where(on_threshold, raw, noise)
        lv = exp30.leaves(ctx, parents)
        for i in np.flatnonzero(~seen[lv].all(axis=1)):
            if not seen[lv[i]].all():
                seen[lv[i]] = True
                corpus[size] = parents[i]
                size += 1
        produced[start:start + m] = parents
    return produced


GENERATORS = {**exp30.GENERATORS, "coverage": gen_coverage}


class Tree:
    """Float32 view of the forest and the root path of every node."""

    def __init__(self, f):
        self.f = f
        self.off, self.sc = f.offset.astype(np.float32), f.scale.astype(np.float32)
        self.thr = f.threshold.astype(np.float32)
        self.parent, self.went_left = _parents(f)
        self.internal = np.flatnonzero(~f.is_leaf)

    def scaled(self, x):
        return np.asfortranarray(((x - self.off) * self.sc).astype(np.float32))

    def path(self, node):
        out = []
        while self.parent[node] >= 0:
            out.append((int(self.parent[node]), bool(self.went_left[node])))
            node = int(self.parent[node])
        return out[::-1]

    def test(self, z, rows, node, feature=None, thr=None):
        v = z[rows, self.f.feature[node] if feature is None else feature]
        t = self.thr[node] if thr is None else thr
        return v < t if self.f.strict[node] else v <= t

    def leaf_from(self, z, rows, start):
        f, cur = self.f, start.copy()
        active = np.flatnonzero(~f.is_leaf[cur])
        while len(active):
            c = cur[active]
            v = z[rows[active], f.feature[c]]
            go = np.where(f.strict[c], v < self.thr[c], v <= self.thr[c])
            cur[active] = np.where(go, f.left[c], f.right[c])
            active = active[~f.is_leaf[cur[active]]]
        return cur


def draw(tree, x, seed, dist, equivalent):
    """Twenty (node, feature, threshold) faults; ``equivalent`` counts the redrawn ones."""
    f = tree.f
    rng = np.random.default_rng([62, seed, DISTRIBUTIONS.index(dist)])
    out = []
    while len(out) < PER_SEED:
        if dist == "traffic":
            cur, path = int(f.tree_offsets[rng.integers(len(f.tree_offsets) - 1)]), []
            z = tree.scaled(x[rng.integers(len(x))][None])
            while not f.is_leaf[cur]:
                path.append(cur)
                cur = int(f.left[cur] if tree.test(z, np.zeros(1, int), cur)[0] else f.right[cur])
            if not path:
                continue
            node = path[rng.integers(len(path))]
        else:
            node = int(rng.choice(tree.internal))
        g, t = int(f.feature[node]), tree.thr[node]
        if dist == "feature":
            out.append((node, int((g + rng.integers(1, f.n_features)) % f.n_features), t))
            continue
        if dist == "swap":
            same = tree.internal[f.feature[tree.internal] == g]
            new = tree.thr[int(rng.choice(same))]
        else:
            new = np.float32(float(t) + rng.choice((-1.0, 1.0)) * 10.0 ** rng.uniform(-6, 0))
        if same_routing(f, node, new):
            equivalent[dist] += 1
            continue
        out.append((node, g, new))
    return out


def same_routing(f, node, new):
    """True if the moved threshold routes every finite float32 value as the old one does."""
    n, g = np.array([node]), f.feature[node]
    vals = []
    for t in (f.threshold[node], np.float64(new)):
        thr = f.threshold.copy()
        thr[node] = t
        moved = type(f)(f.offset, f.scale, f.tree_offsets, f.left, f.right, f.feature, thr, f.is_leaf, f.n_features, f.strict)
        ok, v = crossing_values(moved, n, np.array([t / f.scale[g] + f.offset[g]], dtype=np.float32))
        vals.append((bool(ok[0]), float(v[0]) if ok[0] else None))
    return vals[0] == vals[1]


def caught(tree, z, fault, leaf, logistic, label, score):
    """(probabilities or labels, margins) differ on some row; as in exp59, from the changed tree alone."""
    node, g, t = fault
    rows = np.flatnonzero(tree.test(z, slice(None), node) != tree.test(z, slice(None), node, g, t))
    for p, left in tree.path(node):
        rows = rows[tree.test(z, rows, p) == left]
    if not len(rows):
        return False, False
    old = tree.test(z, rows, node)
    left, right = tree.f.left[node], tree.f.right[node]
    a = leaf[tree.leaf_from(z, rows, np.where(old, left, right))]
    b = leaf[tree.leaf_from(z, rows, np.where(old, right, left))]
    d = b - a
    if logistic:
        m, d = score[rows], d[:, -1]
        p0, p1 = 1 / (1 + np.exp(-m)), 1 / (1 + np.exp(-(m + d)))
        return (bool(np.any((np.abs(p1 - p0) > TOL) | ((p1 > 0.5) != (label[rows] == 1)))),
                bool(np.any(np.abs(d) > MARGIN_TOL)))
    if d.shape[1] == 1:
        flip = (score[rows, -1] + d[:, 0] > 0.5) != (label[rows] == 1)
    else:
        flip = np.argmax(score[rows] + d, axis=1) != label[rows]
    hit = bool(np.any((np.abs(d).max(axis=1) > TOL) | flip))
    return hit, hit


def evaluate(name, onnx_path, x, tmp, fault_sets=None):
    npz = os.path.join(tmp, f"{name}.npz")
    subprocess.run([sys.executable, os.path.join(exp59.REPO, "scripts", "export_numpy.py"), "--model", onnx_path,
                    "--out", npz], check=True, capture_output=True)
    art = dict(np.load(npz, allow_pickle=False))
    logistic = json.loads(str(art["metadata_json"])).get("post_transform") == "LOGISTIC"
    leaf = art["leaf_scores"].astype(np.float64)
    leaf = leaf.reshape(len(leaf), -1)
    f = load_forest_arrays(onnx_path, np.float64)
    tree = Tree(f)
    ort = create_inference_engine("onnx", onnx_path)
    ort_m = create_inference_engine("onnx", exp30.none_graph(onnx_path, os.path.join(tmp, f"{name}_none.onnx")))
    crossing = build_probes(onnx_path, CROSSING_VARIANTS, reroute=True).rows
    ctx = {"x": x, "lo": x.min(axis=0), "hi": x.max(axis=0), "forest": f, "internal": tree.internal,
           "probes": build_probes(onnx_path).rows, "crossing": crossing}
    dists = tuple(fault_sets(f, 0)) if fault_sets else DISTRIBUTIONS
    equivalent = dict.fromkeys(dists, 0)
    det = {}
    for seed in SEEDS:
        faults = fault_sets(f, seed) if fault_sets else {d: draw(tree, x, seed, d, equivalent) for d in dists}
        for budget in (2000, len(crossing)):
            for gname, gen in GENERATORS.items():
                xin = np.ascontiguousarray(gen(np.random.default_rng(seed), budget, ctx), dtype=np.float32)
                label, score = exp30.probs_of(ort, xin, 50000)
                if logistic:
                    score = np.concatenate([np.asarray(ort_m._infer(xin[i:i + 50000])[1], dtype=np.float64)
                                            for i in range(0, len(xin), 50000)])[:, -1]
                z = tree.scaled(xin)
                for d in dists:
                    det.setdefault((d, budget, gname), []).extend(
                        caught(tree, z, fault, leaf, logistic, label, score) for fault in faults[d])
        print(name, "seed", seed, flush=True)
    return {"split_nodes": len(tree.internal), "rows_at_equal_budget": len(crossing), "logistic": logistic,
            "equivalent_redrawn": equivalent,
            "detected": {f"{d}|{'2000' if b == 2000 else 'equal'}|{g}": np.asarray(v).astype(int).T.tolist()
                         for (d, b, g), v in det.items()}}


def jobs(args):
    group = args.only
    if group == "cicids":
        x, _, _ = load_test_split(args.cicids)
        paths = [("deployed_rf", os.path.join(ARTIFACTS, "ids_rf.onnx"))]
        folder, label = "exp5_models", "CICIDS2017"
    elif group == "jit":
        x, _ = _module("exp61", "exp61_defect_prediction.py").load(os.path.join(args.jit, "apachejit_test_large.csv"))
        paths, folder, label = [], "exp61_models", "ApacheJIT"
    else:
        from edgeids.datasets import ton_iot_test, unsw_test
        x, _ = unsw_test(args.unsw) if group == "unsw" else ton_iot_test(args.ton_iot)
        paths, folder, label = [], "exp10_models/" + {"unsw": "unsw_nb15", "ton": "ton_iot"}[group], \
            {"unsw": "UNSW-NB15", "ton": "ToN-IoT"}[group]
    paths += [(m, os.path.join(RESULTS, folder, f"{m}.onnx")) for m in MODEL_KEYS]
    return label, np.ascontiguousarray(x, dtype=np.float32), paths


def check(args, tmp):
    """The seed, fault and row draws of exp59 through this file's detector must give exp59's counts."""
    x, _, _ = load_test_split(args.cicids)
    stored = json.load(open(os.path.join(RESULTS, "exp59_baselines_seeds_distance.json")))["models"]["xgboost_hist"]["cells"]

    def sets(f, seed):
        return {k: [(v, int(f.feature[v]), t) for v, _, t in fl]
                for k, fl in exp59.faults_for_seed(f, seed, exp59.DISTANCES).items()}
    got = evaluate("xgboost_hist", exp59.MODELS["xgboost_hist"], np.ascontiguousarray(x, dtype=np.float32), tmp, sets)
    bad = n = 0
    for key, (conf, margin) in got["detected"].items():
        d, b, g = key.split("|")
        rows = 2000 if b == "2000" else got["rows_at_equal_budget"]
        for mode, v in (("conf", conf), ("margin", margin)):
            want = stored[f"k={d}|n={rows}|{mode}"][g]["caught"]
            n, bad = n + 1, bad + (want != sum(v))
            if want != sum(v):
                print("MISMATCH", key, mode, want, sum(v))
    print(f"check: {n - bad} of {n} cells equal exp59")


def merge():
    report = {"tolerance": TOL, "margin_tolerance": MARGIN_TOL, "seeds": list(SEEDS), "faults_per_seed": PER_SEED,
              "distributions": list(DISTRIBUTIONS), "datasets": {}}
    tests = []
    for group in ("cicids", "unsw", "ton", "jit"):
        part = json.load(open(OUT.replace(".json", f"_{group}.part.json")))
        report.update({k: part[k] for k in ("numpy", "onnxruntime")})
        for name, rep in part["models"].items():
            det = rep.pop("detected")
            rep["cells"] = {}
            for key, modes in det.items():
                d, b, g = key.split("|")
                for i, mode in enumerate(("conf", "margin") if rep["logistic"] else ("conf",)):
                    v = np.asarray(modes[i], dtype=bool)
                    cell = rep["cells"].setdefault(f"{d}|{b}|{mode}", {})
                    cell[g] = {"caught": int(v.sum()), "faults": len(v)}
                    if g != "crossing":
                        ref = np.asarray(det[f"{d}|{b}|crossing"][i], dtype=bool)
                        cell[g].update(only_crossing=int((ref & ~v).sum()), only_this=int((v & ~ref).sum()))
                        tests.append((cell[g], exp59.mcnemar(ref, v)))
        report["datasets"][part["dataset"]] = part["models"]
    for (cell, p), adj in zip(tests, exp59.holm(np.asarray([p for _, p in tests]))):
        cell["mcnemar"], cell["holm"] = p, float(adj)
    report["tests"] = len(tests)
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
    print("wrote", OUT, len(tests), "tests")


def main():
    ap = argparse.ArgumentParser()
    for a in ("--cicids", "--unsw", "--ton-iot", "--jit"):
        ap.add_argument(a, default="")
    ap.add_argument("--only", choices=("cicids", "unsw", "ton", "jit"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        return merge()
    tmp = tempfile.mkdtemp()
    compile_leaves(tmp)
    if args.check:
        return check(args, tmp)
    import onnxruntime
    label, x, paths = jobs(args)
    part = {"dataset": label, "numpy": np.__version__, "onnxruntime": onnxruntime.__version__, "models": {}}
    for name, path in paths:
        t0 = time.perf_counter()
        part["models"][name] = evaluate(name, path, x, tmp)
        part["models"][name]["seconds"] = round(time.perf_counter() - t0, 1)
        with open(OUT.replace(".json", f"_{args.only}.part.json"), "w") as fh:
            json.dump(part, fh)
        print(label, name, part["models"][name]["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()

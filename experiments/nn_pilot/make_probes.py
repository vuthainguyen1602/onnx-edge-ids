"""RQ3: data-free probes on a margin ladder around the MLP's decision boundary.

Uses only the exported ONNX graph (weights + folded scaler), no recorded traffic:
1. Sample points x = mean + scale * z, z ~ N(0, 1), clipped at 0 (flow features are
   non-negative).
2. Pair a benign-verdict point with an attack-verdict point; bisect the segment in
   float64 for points whose reference logit is +m and -m, for each m in LADDER.
3. Cast to float32 (what runtimes receive) and recompute the reference margin.

Writes x_probe.npy, ref_logit_f64_probe.npy, probe_meta.npz (pair id, target level).
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

LADDER = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
N_PAIRS = 2000
SEED = 1


def load_weights(path):
    init = {i.name: numpy_helper.to_array(i).astype(np.float64) for i in onnx.load(path).graph.initializer}
    n = len([k for k in init if k.startswith("W")])
    return init["mean"][0], init["scale"][0], [init[f"W{i}"] for i in range(n)], [init[f"b{i}"][0] for i in range(n)]


def make_forward(mean, scale, ws, bs):
    def f(x):
        h = (np.asarray(x, dtype=np.float64) - mean) / scale
        for i, (w, b) in enumerate(zip(ws, bs)):
            h = h @ w + b
            if i < len(ws) - 1:
                h = np.maximum(h, 0.0)
        return h[:, 0]
    return f


def bisect(f, a, b, target, iters=80):
    """a: f<target side, b: f>target side (per row). Returns points with f ~= target."""
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    for _ in range(iters):
        mid = (lo + hi) / 2
        v = f(a + mid[:, None] * (b - a))
        below = v < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return a + ((lo + hi) / 2)[:, None] * (b - a)


def main():
    d = Path(sys.argv[1])
    mean, scale, ws, bs = load_weights(d / "mlp_ids.onnx")
    f = make_forward(mean, scale, ws, bs)
    rng = np.random.default_rng(SEED)

    pts = np.maximum(mean + scale * rng.standard_normal((20 * N_PAIRS, len(mean))), 0.0)
    v = f(pts)
    neg, pos = pts[v < -LADDER[-1]], pts[v > LADDER[-1]]
    print(f"sampled {len(pts)}: {len(neg)} benign-side, {len(pos)} attack-side")
    k = min(N_PAIRS, len(neg), len(pos))
    a = neg[rng.choice(len(neg), k, replace=len(neg) < k)]
    b = pos[rng.choice(len(pos), k, replace=len(pos) < k)]

    xs, levels, pair_ids = [], [], []
    for m in LADDER:
        for sign in (-1, 1):
            xs.append(bisect(f, a, b, sign * m))
            levels.append(np.full(k, sign * m))
            pair_ids.append(np.arange(k))
    x32 = np.concatenate(xs).astype(np.float32)
    ref = f(x32)
    target = np.concatenate(levels)
    np.save(d / "x_probe.npy", x32)
    np.save(d / "ref_logit_f64_probe.npy", ref)
    np.savez(d / "probe_meta.npz", target=target, pair=np.concatenate(pair_ids))
    rel = np.abs(ref - target) / np.abs(target)
    print(f"probes={len(x32)} pairs={k} levels={LADDER}; median |achieved-target|/target={np.median(rel):.3g}")
    for m in LADDER:
        sel = np.abs(target) == m
        print(f"  m={m:g}: achieved |ref| median {np.median(np.abs(ref[sel])):.3g}, "
              f"sign kept {np.mean(np.sign(ref[sel]) == np.sign(target[sel])):.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Boundary-directed probes for the ONNX-vs-NumPy parity gate.

Two tree runtimes fed the same row can only disagree at a split whose scaled
feature value sits within rounding distance of the threshold. Replayed traffic
almost never lands there, so a replay-based parity check passes even when the
fallback runtime scales or compares in a different precision. This module
builds one probe per internal node of the forest, without any dataset:

1. walk from the node to the root and intersect the interval each ancestor
   split imposes on each feature, then write a value from inside every
   interval into the row, so the row is routed to that node;
2. overwrite the node's own split feature with the raw float32 value that the
   scaler maps onto the threshold, and with its float32 predecessor and
   successor.

Features the path does not constrain take the scaler offset (scaled value 0).
Where a path interval is narrower than float32 resolves after inverse scaling,
the midpoint of step 1 can miss the node; with ``reroute=True`` such a node is
routed again in the float32 order (a value between its ancestors' crossings),
and a node that no finite float32 row reaches is reported as unreachable.
The release gate builds the probes from the ONNX graph itself (``.onnx``), the
reference runtime's own thresholds, so an exporter that mis-reads the graph
cannot move the probes with it; a ``.npz`` artifact is also accepted.
The construction runs in float64 so the row lands where intended; whether a
runtime then agrees with ONNX Runtime at that boundary is what the gate
measures.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VARIANTS = ("on_threshold", "one_ulp_below", "one_ulp_above")
# Optional: the exact float32 crossing of each split, the last raw float32 value the
# float32 scaler still sends to the true branch and its successor. Where the scale
# is below one, a raw float32 step moves the scaled value by less than a scaled
# step, so the three VARIANTS can land on one side of the threshold; these two
# always straddle it and so also catch a threshold moved by a single float32 step.
CROSSING_VARIANTS = ("crossing_true_side", "crossing_false_side")
ALL_VARIANTS = VARIANTS + CROSSING_VARIANTS


@dataclass(frozen=True)
class ForestArrays:
    offset: np.ndarray
    scale: np.ndarray
    tree_offsets: np.ndarray
    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    is_leaf: np.ndarray
    n_features: int
    strict: np.ndarray = None   # True where the split is BRANCH_LT (value < threshold goes left)


@dataclass(frozen=True)
class ProbeSet:
    rows: np.ndarray        # (n_probes, n_features) raw float32, engine input
    node: np.ndarray        # (n_probes,) global node id each probe targets
    variant: np.ndarray     # (n_probes,) index into ALL_VARIANTS
    internal_nodes: int
    distinct_pairs: int     # distinct (feature, threshold) pairs in the forest
    # nodes whose crossing probes fall back to float32(x*): a non-positive scale, or a
    # decision that is the same for every finite float32 input (no crossing exists)
    no_crossing_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def __len__(self):
        return int(self.rows.shape[0])


def load_forest_arrays(model_path, dtype=np.float64):
    """Forest arrays from an ONNX graph (``.onnx``) or an exported NumPy artifact (``.npz``)."""
    path = Path(model_path)
    if path.suffix == ".onnx":
        from .onnx_artifact import read_onnx_forest
        g = read_onnx_forest(path)
        return ForestArrays(
            offset=g["offset"].astype(dtype), scale=g["scale"].astype(dtype),
            tree_offsets=g["tree_offsets"], left=g["left"], right=g["right"], feature=g["feature"],
            threshold=g["threshold"].astype(dtype), is_leaf=g["is_leaf"], n_features=g["n_features"],
            strict=g["strict"],
        )
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["metadata_json"]))
    strict = data["strict"].astype(bool) if "strict" in data.files else np.zeros(len(data["left"]), dtype=bool)
    return ForestArrays(
        offset=data["offset"].astype(dtype),
        scale=data["scale"].astype(dtype),
        tree_offsets=data["tree_offsets"].astype(np.int64),
        left=data["left"].astype(np.int64),
        right=data["right"].astype(np.int64),
        feature=data["feature"].astype(np.int64),
        threshold=data["threshold"].astype(dtype),
        is_leaf=data["is_leaf"].astype(bool),
        n_features=int(meta.get("n_features", len(data["offset"]))),
        strict=strict,
    )


def _parents(forest):
    parent = np.full(len(forest.left), -1, dtype=np.int64)
    went_left = np.zeros(len(forest.left), dtype=bool)
    internal = np.flatnonzero(~forest.is_leaf)
    parent[forest.left[internal]] = internal
    went_left[forest.left[internal]] = True
    parent[forest.right[internal]] = internal
    return parent, went_left


def _path_rows(forest, targets):
    """One raw row per target node that satisfies every split on its root path."""
    parent, went_left = _parents(forest)
    scaled = np.zeros((len(targets), forest.n_features), dtype=np.float64)
    for i, node in enumerate(targets):
        lo, hi = {}, {}
        cur = int(node)
        while parent[cur] >= 0:
            p = int(parent[cur])
            g, t = int(forest.feature[p]), float(forest.threshold[p])
            if went_left[cur]:
                hi[g] = min(hi.get(g, np.inf), t)   # went left: value <= t (or < t for BRANCH_LT)
            else:
                lo[g] = max(lo.get(g, -np.inf), t)  # went right: value > t (or >= t)
            cur = p
        for g in set(lo) | set(hi):
            a, b = lo.get(g, -np.inf), hi.get(g, np.inf)
            if np.isfinite(a) and np.isfinite(b):
                scaled[i, g] = (a + b) / 2.0
            elif np.isfinite(b):
                scaled[i, g] = b - 1.0
            else:
                scaled[i, g] = a + 1.0
    # invert scaled = (raw - offset) * scale
    raw = scaled / forest.scale + forest.offset
    return raw.astype(np.float32)


def _ordered(x):
    b = np.asarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.where(b >= 0, b, -(b & 0x7FFFFFFF))


def _unordered(k):
    k = np.asarray(k, dtype=np.int64)
    return np.where(k >= 0, k, (-k) | 0x80000000).astype(np.uint32).view(np.float32)


def _goes_true(forest, internal, raw):
    feat = forest.feature[internal]
    with np.errstate(over="ignore", invalid="ignore"):
        z = (raw.astype(np.float32) - forest.offset[feat].astype(np.float32)) * forest.scale[feat].astype(np.float32)
    thr = forest.threshold[internal].astype(np.float32)
    return np.where(forest.strict[internal], z < thr, z <= thr)


def crossing_values(forest, internal, start):
    """Per node, the largest raw float32 whose float32-scaled value takes the true branch.

    Searches outward from ``start`` (float32(x*)) in float32 steps, doubling, then
    bisects to adjacent floats, over finite float32 values only. Returns (found, value);
    nodes with a non-positive scale, or whose decision is the same for every finite
    float32 input (no crossing exists), keep ``start`` clipped to the finite range.
    """
    feat = forest.feature[internal]
    ok = forest.scale[feat] > 0
    fmax = np.finfo(np.float32).max
    kmin, kmax = int(_ordered(np.float32(-fmax))), int(_ordered(np.float32(fmax)))
    k0 = np.clip(_ordered(np.nan_to_num(np.asarray(start, dtype=np.float32), nan=0.0)), kmin, kmax)
    start = _unordered(k0)
    t0 = _goes_true(forest, internal, start)
    lo, hi = k0.copy(), k0.copy()
    found = ~ok
    step = np.ones(len(internal), dtype=np.int64)
    for _ in range(40):
        cand = np.clip(np.where(t0, k0 + step, k0 - step), kmin, kmax)
        g = _goes_true(forest, internal, _unordered(cand))
        new = ~found & (g != t0)
        hi = np.where(new & t0, cand, hi)
        lo = np.where(new & ~t0, cand, lo)
        lo = np.where(~found & ~new & t0, cand, lo)
        hi = np.where(~found & ~new & ~t0, cand, hi)
        found |= new
        step *= 2
    ok &= found
    for _ in range(64):
        active = ok & (hi - lo > 1)
        if not active.any():
            break
        mid = (lo + hi) // 2
        g = _goes_true(forest, internal, _unordered(mid))
        lo = np.where(active & g, mid, lo)
        hi = np.where(active & ~g, mid, hi)
    return ok, np.where(ok, _unordered(lo), start)


def float32_routes(forest, nodes):
    """Per node, whether some finite float32 row reaches it under float32 scaling, and such a row.

    For a positive scale each ancestor's decision is monotone in its raw feature, so a left
    turn at ancestor p bounds the feature above by p's crossing c_A(p) and a right turn bounds
    it below by c_A(p)'s successor: the raw values that follow the path form one float32
    interval per feature. The node is reachable iff every interval is non-empty; the row takes
    a value inside each interval and the scaler offset elsewhere. A node with a non-positive
    scale or no crossing on its path is reported as not routable here.
    """
    parent, went_left = _parents(forest)
    internal = np.flatnonzero(~forest.is_leaf)
    g_all = forest.feature[internal]
    with np.errstate(divide="ignore", invalid="ignore"):
        start = (forest.threshold[internal] / forest.scale[g_all] + forest.offset[g_all]).astype(np.float32)
    found, last_true = crossing_values(forest, internal, start)
    crossing = dict(zip(internal.tolist(), _ordered(last_true).tolist()))
    has = dict(zip(internal.tolist(), found.tolist()))
    kmax = int(_ordered(np.float32(np.finfo(np.float32).max)))
    ok = np.ones(len(nodes), dtype=bool)
    rows = np.tile(forest.offset.astype(np.float32), (len(nodes), 1))
    for i, v in enumerate(np.asarray(nodes, dtype=np.int64)):
        lo, hi = {}, {}
        cur = int(v)
        while parent[cur] >= 0 and ok[i]:
            p = int(parent[cur])
            g = int(forest.feature[p])
            if not has[p]:
                ok[i] = False
            elif went_left[cur]:
                hi[g] = min(hi.get(g, kmax), crossing[p])
            else:
                lo[g] = max(lo.get(g, -kmax), crossing[p] + 1)
            cur = p
        for g in set(lo) | set(hi):
            a, b = lo.get(g, -kmax), hi.get(g, kmax)
            if a > b:
                ok[i] = False
                break
            rows[i, g] = _unordered(np.int64((a + b) // 2))
    return ok, rows


def build_probes(model_path, variants=VARIANTS, reroute=False):
    """Build the boundary probe set for the forest at ``model_path`` (``.onnx`` graph or ``.npz`` artifact).

    ``variants`` selects from ALL_VARIANTS; the default is the three-probe set. With
    ``reroute``, a node that its midpoint row does not reach under float32 gets a row routed
    in the float32 order instead (see ``float32_routes``), where one exists.
    """
    forest = load_forest_arrays(model_path, np.float64)
    internal = np.flatnonzero(~forest.is_leaf)
    feat = forest.feature[internal]
    thr = forest.threshold[internal]
    pairs = np.unique(np.stack([feat, thr.astype(np.float32).view(np.int32)]), axis=1).shape[1]

    base = _path_rows(forest, internal)
    on = (thr / forest.scale[feat] + forest.offset[feat]).astype(np.float32)
    values = {
        "on_threshold": on,
        "one_ulp_below": np.nextafter(on, np.float32(-np.inf)),
        "one_ulp_above": np.nextafter(on, np.float32(np.inf)),
    }
    no_crossing = np.zeros(0, dtype=np.int64)
    if any(v in variants for v in CROSSING_VARIANTS):
        found, last_true = crossing_values(forest, internal, on)
        no_crossing = internal[~found]
        values["crossing_true_side"] = last_true
        fmax = np.finfo(np.float32).max   # a fallback at the largest float32 has no finite successor
        values["crossing_false_side"] = np.minimum(np.nextafter(last_true, np.float32(np.inf)), fmax)
    def assemble(base):
        rows, node, variant = [], [], []
        for k, name in enumerate(ALL_VARIANTS):
            if name not in variants:
                continue
            block = base.copy()
            block[np.arange(len(internal)), feat] = values[name]
            rows.append(block)
            node.append(internal)
            variant.append(np.full(len(internal), k, dtype=np.int64))
        return rows, node, variant

    rows, node, variant = assemble(base)
    if reroute:
        trace = ProbeSet(rows=np.concatenate(rows), node=np.concatenate(node), variant=np.concatenate(variant),
                         internal_nodes=int(len(internal)), distinct_pairs=0)
        hit = _probe_hits(load_forest_arrays(model_path, np.float32), trace, np.float32)
        missed = np.flatnonzero(~hit.reshape(len(rows), len(internal)).any(axis=0))
        if len(missed):
            ok, routed = float32_routes(forest, internal[missed])
            if ok.any():
                base[missed[ok]] = routed[ok]
                rows, node, variant = assemble(base)
    return ProbeSet(
        rows=np.concatenate(rows),
        node=np.concatenate(node),
        variant=np.concatenate(variant),
        internal_nodes=int(len(internal)),
        distinct_pairs=int(pairs),
        no_crossing_nodes=no_crossing,
    )


def _probe_hits(forest, probes, dtype):
    x = probes.rows.astype(dtype)
    scaled = (x - forest.offset) * forest.scale
    targets = probes.node
    tree = np.searchsorted(forest.tree_offsets, targets, side="right") - 1
    cur = forest.tree_offsets[tree].copy()
    idx = np.arange(len(targets))
    hit = cur == targets
    active = ~forest.is_leaf[cur] & ~hit
    while active.any():
        a = np.flatnonzero(active)
        c = cur[a]
        value, thr = scaled[idx[a], forest.feature[c]], forest.threshold[c]
        go_left = np.where(forest.strict[c], value < thr, value <= thr)
        cur[a] = np.where(go_left, forest.left[c], forest.right[c])
        hit[a] = cur[a] == targets[a]
        active[a] = ~forest.is_leaf[cur[a]] & ~hit[a]
    return hit


def probes_reaching_node(model_path, probes, dtype=np.float32):
    """Fraction of probes that pass through their target node under ``dtype`` arithmetic."""
    hit = _probe_hits(load_forest_arrays(model_path, dtype), probes, dtype)
    return float(hit.mean()) if len(hit) else 0.0


def reach_report(model_path, probes, dtype=np.float32):
    """Which targeted nodes no probe reaches, and whether their split is exercised elsewhere.

    A node is unreached when none of its probes passes through it under ``dtype``
    arithmetic (a path interval narrower than float32 resolves after inverse scaling).
    Its (feature, float32 threshold) pair is still exercised if some reached node splits
    on the same pair. An unreached node that no finite float32 row reaches at all is listed
    in ``unreachable_in_float32``; a fault confined to it changes no output. A fault confined
    to an unreached node that some row does reach escapes the probes.
    """
    forest = load_forest_arrays(model_path, dtype)
    hit = _probe_hits(forest, probes, dtype)
    targeted = np.unique(probes.node)
    reached = np.unique(probes.node[hit])
    unreached = np.setdiff1d(targeted, reached)

    def pair(nodes):
        return list(zip(forest.feature[nodes].tolist(),
                        forest.threshold[nodes].astype(np.float32).view(np.int32).tolist()))

    covered = set(pair(reached))
    elsewhere = np.array([p in covered for p in pair(unreached)], dtype=bool)
    routable = float32_routes(load_forest_arrays(model_path, np.float64), unreached)[0] if len(unreached) \
        else np.zeros(0, dtype=bool)
    return {
        "fraction_of_probes_reaching": float(hit.mean()) if len(hit) else 0.0,
        "nodes_targeted": int(len(targeted)),
        "unreached_nodes": unreached.tolist(),
        "unreached_pair_exercised_elsewhere": int(elsewhere.sum()),
        "unreached_pair_not_exercised": unreached[~elsewhere].tolist(),
        # no finite float32 row follows the path: a fault confined to such a node changes no output
        "unreachable_in_float32": unreached[~routable].tolist(),
        "unreached_but_reachable": unreached[routable].tolist(),
    }

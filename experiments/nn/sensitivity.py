"""Gate threshold sensitivity and impact-stratified misses for the NN release-gate study.

Reuses analyze.py's subjects and exact detection probability, but sweeps TAU (label gates)
and REL (logit gates) instead of fixing them at 1e-4, and splits the flipped subjects by
operational impact. Writes results/nn/sensitivity.json and results/nn/sensitivity.md.

Run:  python experiments/nn/sensitivity.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import CLEAN_FP32, ROOT, f1, p_detect, subjects

GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
ROWS, PAIRS = [100, 1000, 5000], [10, 50]
LEVELS = [0.5, 0.95]
BINS = [("1-9 flips", 1, 9), ("10-999 flips", 10, 999), (">=1000 flips or non-finite", 1000, None)]


def masks(z, ref, tau, rel):
    nonfin = ~np.isfinite(z)
    lab = nonfin | (((z > 0) != (ref > 0)) & (np.abs(ref) >= tau))
    with np.errstate(invalid="ignore"):
        log = nonfin | (np.abs(z - ref) / np.maximum(np.abs(ref), 1) > rel)
    return lab, log


def per_pair(mask, pair, npairs):
    out = np.zeros(npairs, bool)
    np.logical_or.at(out, pair, mask)
    return out


def collect():
    subs = []
    for d in sorted(p for p in ROOT.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        ref, y = np.load(d / "ref_test.npy"), np.load(d / "y_test.npy")
        pref = np.load(d / "ref_probe.npy")
        pair = np.load(d / "probe_meta.npz")["pair"]
        npairs = int(pair.max()) + 1
        f1_ref = f1(ref, y)
        for name, base, kind, zt, zp in subjects(d):
            fin = np.isfinite(zt)
            s = {"model": d.name, "deviation": base, "instance": name, "kind": kind,
                 "test_flips": int(((zt > 0) != (ref > 0)).sum()),
                 "flips_above": {}, "nonfinite": int((~fin).sum()),
                 "dF1": f1(np.where(fin, zt, -1.0), y) - f1_ref, "p": {}}
            for t in GRID:
                lt, gt = masks(zt, ref, t, t)
                lp, gp = masks(zp, pref, t, t)
                pl, pg = per_pair(lp, pair, npairs), per_pair(gp, pair, npairs)
                s["flips_above"][t] = int((lt & fin).sum())
                s["p"][t] = {"replay_label": {b: p_detect(lt, b) for b in ROWS},
                             "replay_logit": {b: p_detect(gt, b) for b in ROWS},
                             "probe_label": {k: p_detect(pl, k) for k in PAIRS},
                             "probe_logit": {k: p_detect(pg, k) for k in PAIRS}}
            subs.append(s)
    return subs


GATES = [("label replay @1000", lambda p: p["replay_label"][1000]),
         ("logit replay @100", lambda p: p["replay_logit"][100]),
         ("logit replay @1000", lambda p: p["replay_logit"][1000]),
         ("probe logit @10 pairs", lambda p: p["probe_logit"][10]),
         ("probe logit @50 pairs", lambda p: p["probe_logit"][50]),
         ("logit @100 + probe @10", lambda p: 1 - (1 - p["replay_logit"][100]) * (1 - p["probe_logit"][10])),
         ("logit @1000 + probe @50", lambda p: 1 - (1 - p["replay_logit"][1000]) * (1 - p["probe_logit"][50]))]


def impact_bin(s):
    n = s["test_flips"]
    if s["nonfinite"] or n >= 1000:
        return BINS[2][0]
    return BINS[0][0] if n <= 9 else BINS[1][0]


def sparse_feature_usage():
    """For drop_sparse_feature: how often the zeroed feature is nonzero in the test split, by class."""
    from common import load_dataset
    names_by_ds = {}
    out = []
    for d in sorted(p for p in ROOT.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        desc = meta["faults"].get("drop_sparse_feature", {}).get("desc", "")
        m = re.match(r"(\S+) zeroed", desc)
        if not m:
            continue
        x, y = np.load(d / "x_test.npy", mmap_mode="r"), np.load(d / "y_test.npy")
        if meta["dataset"] not in names_by_ds:
            names_by_ds[meta["dataset"]] = load_dataset(meta["dataset"])[4]
        names = names_by_ds[meta["dataset"]]
        if m.group(1) not in names:
            out.append({"model": d.name, "feature": m.group(1), "note": "feature index unknown"})
            continue
        nz = np.asarray(x[:, names.index(m.group(1))]) != 0
        out.append({"model": d.name, "feature": m.group(1), "nonzero_benign": int((nz & (y == 0)).sum()),
                    "nonzero_attack": int((nz & (y == 1)).sum()), "rows": int(len(y))})
    return out


def main():
    subs = collect()
    clean = [s for s in subs if s["deviation"] in CLEAN_FP32]
    flipped = [s for s in subs if s["test_flips"] > 0 or s["nonfinite"] > 0]
    lines = ["# Gate sensitivity and impact (NN study)", "",
             f"{len(subs)} subjects; {len(flipped)} change at least one test verdict or emit a non-finite value; "
             f"{len(clean)} are clean FP32 runtimes (false-alarm check). TAU (label gates) = REL (logit gates) = t.", ""]

    lines += ["## False alarms on clean FP32 runtimes", "",
              "Clean subjects that some gate fails with probability > 0 at its largest budget.", "",
              "| t | label replay @5000 | logit replay @5000 | probe label @50 | probe logit @50 |", "|---|---|---|---|---|"]
    fa = {}
    for t in GRID:
        c = [sum(s["p"][t][k][b] > 0 for s in clean)
             for k, b in [("replay_label", 5000), ("replay_logit", 5000), ("probe_label", 50), ("probe_logit", 50)]]
        fa[t] = c
        lines.append(f"| {t:g} | " + " | ".join(f"{v} / {len(clean)}" for v in c) + " |")

    lines += ["", "## Misses among subjects that change a verdict", "",
              "Missed = detection probability below the level.", ""]
    miss = {}
    for lvl in LEVELS:
        lines += [f"### Detection probability >= {lvl}", "",
                  "| gate | " + " | ".join(f"t={t:g}" for t in GRID) + " |", "|---|" + "---|" * len(GRID)]
        for gname, fn in GATES:
            row = [sum(fn(s["p"][t]) < lvl for s in flipped) for t in GRID]
            miss[(lvl, gname)] = row
            lines.append(f"| {gname} | " + " | ".join(f"{v} / {len(flipped)}" for v in row) + " |")
        lines.append("")

    t0 = 1e-4
    unreachable = [s for s in flipped if s["nonfinite"] == 0 and s["flips_above"][t0] == 0]
    lines += [f"Subjects whose every test flip lies at |reference margin| < {t0:g} (no label gate at that tau can "
              f"fail them on recorded rows): {len(unreachable)} / {len(flipped)}.", ""]

    lines += ["## Misses by impact (t = 1e-4)", "",
              "| impact | n | median |dF1| | " + " | ".join(f"{g} (p<0.5 / p<0.95)" for g, _ in GATES) + " |",
              "|---|---|---|" + "---|" * len(GATES)]
    by = defaultdict(list)
    for s in flipped:
        by[impact_bin(s)].append(s)
    strat = {}
    for b, _, _ in BINS:
        sel = by[b]
        cells = [f"{sum(fn(s['p'][t0]) < 0.5 for s in sel)} / {sum(fn(s['p'][t0]) < 0.95 for s in sel)}"
                 for _, fn in GATES]
        med = float(np.median([abs(s["dF1"]) for s in sel])) if sel else 0.0
        strat[b] = {"n": len(sel), "median_abs_dF1": med, "cells": cells}
        lines.append(f"| {b} | {len(sel)} | {med:.4f} | " + " | ".join(cells) + " |")
    op = [s for s in flipped if abs(s["dF1"]) >= 1e-3 or s["nonfinite"]]
    lines += ["", f"Operationally visible (|dF1| >= 0.001 or non-finite): {len(op)} / {len(flipped)}; "
              f"label replay @1000 misses {sum(s['p'][t0]['replay_label'][1000] < 0.5 for s in op)} of them (p<0.5).", ""]

    usage = sparse_feature_usage()
    lines += ["## drop_sparse_feature: is the zeroed feature ever nonzero in recorded traffic?", "",
              "| model | feature | nonzero benign | nonzero attack | test rows |", "|---|---|---|---|---|"]
    for u in usage:
        lines.append(f"| {u['model']} | {u['feature']} | {u.get('nonzero_benign', '?')} | "
                     f"{u.get('nonzero_attack', '?')} | {u.get('rows', '?')} |")

    (ROOT / "sensitivity.md").write_text("\n".join(lines) + "\n")
    (ROOT / "sensitivity.json").write_text(json.dumps(
        {"grid": GRID, "false_alarms": {str(k): v for k, v in fa.items()},
         "misses": {f"{l}|{g}": v for (l, g), v in miss.items()}, "impact": strat,
         "unreachable_by_label_gate": len(unreachable), "flipped": len(flipped),
         "operational": len(op), "sparse_feature_usage": usage}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Aggregate every model dir under results/nn into the study tables.

Subjects: (model, deviation), deviation = a runtime (Mac/Jetson) or a seeded fault.
Gate at TAU / REL (chosen once on the pilot model's flip-rate-by-margin curve, then held fixed
for every model; sensitivity.py sweeps them):
  replay-label  B recorded rows; fail on verdict flip at |ref| >= TAU or non-finite
  replay-logit  B recorded rows; fail on |z - ref| / max(|ref|, 1) > REL or non-finite
  probe-label   K boundary pairs (12 probes); verdict flip at |ref| >= TAU or non-finite
  probe-logit   K boundary pairs; relative delta > REL or non-finite
Detection = exact probability that a random draw of the budget contains a failing unit.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results" / "nn"
TAU, REL = 1e-4, 1e-4
ROWS, PAIRS = [100, 1000, 5000], [1, 5, 10, 50]
CLEAN_FP32 = {"mac_ort_cpu", "mac_ort_coreml", "jetson_ort_cpu", "jetson_trt_fp32", "jetson_ort_cuda_notf32"}


def p_detect(bad, budget):
    n, nb = len(bad), int(bad.sum())
    b = min(budget, n)
    if nb == 0:
        return 0.0
    if nb > n - b:
        return 1.0
    return float(1 - np.exp(np.sum(np.log1p(-nb / (n - np.arange(b))))))


def masks(z, ref):
    nonfin = ~np.isfinite(z)
    lab = nonfin | (((z > 0) != (ref > 0)) & (np.abs(ref) >= TAU))
    with np.errstate(invalid="ignore"):
        log = nonfin | (np.abs(z - ref) / np.maximum(np.abs(ref), 1) > REL)
    return lab, log


def f1(z, y):
    p = z > 0
    tp, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
    return float(2 * tp / (2 * tp + fp + fn))


def subjects(d):
    """yield (deviation name, kind, test logits, probe logits)."""
    for p in sorted(d.glob("logit_test_*.npy")):
        name = p.stem[len("logit_test_"):]
        q = d / f"logit_probe_{name}.npy"
        if q.exists():
            base = re.sub(r"_r\d+$", "", name) if name.startswith("jetson_") else name
            yield name, base, "runtime", np.load(p).astype(np.float64), np.load(q).astype(np.float64)
    meta = json.loads((d / "meta.json").read_text())
    for fname, fm in meta["faults"].items():
        yield (fname, fname, f"fault_{fm['kind']}",
               np.load(d / "faults" / f"logit_test_{fname}.npy").astype(np.float64),
               np.load(d / "faults" / f"logit_probe_{fname}.npy").astype(np.float64))


def main():
    rows = []
    level_flips = defaultdict(list)
    for d in sorted(p for p in ROOT.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        ref, y = np.load(d / "ref_test.npy"), np.load(d / "y_test.npy")
        pref = np.load(d / "ref_probe.npy")
        pm = np.load(d / "probe_meta.npz"); tgt, pair = pm["target"], pm["pair"]
        npairs = pair.max() + 1
        f1_ref = f1(ref, y)
        for name, base, kind, zt, zp in subjects(d):
            lt, gt = masks(zt, ref)
            lp, gp = masks(zp, pref)
            pl = np.zeros(npairs, bool); np.logical_or.at(pl, pair, lp)
            pg = np.zeros(npairs, bool); np.logical_or.at(pg, pair, gp)
            fin = np.isfinite(zt)
            r = {"model": d.name, "dataset": meta["dataset"], "arch": meta["arch"], "seed": meta["seed"],
                 "deviation": base, "instance": name, "kind": kind,
                 "test_flips": int(((zt > 0) != (ref > 0)).sum()), "test_rows": int(len(zt)),
                 "nonfinite": int((~fin).sum()),
                 "max_rel_delta": float((np.abs(zt - ref) / np.maximum(np.abs(ref), 1))[fin].max()) if fin.any() else None,
                 "dF1": f1(np.where(fin, zt, -1.0), y) - f1_ref,
                 "replay_label": {b: p_detect(lt, b) for b in ROWS},
                 "replay_logit": {b: p_detect(gt, b) for b in ROWS},
                 "probe_label": {k: p_detect(pl, k) for k in PAIRS},
                 "probe_logit": {k: p_detect(pg, k) for k in PAIRS}}
            rows.append(r)
            if kind == "runtime":
                flip = ~np.isfinite(zp) | ((zp > 0) != (pref > 0))
                level_flips[base].append([float(flip[np.abs(tgt) == m].mean()) for m in sorted(set(np.abs(tgt)))])
    (ROOT / "analysis_rows.json").write_text(json.dumps(rows, indent=1))

    def agg(sel, key, b):
        v = [r[key][b] for r in sel]
        return f"{np.mean(v):.2f}" if v else "-"

    lines = [f"# NN release-gate study: {len({r['model'] for r in rows})} models", "",
             f"tau={TAU}, rel={REL}. Cells: mean detection probability over models (and engine repeats).", ""]
    # RQ1
    lines += ["## RQ1 runtime divergence on recorded test rows", "",
              "| dataset | arch | runtime | n | verdict flips (mean) | flips max | non-finite (mean) | max rel delta | dF1 (mean) |",
              "|---|---|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "runtime":
            groups[(r["dataset"], r["arch"], r["deviation"])].append(r)
    for (ds, ar, dev), sel in sorted(groups.items()):
        mr = [s["max_rel_delta"] for s in sel if s["max_rel_delta"] is not None]
        lines.append(f"| {ds} | {ar} | {dev} | {len(sel)} | {np.mean([s['test_flips'] for s in sel]):.1f} | "
                     f"{max(s['test_flips'] for s in sel)} | {np.mean([s['nonfinite'] for s in sel]):.0f} | "
                     f"{(max(mr) if mr else float('nan')):.2e} | {np.mean([s['dF1'] for s in sel]):+.4f} |")
    # RQ2/RQ3 gates by deviation
    lines += ["", "## Gate detection by deviation (all models)", "",
              "| deviation | kind | n | median test flips | label replay " + "/".join(map(str, ROWS)) +
              " | logit replay " + "/".join(map(str, ROWS)) + " | probe label K=" + "/".join(map(str, PAIRS)) +
              " | probe logit K=" + "/".join(map(str, PAIRS)) + " |", "|---|---|---|---|---|---|---|---|"]
    bydev = defaultdict(list)
    for r in rows:
        bydev[(r["deviation"], r["kind"])].append(r)
    order = lambda k: (k[1] != "runtime", k[1], k[0])  # noqa: E731
    for (dev, kind), sel in sorted(bydev.items(), key=lambda kv: order(kv[0])):
        lines.append(f"| {dev} | {kind} | {len(sel)} | {np.median([s['test_flips'] for s in sel]):.0f} | "
                     + " / ".join(agg(sel, "replay_label", b) for b in ROWS) + " | "
                     + " / ".join(agg(sel, "replay_logit", b) for b in ROWS) + " | "
                     + " / ".join(agg(sel, "probe_label", k) for k in PAIRS) + " | "
                     + " / ".join(agg(sel, "probe_logit", k) for k in PAIRS) + " |")
    # where does each gate miss?
    lines += ["", "## Misses: deviations with >=1 verdict flip on test that a gate misses (p<0.5)", "",
              "| gate @ budget | missed / subjects with flips |", "|---|---|"]
    flipped = [r for r in rows if r["deviation"] not in CLEAN_FP32 and r["test_flips"] > 0]
    for key, b in [("replay_label", 1000), ("replay_logit", 100), ("replay_logit", 1000),
                   ("probe_label", 10), ("probe_logit", 10), ("probe_logit", 50)]:
        miss = [r for r in flipped if r[key][b] < 0.5]
        lines.append(f"| {key} @ {b} | {len(miss)} / {len(flipped)} |")
    # combined gate: logit replay on B rows OR probe-logit on K pairs (independent draws)
    for b, k in [(100, 10), (1000, 50)]:
        miss = [r for r in flipped if 1 - (1 - r["replay_logit"][b]) * (1 - r["probe_logit"][k]) < 0.5]
        lines.append(f"| logit replay @ {b} + probe logit @ {k} | {len(miss)} / {len(flipped)} |")
    # deviations invisible on the recorded rows but flipping probes
    hidden = [r for r in rows if r["deviation"] not in CLEAN_FP32 and r["test_flips"] == 0
              and r["replay_logit"][5000] < 0.5 and r["probe_label"][50] >= 0.5]
    lines += ["", f"Deviations with no effect on recorded rows (logit replay @5000 < 0.5) "
              f"that still flip probe verdicts (probe label @50 >= 0.5): {len(hidden)}"]
    lines += [f"- {r['model']} {r['deviation']}" for r in hidden]
    # RQ3 flip rate by margin level
    lines += ["", "## Probe flip rate by |reference margin| (mean over models)", "",
              "| runtime | " + " | ".join(f"{m:.0e}" for m in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]) + " |",
              "|---|" + "---|" * 6]
    for dev, v in sorted(level_flips.items()):
        lines.append(f"| {dev} | " + " | ".join(f"{x:.3f}" for x in np.mean(v, axis=0)) + " |")
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

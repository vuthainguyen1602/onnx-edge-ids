"""Mac side, after run_jetson_gpu.py: what changes when the GPU is in the loop.

A. ORT CUDA EP as a runtime (default vs use_tf32=0): verdict flips, non-finite, max relative
   delta, and whether the gates raise a false alarm, next to the runtimes already measured.
B. Seeded faults executed on ORT CPU (first pass) vs TensorRT FP32/TF32 vs ORT CUDA: does the
   gate's detection probability for a fault change with the backend that runs it?

Writes results/nn/gpu_summary.md and gpu_summary.json.
usage: python experiments/nn/analyze_gpu.py
"""
import json
from collections import Counter, defaultdict

import numpy as np

from analyze import REL, ROOT, TAU, masks, p_detect

ROWS, PAIRS = [100, 1000], [10, 50]
ORT_NAMES = ["jetson_ort_cuda", "jetson_ort_cuda_notf32"]


def gate_probs(zt, ref, zp, pref, pair, npairs):
    lt, gt = masks(zt, ref)
    lp, gp = masks(zp, pref)
    pl = np.zeros(npairs, bool); np.logical_or.at(pl, pair, lp)
    pg = np.zeros(npairs, bool); np.logical_or.at(pg, pair, gp)
    return {"label@1000": p_detect(lt, 1000), "logit@100": p_detect(gt, 100), "logit@1000": p_detect(gt, 1000),
            "probe_logit@10": p_detect(pg, 10), "probe_logit@50": p_detect(pg, 50)}


def stats(z, ref):
    fin = np.isfinite(z)
    rel = np.abs(z - ref) / np.maximum(np.abs(ref), 1)
    return {"flips": int(((z > 0) != (ref > 0)).sum()), "nonfinite": int((~fin).sum()),
            "max_rel": float(rel[fin].max()) if fin.any() else None}


def main():
    runtime_rows, fault_rows, repeat_rows, placements = [], [], [], {}
    for d in sorted(p for p in ROOT.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        ref, pref = np.load(d / "ref_test.npy"), np.load(d / "ref_probe.npy")
        pair = np.load(d / "probe_meta.npz")["pair"]; npairs = int(pair.max()) + 1
        for name in ORT_NAMES:
            r0 = d / f"logit_test_{name}.npy"
            for k in range(1, 10):
                rk = d / f"logit_test_{name}_r{k}.npy"
                if not (r0.exists() and rk.exists()):
                    continue
                a, b = np.load(r0), np.load(rk)
                pa, pb = np.load(d / f"logit_probe_{name}.npy"), np.load(d / f"logit_probe_{name}_r{k}.npy")
                repeat_rows.append({"model": d.name, "runtime": name, "repeat": k,
                                    "identical": bool(np.array_equal(a, b) and np.array_equal(pa, pb)),
                                    "max_abs": float(max(np.abs(a - b).max(), np.abs(pa - pb).max()))})
        gm = d / "gpu_meta.json"
        if gm.exists():
            placements[d.name] = json.loads(gm.read_text())
        for name in ORT_NAMES:
            t, p = d / f"logit_test_{name}.npy", d / f"logit_probe_{name}.npy"
            if t.exists() and p.exists():
                zt, zp = np.load(t).astype(np.float64), np.load(p).astype(np.float64)
                runtime_rows.append({"model": d.name, "runtime": name, **stats(zt, ref),
                                     "gates": gate_probs(zt, ref, zp, pref, pair, npairs)})
        for fname in meta["faults"]:
            fd = d / "faults"
            backends = {"ort_cpu": fname}
            for f in fd.glob(f"logit_test_{fname}__*.npy"):
                backends[f.stem.split("__", 1)[1]] = f.stem[len("logit_test_"):]
            for backend, tag in backends.items():
                t, p = fd / f"logit_test_{tag}.npy", fd / f"logit_probe_{tag}.npy"
                if not (t.exists() and p.exists()):
                    continue
                zt, zp = np.load(t).astype(np.float64), np.load(p).astype(np.float64)
                fault_rows.append({"model": d.name, "fault": fname, "backend": backend, **stats(zt, ref),
                                   "gates": gate_probs(zt, ref, zp, pref, pair, npairs)})

    lines = ["# GPU runs: ORT CUDA EP and faults on the GPU", "", f"tau={TAU}, rel={REL}.", ""]
    lines += ["## A. ORT CUDA EP as a runtime", ""]
    if runtime_rows:
        lines += ["| runtime | models | flips (sum / max) | non-finite | max rel delta | false alarm: logit@1000 > 0 | probe_logit@50 > 0 |",
                  "|---|---|---|---|---|---|---|"]
        by = defaultdict(list)
        for r in runtime_rows:
            by[r["runtime"]].append(r)
        for name, rs in by.items():
            lines.append(f"| {name} | {len(rs)} | {sum(r['flips'] for r in rs)} / {max(r['flips'] for r in rs)} | "
                         f"{sum(r['nonfinite'] for r in rs)} | {max(r['max_rel'] or 0 for r in rs):.2e} | "
                         f"{sum(r['gates']['logit@1000'] > 0 for r in rs)} | {sum(r['gates']['probe_logit@50'] > 0 for r in rs)} |")
        ops = defaultdict(Counter)
        for m, g in placements.items():
            for name, v in g.get("ort", {}).items():
                for k, n in (v.get("placement") or {}).items():
                    ops[name][k] += n
        lines += ["", "Op placement summed over models (op@provider: nodes):", ""]
        for name, c in ops.items():
            lines.append(f"- {name}: " + ", ".join(f"{k} {n}" for k, n in sorted(c.items())))
    else:
        lines.append("No ORT CUDA outputs found yet.")

    lines += ["", "### Run-to-run repeatability (fresh session per repeat, vs repeat 0)", ""]
    if repeat_rows:
        lines += ["| runtime | (model, repeat) pairs | bit-identical | max abs diff |", "|---|---|---|---|"]
        by = defaultdict(list)
        for r in repeat_rows:
            by[r["runtime"]].append(r)
        for name, rs in by.items():
            lines.append(f"| {name} | {len(rs)} | {sum(r['identical'] for r in rs)} | {max(r['max_abs'] for r in rs):.2e} |")
    else:
        lines.append("No ORT CUDA repeats found (run with --ort-repeats 3).")

    lines += ["", "## B. Faults by backend (mean detection probability over models)", ""]
    if fault_rows:
        keys = ["label@1000", "logit@100", "logit@1000", "probe_logit@10", "probe_logit@50"]
        lines += ["| fault | backend | n | median flips | non-finite | " + " | ".join(keys) + " |",
                  "|---|---|---|---|---|" + "---|" * len(keys)]
        grp = defaultdict(list)
        for r in fault_rows:
            grp[(r["fault"], r["backend"])].append(r)
        for (f, b), rs in sorted(grp.items()):
            lines.append(f"| {f} | {b} | {len(rs)} | {int(np.median([r['flips'] for r in rs]))} | "
                         f"{sum(r['nonfinite'] for r in rs)} | "
                         + " | ".join(f"{np.mean([r['gates'][k] for r in rs]):.2f}" for k in keys) + " |")
        # does the verdict of a gate change with the backend?
        flips = defaultdict(dict)
        for r in fault_rows:
            flips[(r["model"], r["fault"])][r["backend"]] = r["gates"]["logit@1000"] >= 0.5
        changed = [(k, v) for k, v in flips.items() if len(set(v.values())) > 1]
        lines += ["", f"(model, fault) pairs where logit@1000 detection (p >= 0.5) differs across backends: "
                      f"{len(changed)} / {len(flips)}"]
        lines += [f"- {m} {f}: {v}" for (m, f), v in changed[:30]]
    else:
        lines.append("No GPU fault outputs found yet.")

    (ROOT / "gpu_summary.md").write_text("\n".join(lines) + "\n")
    (ROOT / "gpu_summary.json").write_text(json.dumps({"runtime": runtime_rows, "repeats": repeat_rows, "faults": fault_rows}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

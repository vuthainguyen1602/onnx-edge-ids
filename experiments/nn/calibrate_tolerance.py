"""Per-precision tolerance for the logit gates (Mac side, after the GPU passes).

At tau=rel=1e-4 against the FP32 reference, every reduced-precision engine (TF32, FP16, INT8)
raises a false alarm on every model, so its fault "detection" says nothing. This script asks what
tolerance each precision needs, and what the gates still catch once it is set. Strategies:

  S0 fixed      rel = 1e-4 against the FP32 reference (the default gate).
  S1 global     one rel per precision, leave-one-model-out: the max relative delta of the clean
                engines of the other 17 models (all repeats), applied to the held-out model.
  S2 per-model  rel = max relative delta of clean repeat 0 on a random half of the rows (pairs for
                probes); false alarms and detection measured on the other half, all repeats.
  S3 rebaseline reference = clean repeat 0 of the same precision, rel = 1e-4. A repeat other than 0
                is a rebuilt engine (TRT tactic choice), so its false alarm is the rebuild risk.

Non-finite outputs always fail a gate. Faults are compared with the reference of the strategy
(FP32 for S0-S2, the clean engine for S3) and executed on the same backend and precision.

Writes results/nn/tolerance_summary.md and tolerance_summary.json.
usage: python experiments/nn/calibrate_tolerance.py
"""
import json
from collections import defaultdict

import numpy as np

from analyze import REL, ROOT, p_detect

# precision -> list of (backend, clean runtime prefix, fault suffix)
BACKENDS = {
    "fp32": [("trt", "jetson_trt_fp32_r", "trt_fp32")],
    "tf32": [("trt", "jetson_trt_tf32_r", "trt_tf32"), ("ort_cuda", "jetson_ort_cuda", "ort_cuda")],
    "fp16": [("trt", "jetson_trt_fp16_r", "trt_fp16")],
    "int8": [("trt", "jetson_trt_int8_r", "trt_int8")],
}
REPLAY, PROBE = 1000, 50
SEED = 0


def clean_names(prefix):
    if prefix.endswith("_r"):
        return [f"{prefix}{k}" for k in range(3)]
    return [prefix, f"{prefix}_r1", f"{prefix}_r2"]


def rel_delta(z, ref):
    with np.errstate(invalid="ignore"):
        return np.abs(z - ref) / np.maximum(np.abs(ref), 1)


def bad_rows(z, ref, rel):
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(z) | (rel_delta(z, ref) > rel)


def bad_pairs(z, ref, rel, pair, npairs):
    out = np.zeros(npairs, bool)
    np.logical_or.at(out, pair, bad_rows(z, ref, rel))
    return out


def finite_max(v):
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else 0.0


def load_model(d):
    meta = json.loads((d / "meta.json").read_text())
    m = {"name": d.name, "faults": list(meta["faults"]),
         "ref": np.load(d / "ref_test.npy").astype(np.float64),
         "pref": np.load(d / "ref_probe.npy").astype(np.float64),
         "pair": np.load(d / "probe_meta.npz")["pair"]}
    m["npairs"] = int(m["pair"].max()) + 1
    rng = np.random.default_rng(SEED)
    m["cal_rows"] = rng.random(len(m["ref"])) < 0.5
    m["cal_pairs"] = rng.random(m["npairs"]) < 0.5

    def ld(p):
        return np.load(p).astype(np.float64) if p.exists() else None
    m["clean"], m["fault"] = {}, {}
    for prec, bes in BACKENDS.items():
        for be, prefix, fsuf in bes:
            reps = []
            for n in clean_names(prefix):
                t, p = ld(d / f"logit_test_{n}.npy"), ld(d / f"logit_probe_{n}.npy")
                if t is not None and p is not None:
                    reps.append((t, p))
            m["clean"][(prec, be)] = reps
            for f in m["faults"]:
                t = ld(d / "faults" / f"logit_test_{f}__{fsuf}.npy")
                p = ld(d / "faults" / f"logit_probe_{f}__{fsuf}.npy")
                if t is not None and p is not None:
                    m["fault"][(prec, be, f)] = (t, p)
    return m


def gates(m, z, zp, ref, pref, rel_t, rel_p, rows=None, pairs=None):
    bt = bad_rows(z, ref, rel_t)
    bp = bad_pairs(zp, pref, rel_p, m["pair"], m["npairs"])
    if rows is not None:
        bt, bp = bt[rows], bp[pairs]
    return p_detect(bt, REPLAY), p_detect(bp, PROBE)


def main():
    models = [load_model(d) for d in sorted(p for p in ROOT.iterdir() if (p / "meta.json").exists())]
    # clean max relative delta per (precision, backend, model), test and probe
    cmax = {}
    for m in models:
        for key, reps in m["clean"].items():
            if reps:
                cmax[(key, m["name"])] = (max(finite_max(rel_delta(t, m["ref"])) for t, _ in reps),
                                          max(finite_max(rel_delta(p, m["pref"])) for _, p in reps))
    rows, tol = [], defaultdict(list)
    for m in models:
        for key, reps in m["clean"].items():
            if not reps:
                continue
            prec, be = key
            others = [v for (k, n), v in cmax.items() if k == key and n != m["name"]]
            t0, p0 = reps[0]
            ev_r, ev_p = ~m["cal_rows"], ~m["cal_pairs"]
            with np.errstate(invalid="ignore"):
                s2 = (finite_max(rel_delta(t0, m["ref"])[m["cal_rows"]]),
                      finite_max(rel_delta(p0, m["pref"])[np.isin(m["pair"], np.flatnonzero(m["cal_pairs"]))]))
            strat = {  # name -> (ref_t, ref_p, rel_t, rel_p, eval rows, eval pairs)
                "S0 fixed": (m["ref"], m["pref"], REL, REL, None, None),
                "S1 global": (m["ref"], m["pref"], max(o[0] for o in others), max(o[1] for o in others), None, None),
                "S2 per-model": (m["ref"], m["pref"], s2[0], s2[1], ev_r, ev_p),
                "S3 rebaseline": (t0, p0, REL, REL, None, None),
            }
            for s, (rt, rp, lt, lp, er, ep) in strat.items():
                tol[(prec, be, s)].append((lt, lp))
                fa = [gates(m, t, p, rt, rp, lt, lp, er, ep) for t, p in reps]
                det = {}
                for f in m["faults"]:
                    if (prec, be, f) in m["fault"]:
                        t, p = m["fault"][(prec, be, f)]
                        det[f] = gates(m, t, p, rt, rp, lt, lp, er, ep)
                rows.append({"model": m["name"], "precision": prec, "backend": be, "strategy": s,
                             "rel_test": lt, "rel_probe": lp, "repeats": len(reps),
                             "fa_replay": [a for a, _ in fa], "fa_probe": [b for _, b in fa],
                             "clean_nonfinite": int(sum((~np.isfinite(t)).sum() for t, _ in reps)),
                             "det": det})
    (ROOT / "tolerance_summary.json").write_text(json.dumps(rows, indent=1))

    lines = ["# Per-precision tolerance for the logit gates", "",
             f"Gates: logit replay on {REPLAY} rows, probe logit on {PROBE} pairs. False alarm = mean P(gate fires) "
             "on clean engines (all repeats); 'models alarmed' counts models where any repeat fires with p >= 0.5. "
             "Detection = mean P(gate fires) over (model, fault) on the same backend and precision. "
             "S2 cells use the held-out half only.", ""]
    lines += ["| precision | backend | strategy | rel test (median / max) | false alarm replay | false alarm probe | "
              "models alarmed | faults n | detection replay | detection probe | faults missed (replay p<0.5) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[(r["precision"], r["backend"], r["strategy"])].append(r)
    for (prec, be, s), rs in by.items():
        rels = [r["rel_test"] for r in rs]
        far = np.mean([x for r in rs for x in r["fa_replay"]])
        fap = np.mean([x for r in rs for x in r["fa_probe"]])
        alarmed = sum(max(max(r["fa_replay"]), max(r["fa_probe"])) >= 0.5 for r in rs)
        dets = [v for r in rs for v in r["det"].values()]
        if dets:
            dr, dp = np.mean([a for a, _ in dets]), np.mean([b for _, b in dets])
            miss = sum(a < 0.5 for a, _ in dets)
            dcells = f"{len(dets)} | {dr:.2f} | {dp:.2f} | {miss}"
        else:
            dcells = "0 | - | - | -"
        lines.append(f"| {prec} | {be} | {s} | {np.median(rels):.1e} / {max(rels):.1e} | {far:.2f} | {fap:.2f} | "
                     f"{alarmed} / {len(rs)} | {dcells} |")

    nonfin = [(r["model"], r["precision"], r["clean_nonfinite"]) for r in rows
              if r["strategy"] == "S0 fixed" and r["clean_nonfinite"]]
    lines += ["", "Clean engines with non-finite outputs (any repeat; these fail every strategy):", ""]
    lines += [f"- {m} {p}: {n} non-finite values" for m, p, n in nonfin] or ["- none"]

    lines += ["", "## Detection by fault (logit replay, mean over models)", "",
              "| precision | backend | fault | " + " | ".join(by_s := ["S0 fixed", "S1 global", "S2 per-model", "S3 rebaseline"]) + " |",
              "|---|---|---|" + "---|" * len(by_s)]
    cell = defaultdict(list)
    for r in rows:
        for f, (a, _) in r["det"].items():
            cell[(r["precision"], r["backend"], f, r["strategy"])].append(a)
    keys = sorted({k[:3] for k in cell})
    for prec, be, f in keys:
        lines.append(f"| {prec} | {be} | {f} | " + " | ".join(
            f"{np.mean(cell[(prec, be, f, s)]):.2f}" if cell.get((prec, be, f, s)) else "-" for s in by_s) + " |")
    (ROOT / "tolerance_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

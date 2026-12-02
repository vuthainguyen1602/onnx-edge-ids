"""exp51, Mac side: margins as the default comparison, contiguous replay, probe saturation.

Reads results/exp51 after exp51_prepare.py and exp51_board.py. Reference: ONNX Runtime on the board
(tag cpu123 = 1.23.2 CPU provider, the paper's board release; cuda124 = 1.24 with the CUDA provider
requested). Candidates: the float32 NumPy traversal (a correct runtime, so any failure is a false alarm),
the float64 traversal (runtime question) and the training framework (converter question).

Checks on one row: label (p > 0.5 differs); conf (label, or |dp| > 1e-5, the paper's gate); margin
(label, or |dm| > 1e-4 on logistic models, the margin being the score before the transform; on random
forests the margin is the probability, so margin = conf); margin_rel (|dm| > 1e-4 * max(1, |m|)).

Q2  replay pass probability (1-q)^2000 and data-free gate verdicts per check, per model and candidate.
Q3  share of contiguous 2,000-row windows of the test split (file order) that pass, against (1-q)^2000.
Q5  share of probes (and test rows) where ONNX Runtime's probability is within 1e-5 of 0 or 1.

Writes research/code/results/exp51_margin_contiguous_saturation.json and prints the tables.
usage: python research/code/experiments/exp51_analyze.py results/exp51
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

TOL_P, TOL_M, N_REPLAY = 1e-5, 1e-4, 2000
OUT = Path(__file__).resolve().parent.parent / "results" / "exp51_margin_contiguous_saturation.json"


def col(a):
    a = np.asarray(a, dtype=np.float64)
    return a[:, -1] if a.ndim == 2 else a


def sigmoid(m):
    return 0.5 * (1.0 + np.tanh(0.5 * m))


def trips(p_c, m_c, p_r, m_r, logistic):
    lab = (p_c > 0.5) != (p_r > 0.5)
    conf = lab | (np.abs(p_c - p_r) > TOL_P)
    if logistic:
        dm = np.abs(m_c - m_r)
        margin = lab | (dm > TOL_M)
        margin_rel = lab | (dm > TOL_M * np.maximum(1.0, np.abs(m_r)))
    else:
        margin = margin_rel = conf
    return {"label": lab, "conf": conf, "margin": margin, "margin_rel": margin_rel}


def contiguous_pass(bad, w=N_REPLAY):
    if len(bad) < w:
        return None
    c = np.concatenate([[0], np.cumsum(bad.astype(np.int64))])
    return float(((c[w:] - c[:-w]) == 0).mean())


def main():
    root = Path(sys.argv[1])
    rep = {"tol_probability": TOL_P, "tol_margin": TOL_M, "replay_rows": N_REPLAY, "models": {}}
    for d in sorted(p for p in root.glob("*/*") if (p / "forest.pkl").exists()):
        name = f"{d.parent.name}/{d.name}"
        refs = [t for t in ("cpu123", "cuda124") if (d / f"{t}_prob_test.npy").exists()]
        if not refs or not (d / "np32_score_test.npy").exists():
            print("incomplete", name); continue
        logistic = not d.name.startswith(("sklearn_rf", "deployed_rf"))
        entry = {"logistic": logistic, "reference": {}}
        for ref in refs:
            r = {}
            for s in ("test", "crossing", "three"):
                p_r, m_r = col(np.load(d / f"{ref}_prob_{s}.npy")), col(np.load(d / f"{ref}_margin_{s}.npy"))
                if not logistic:
                    m_r = p_r
                cands = {}
                for tag in ("np32", "np64"):
                    m = col(np.load(d / f"{tag}_score_{s}.npy"))
                    cands[{"np32": "float32", "np64": "float64"}[tag]] = (sigmoid(m) if logistic else m, m)
                if (d / f"fw_prob_{s}.npy").exists():
                    cands["framework"] = (np.load(d / f"fw_prob_{s}.npy"), np.load(d / f"fw_margin_{s}.npy"))
                out = {"rows": int(len(p_r)),
                       "saturated_share": float((np.minimum(p_r, 1 - p_r) < TOL_P).mean()),
                       "ort_margin_check": float(np.abs(sigmoid(m_r) - p_r).max()) if logistic else None,
                       "candidates": {}}
                for c, (p_c, m_c) in cands.items():
                    t = trips(p_c, m_c, p_r, m_r, logistic)
                    o = {}
                    for k, bad in t.items():
                        q = float(bad.mean())
                        o[k] = {"rows_tripped": int(bad.sum()),
                                "uniform_pass": float((1 - q) ** N_REPLAY) if s == "test" else None,
                                "contiguous_pass": contiguous_pass(bad) if s == "test" else None,
                                "gate_fails": bool(bad.any())}
                    o["max_abs_margin_diff"] = float(np.abs(m_c - m_r).max())
                    o["max_abs_prob_diff"] = float(np.abs(p_c - p_r).max())
                    out["candidates"][c] = o
                r[s] = out
            entry["reference"][ref] = r
        if len(refs) == 2:
            entry["cpu123_vs_cuda124"] = {
                s: {k: float(np.abs(col(np.load(d / f"cpu123_{k}_{s}.npy")) - col(np.load(d / f"cuda124_{k}_{s}.npy"))).max())
                    for k in ("prob", "margin")} for s in ("test", "crossing", "three")}
            mp = d / "cuda124_meta.json"
            if mp.exists():
                entry["cuda124_placement"] = {g: v["placement"] for g, v in json.loads(mp.read_text())["graphs"].items()}
        rep["models"][name] = entry
    OUT.write_text(json.dumps(rep, indent=1))

    ref = "cpu123"
    def cell(e, s, c, k, f):
        try:
            return e["reference"][ref][s]["candidates"][c][k][f]
        except KeyError:
            return None
    print(f"\nQ2: gate verdicts, reference ONNX Runtime {ref} (FAIL on float32 = false alarm)")
    print(f"{'model':28} {'cand':9} {'replay conf':>11} {'replay marg':>11} {'replay mrel':>11} | {'DF conf':>8} {'DF marg':>8} {'DF mrel':>8} | maxdm")
    for n, e in rep["models"].items():
        for c in ("float32", "float64", "framework"):
            if cell(e, "test", c, "conf", "gate_fails") is None:
                continue
            fmt = lambda v: f"{v:11.4f}" if v is not None else f"{'-':>11}"
            df = lambda k: ("FAIL" if cell(e, "crossing", c, k, "gate_fails") else "pass").rjust(8)
            print(f"{n:28} {c:9} {fmt(cell(e,'test',c,'conf','uniform_pass'))} {fmt(cell(e,'test',c,'margin','uniform_pass'))} "
                  f"{fmt(cell(e,'test',c,'margin_rel','uniform_pass'))} | {df('conf')} {df('margin')} {df('margin_rel')} | "
                  f"{e['reference'][ref]['crossing']['candidates'][c]['max_abs_margin_diff']:.1e}")
    print("\nQ3: replay pass probability, uniform (1-q)^2000 vs contiguous 2,000-row windows (test split, file order)")
    print(f"{'model':28} {'cand':9} {'check':6} {'q':>9} {'uniform':>8} {'contig':>8}")
    for n, e in rep["models"].items():
        for c in ("float64", "framework"):
            for k in ("label", "conf"):
                u, cg = cell(e, "test", c, k, "uniform_pass"), cell(e, "test", c, k, "contiguous_pass")
                if u is None:
                    continue
                q = cell(e, "test", c, k, "rows_tripped") / e["reference"][ref]["test"]["rows"]
                print(f"{n:28} {c:9} {k:6} {q:9.2e} {u:8.4f} {cg:8.4f}")
    print("\nQ5: share of inputs where ONNX Runtime's probability is within 1e-5 of 0 or 1")
    print(f"{'model':28} {'crossing':>9} {'three':>9} {'test':>9}")
    for n, e in rep["models"].items():
        r = e["reference"][ref]
        print(f"{n:28} {r['crossing']['saturated_share']:9.3f} {r['three']['saturated_share']:9.3f} {r['test']['saturated_share']:9.3f}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

"""Compare every runtime's logits with the float64 reference and with each other."""
import json
import sys
from pathlib import Path

import numpy as np


def f1(pred, y):
    tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    return float(2 * tp / (2 * tp + fp + fn))


def main():
    d = Path(sys.argv[1])
    ref = np.load(d / "ref_logit_f64.npy")
    y = np.load(d / "y_test.npy")
    ref_pred = (ref > 0).astype(int)
    absm = np.abs(ref)
    rows = []
    for p in sorted(q for q in d.glob("logit_*.npy") if not q.name.startswith("logit_probe_")):
        name = p.stem[len("logit_"):]
        z = np.load(p).astype(np.float64)
        finite = np.isfinite(z)
        pred = (z > 0).astype(int)
        flips = pred != ref_pred
        delta = np.abs(z - ref)[finite]
        flip_margin = absm[flips]
        rows.append({
            "runtime": name,
            "nonfinite": int((~finite).sum()),
            "verdict_flips": int(flips.sum()),
            "flip_rate": float(flips.mean()),
            "benign_to_attack": int((flips & (ref_pred == 0)).sum()),
            "attack_to_benign": int((flips & (ref_pred == 1)).sum()),
            "max_abs_delta": float(delta.max()) if len(delta) else None,
            "p99_abs_delta": float(np.quantile(delta, 0.99)) if len(delta) else None,
            "max_ref_margin_of_flip": float(flip_margin.max()) if len(flip_margin) else None,
            "f1": f1(pred, y),
        })
    out = {"rows": int(len(ref)), "f1_ref": f1(ref_pred, y), "runtimes": rows}
    (d / "compare.json").write_text(json.dumps(out, indent=2))
    hdr = f"{'runtime':22} {'nonfin':>6} {'flips':>7} {'b->a':>6} {'a->b':>6} {'max|d|':>10} {'p99|d|':>10} {'flipmargin':>10} {'F1':>7}"
    print(f"rows={len(ref)}  F1(ref)={out['f1_ref']:.4f}\n{hdr}")
    for r in rows:
        fm = r["max_ref_margin_of_flip"]
        print(f"{r['runtime']:22} {r['nonfinite']:6} {r['verdict_flips']:7} {r['benign_to_attack']:6} "
              f"{r['attack_to_benign']:6} {r['max_abs_delta']:10.3g} {r['p99_abs_delta']:10.3g} "
              f"{(fm if fm is not None else float('nan')):10.3g} {r['f1']:7.4f}")


if __name__ == "__main__":
    main()

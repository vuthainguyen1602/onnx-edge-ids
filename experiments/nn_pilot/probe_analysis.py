"""RQ2/RQ3: flips per margin level on probes, and gate detection vs input budget.

Gate at tolerance tau: a runtime fails if any input whose float64 reference margin is
>= tau gets the opposite verdict (or a non-finite logit). Compared:
  probe gate  - K random boundary pairs (12 probes each: 6 levels x 2 signs)
  replay gate - B random rows of the recorded test set
Detection probability = share of 2000 random draws in which the gate fails the runtime.
"""
import json
import sys
from pathlib import Path

import numpy as np

TAUS = [1e-5, 1e-4]
PAIR_BUDGETS = [1, 5, 10, 50, 100]
ROW_BUDGETS = [1_000, 5_000, 50_000]
DRAWS = 2000


def bad(z, ref, tau):
    """Per-input failure: non-finite, or verdict flip at reference margin >= tau."""
    flip = (z > 0) != (ref > 0)
    return ~np.isfinite(z) | (flip & (np.abs(ref) >= tau))


def main():
    d = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    pref = np.load(d / "ref_logit_f64_probe.npy")
    meta = np.load(d / "probe_meta.npz")
    target, pair = meta["target"], meta["pair"]
    levels = sorted(set(np.abs(target)))
    n_pairs = pair.max() + 1
    tref = np.load(d / "ref_logit_f64.npy")

    names = sorted(p.stem[len("logit_probe_"):] for p in d.glob("logit_probe_*.npy"))
    out = {"levels": levels, "taus": TAUS, "runtimes": {}}
    print("Flip rate on probes by |target margin| (nonfinite counted as flip)")
    print(f"{'runtime':22}" + "".join(f"{m:>9.0e}" for m in levels))
    for n in names:
        z = np.load(d / f"logit_probe_{n}.npy").astype(np.float64)
        flip = ~np.isfinite(z) | ((z > 0) != (pref > 0))
        rates = [float(flip[np.abs(target) == m].mean()) for m in levels]
        print(f"{n:22}" + "".join(f"{r:9.3f}" for r in rates))
        rec = {"flip_rate_by_level": rates, "gates": {}}

        zt = np.load(d / f"logit_{n}.npy").astype(np.float64)
        for tau in TAUS:
            pb = bad(z, pref, tau)
            pair_bad = np.zeros(n_pairs, dtype=bool)
            np.logical_or.at(pair_bad, pair, pb)
            probe_det = {k: float(np.mean([pair_bad[rng.choice(n_pairs, k, replace=False)].any()
                                           for _ in range(DRAWS)])) for k in PAIR_BUDGETS}
            tb = bad(zt, tref, tau)
            nb, nt = int(tb.sum()), len(tb)
            # exact: P(at least one bad row in B rows sampled without replacement)
            replay_det = {b: float(1 - np.exp(np.sum(np.log1p(-nb / (nt - np.arange(b)))))) if nb else 0.0
                          for b in ROW_BUDGETS}
            rec["gates"][str(tau)] = {"bad_pairs": int(pair_bad.sum()), "bad_test_rows": nb,
                                      "probe_detect": probe_det, "replay_detect": replay_det}
        out["runtimes"][n] = rec

    for tau in TAUS:
        print(f"\nGate detection probability, tau={tau:g}")
        print(f"{'runtime':22}{'badpairs':>9}{'badrows':>8} | "
              + "".join(f"{f'K={k}':>7}" for k in PAIR_BUDGETS) + " | "
              + "".join(f"{f'B={b}':>9}" for b in ROW_BUDGETS))
        for n in names:
            g = out["runtimes"][n]["gates"][str(tau)]
            print(f"{n:22}{g['bad_pairs']:9}{g['bad_test_rows']:8} | "
                  + "".join(f"{g['probe_detect'][k]:7.2f}" for k in PAIR_BUDGETS) + " | "
                  + "".join(f"{g['replay_detect'][b]:9.2f}" for b in ROW_BUDGETS))
    (d / "probe_analysis.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

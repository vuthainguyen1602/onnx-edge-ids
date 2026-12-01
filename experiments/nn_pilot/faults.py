"""RQ2: seeded deployment faults with known answers; which gate catches which fault.

Each fault is a semantic change to the deployed MLP, evaluated in float32 (as an FP32
runtime would). Faults are chosen with test-set statistics; gates never see labels.

Gates (vs the float64 reference of the correct model):
  replay-label  B recorded rows, fail on a verdict flip at |ref margin| >= TAU
  replay-logit  B recorded rows, fail on relative logit delta > REL
  probe-label   K boundary pairs (12 probes each), verdict flip at |ref margin| >= TAU
  probe-logit   K boundary pairs, relative logit delta > REL
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_probes import load_weights  # noqa: E402

TAU, REL = 1e-4, 1e-4
ROW_BUDGETS, PAIR_BUDGETS, DRAWS = [100, 1_000, 5_000], [1, 5, 10, 50], 1000
FEATURES = json.loads((Path(__file__).resolve().parents[2] / "artifacts" / "feature_columns.json").read_text())


def forward(x, mean, scale, ws, bs, in_fn=None, act_fn=None, dtype=np.float32):
    x = np.asarray(x, dtype=dtype)
    if in_fn is not None:
        x = in_fn(x)
    h = (x - mean.astype(dtype)) / scale.astype(dtype)
    for i, (w, b) in enumerate(zip(ws, bs)):
        h = h @ w.astype(dtype) + b.astype(dtype)
        if i < len(ws) - 1:
            h = np.maximum(h, 0)
            if act_fn is not None:
                h = act_fn(i, h)
    return h[:, 0].astype(np.float64)


def hidden(x, mean, scale, ws, bs):
    h, acts = (x - mean) / scale, []
    for w, b in zip(ws[:-1], bs[:-1]):
        h = np.maximum(h @ w + b, 0); acts.append(h)
    return acts


def build_faults(mean, scale, ws, bs, xte):
    acts = hidden(xte.astype(np.float64), mean, scale, ws, bs)
    rate0 = (acts[0] > 0).mean(0)
    live = np.where(rate0 > 0)[0]
    rare = int(live[np.argmin(rate0[live])])
    common = int(np.argmax(rate0))
    rate1 = (acts[1] > 0).mean(0)
    live1 = np.where(rate1 > 0)[0]
    rare1 = int(live1[np.argmin(rate1[live1])])
    clip_at = [np.quantile(a, 0.999, axis=0) for a in acts]
    fi = {f: i for i, f in enumerate(FEATURES)}
    nz = (xte != 0).mean(0)
    sparse = int(np.argmin(np.where(nz > 0, nz, 1)))
    fb = fi["flow_bytes_s"]
    cap = float(np.quantile(xte[:, fb], 0.99))
    sw = (fi["fwd_packet_length_max"], fi["max_packet_length"])

    def with_w(layer, fn):
        w2 = [w.copy() for w in ws]; b2 = [b.copy() for b in bs]; fn(w2, b2); return w2, b2

    def zero_row(layer, unit):
        return with_w(layer, lambda w, b: w[layer + 1].__setitem__((unit, slice(None)), 0.0))

    def swap(x):
        x = x.copy(); x[:, [sw[0], sw[1]]] = x[:, [sw[1], sw[0]]]; return x

    def clamp_fb(x):
        x = x.copy(); x[:, fb] = np.minimum(x[:, fb], cap); return x

    def drop_sparse(x):
        x = x.copy(); x[:, sparse] = 0; return x

    def bias_flip(w, b):
        b[1][rare1] = -b[1][rare1]

    def mean_shift(x):
        x = x.copy(); x[:, fi["flow_duration"]] += scale[fi["flow_duration"]]; return x

    return {
        # localized
        f"dead_rare_unit (L1 #{rare}, active {rate0[rare]:.4%})": dict(wb=zero_row(0, rare)),
        f"bias_flip_rare_unit (L2 #{rare1}, active {rate1[rare1]:.4%})": dict(wb=with_w(1, bias_flip)),
        "act_clip_p99.9 (INT8-calibration-like saturation)": dict(
            act_fn=lambda i, h: np.minimum(h, clip_at[i].astype(h.dtype))),
        f"clamp flow_bytes_s at p99 ({cap:.3g})": dict(in_fn=clamp_fb),
        f"swap {FEATURES[sw[0]]} <-> {FEATURES[sw[1]]}": dict(in_fn=swap),
        f"drop sparse feature {FEATURES[sparse]} (nonzero {nz[sparse]:.4%})": dict(in_fn=drop_sparse),
        # global controls
        f"dead_common_unit (L1 #{common}, active {rate0[common]:.2%})": dict(wb=zero_row(0, common)),
        "scaler shift flow_duration +1 std": dict(in_fn=mean_shift),
    }


def detect(bad_mask, budget, rng, groups=None):
    """P(at least one bad unit in a random draw of `budget` units)."""
    if groups is not None:
        g = np.zeros(groups.max() + 1, dtype=bool); np.logical_or.at(g, groups, bad_mask); bad_mask = g
    n, nb = len(bad_mask), int(bad_mask.sum())
    if nb == 0:
        return 0.0, nb
    if nb > n - min(budget, n):
        return 1.0, nb
    return float(1 - np.exp(np.sum(np.log1p(-nb / (n - np.arange(min(budget, n))))))), nb


def main():
    d = Path(sys.argv[1])
    mean, scale, ws, bs = load_weights(d / "mlp_ids.onnx")
    xte = np.load(d / "x_test.npy").astype(np.float64)
    yte = np.load(d / "y_test.npy")
    tref = np.load(d / "ref_logit_f64.npy")
    xp = np.load(d / "x_probe.npy")
    pref = np.load(d / "ref_logit_f64_probe.npy")
    pair = np.load(d / "probe_meta.npz")["pair"]
    rng = np.random.default_rng(0)

    faults = {"(clean FP32, control)": {}}
    faults.update(build_faults(mean, scale, ws, bs, xte))
    results = {}
    hdr = (f"{'fault':62} {'testflips':>9} {'dF1':>7} | replay-label {ROW_BUDGETS} | replay-logit | "
           f"probe-label {PAIR_BUDGETS} | probe-logit")
    print(hdr)
    for name, f in faults.items():
        w, b = f.get("wb", (ws, bs))
        kw = dict(in_fn=f.get("in_fn"), act_fn=f.get("act_fn"))
        zt = forward(xte, mean, scale, w, b, **kw)
        zp = forward(xp, mean, scale, w, b, **kw)
        flip_t = (zt > 0) != (tref > 0)
        lab_t = ~np.isfinite(zt) | (flip_t & (np.abs(tref) >= TAU))
        log_t = ~np.isfinite(zt) | (np.abs(zt - tref) / np.maximum(np.abs(tref), 1) > REL)
        lab_p = ~np.isfinite(zp) | (((zp > 0) != (pref > 0)) & (np.abs(pref) >= TAU))
        log_p = ~np.isfinite(zp) | (np.abs(zp - pref) / np.maximum(np.abs(pref), 1) > REL)
        pred = zt > 0
        tp = (pred & (yte == 1)).sum(); fp = (pred & (yte == 0)).sum(); fn = (~pred & (yte == 1)).sum()
        f1 = 2 * tp / (2 * tp + fp + fn)
        refp = tref > 0
        tp0 = (refp & (yte == 1)).sum(); fp0 = (refp & (yte == 0)).sum(); fn0 = (~refp & (yte == 1)).sum()
        df1 = f1 - 2 * tp0 / (2 * tp0 + fp0 + fn0)
        r = {"test_flips": int(flip_t.sum()), "dF1": float(df1)}
        for gname, mask, budgets, groups in [("replay_label", lab_t, ROW_BUDGETS, None),
                                             ("replay_logit", log_t, ROW_BUDGETS, None),
                                             ("probe_label", lab_p, PAIR_BUDGETS, pair),
                                             ("probe_logit", log_p, PAIR_BUDGETS, pair)]:
            r[gname] = {str(k): detect(mask, k, rng, groups)[0] for k in budgets}
        results[name] = r
        fmt = lambda g: " ".join(f"{v:.2f}" for v in r[g].values())  # noqa: E731
        print(f"{name[:62]:62} {r['test_flips']:9} {df1:+7.4f} | {fmt('replay_label'):>16} | "
              f"{fmt('replay_logit'):>14} | {fmt('probe_label'):>19} | {fmt('probe_logit')}")
    (d / "faults.json").write_text(json.dumps({"tau": TAU, "rel": REL, "faults": results}, indent=2))


if __name__ == "__main__":
    main()

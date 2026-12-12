"""NN release-gate study (experiments/nn): the analysis arithmetic behind its tables.

Needs no dataset and no board. The torch tests (probes, float64 reference, export) are
skipped where torch is not installed, as in CI.
"""

import importlib.util
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NN = ROOT / "experiments" / "nn"
sys.path.insert(0, str(NN))

import analyze  # noqa: E402
import calibrate_tolerance  # noqa: E402
import seed_spread  # noqa: E402
import sensitivity  # noqa: E402


# --- exact detection probability -------------------------------------------------------------

@pytest.mark.parametrize("n,nb,b", [(50, 1, 10), (50, 7, 10), (200, 3, 100), (30, 5, 1), (12, 4, 8)])
def test_p_detect_is_hypergeometric(n, nb, b):
    bad = np.zeros(n, bool)
    bad[:nb] = True
    exact = 1 - comb(n - nb, b) / comb(n, b)
    assert analyze.p_detect(bad, b) == pytest.approx(exact, rel=1e-12, abs=1e-12)


def test_p_detect_edges():
    assert analyze.p_detect(np.zeros(100, bool), 50) == 0.0
    bad = np.zeros(10, bool)
    bad[:3] = True
    assert analyze.p_detect(bad, 8) == 1.0      # 3 bad, only 2 good rows left out
    assert analyze.p_detect(bad, 1000) == 1.0   # budget larger than the population


# --- gate masks -------------------------------------------------------------------------------

def test_label_mask_ignores_flips_inside_tau():
    tau = analyze.TAU
    ref = np.array([tau / 2, -tau / 2, 2 * tau, -2 * tau, 1.0])
    z = np.array([-tau, tau, -tau, tau, 1.0])
    lab, _ = analyze.masks(z, ref)
    assert lab.tolist() == [False, False, True, True, False]


def test_logit_mask_relative_with_floor_of_one():
    rel = analyze.REL
    ref = np.array([0.5, 0.5, 100.0, 100.0])
    z = ref + np.array([0.5 * rel, 2 * rel, 50 * rel, 200 * rel])   # |ref| < 1 uses absolute delta
    _, log = analyze.masks(z, ref)
    assert log.tolist() == [False, True, False, True]


def test_nonfinite_fails_both_gates():
    ref = np.array([1.0, -1.0, 3.0])
    z = np.array([np.nan, np.inf, 3.0])
    lab, log = analyze.masks(z, ref)
    assert lab.tolist() == [True, True, False]
    assert log.tolist() == [True, True, False]


def test_sensitivity_masks_match_analyze_at_default_thresholds():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1e-3, 5000)
    z = ref + rng.normal(0, 1e-4, 5000)
    z[::97] = np.nan
    a = analyze.masks(z, ref)
    s = sensitivity.masks(z, ref, analyze.TAU, analyze.REL)
    assert all(np.array_equal(x, y) for x, y in zip(a, s))


def test_pair_reduction_is_any():
    pair = np.array([0, 0, 1, 1, 2, 2])
    mask = np.array([False, True, False, False, True, True])
    assert sensitivity.per_pair(mask, pair, 4).tolist() == [True, False, True, False]
    ref = np.ones(6)
    z = np.where(mask, 2.0, 1.0)
    assert calibrate_tolerance.bad_pairs(z, ref, 1e-4, pair, 4).tolist() == [True, False, True, False]


def test_f1():
    y = np.array([1, 1, 0, 0, 1])
    z = np.array([1.0, -1.0, 1.0, -1.0, 1.0])   # tp 2, fp 1, fn 1
    assert analyze.f1(z, y) == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))


# --- subjects() on a synthetic model dir ------------------------------------------------------

def _model_dir(tmp_path):
    d = tmp_path / "toy_mlp_s0"
    (d / "faults").mkdir(parents=True)
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 400)
    pref = rng.normal(0, 1e-2, 48)
    np.save(d / "ref_test.npy", ref)
    np.save(d / "ref_probe.npy", pref)
    np.save(d / "y_test.npy", (ref > 0).astype(np.int64))
    np.savez(d / "probe_meta.npz", target=np.tile([-1e-2, 1e-2], 24), pair=np.repeat(np.arange(4), 12))
    for name in ["mac_ort_cpu", "jetson_trt_fp32_r0", "jetson_trt_fp32_r1",
                 "jetson_ort_cuda", "jetson_ort_cuda_r1"]:
        np.save(d / f"logit_test_{name}.npy", ref.astype(np.float32))
        np.save(d / f"logit_probe_{name}.npy", pref.astype(np.float32))
    zt = ref.copy()
    zt[:5] = -zt[:5]                       # five flipped rows
    zp = pref.copy()
    zp[:12] = -zp[:12]                     # every probe of pair 0 flipped
    np.save(d / "faults" / "logit_test_dead_unit.npy", zt)
    np.save(d / "faults" / "logit_probe_dead_unit.npy", zp)
    meta = {"dataset": "toy", "arch": "mlp", "seed": 0,
            "faults": {"dead_unit": {"desc": "toy", "kind": "localized"}}}
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def test_subjects_skip_ort_cuda_repeats_and_strip_trt_build_index(tmp_path):
    d = _model_dir(tmp_path)
    got = {(name, base, kind) for name, base, kind, _, _ in analyze.subjects(d)}
    assert got == {
        ("jetson_ort_cuda", "jetson_ort_cuda", "runtime"),
        ("jetson_trt_fp32_r0", "jetson_trt_fp32", "runtime"),
        ("jetson_trt_fp32_r1", "jetson_trt_fp32", "runtime"),
        ("mac_ort_cpu", "mac_ort_cpu", "runtime"),
        ("dead_unit", "dead_unit", "fault_localized"),
    }


def test_analyze_main_on_synthetic_dir(tmp_path, monkeypatch):
    _model_dir(tmp_path)
    monkeypatch.setattr(analyze, "ROOT", tmp_path)
    analyze.main()
    rows = {r["instance"]: r for r in json.loads((tmp_path / "analysis_rows.json").read_text())}
    assert (tmp_path / "summary.md").exists()
    clean = rows["mac_ort_cpu"]
    assert clean["test_flips"] == 0 and clean["nonfinite"] == 0
    assert clean["replay_label"]["1000"] == 0.0 and clean["probe_logit"]["50"] == 0.0
    fault = rows["dead_unit"]
    assert fault["test_flips"] == 5
    assert fault["replay_label"]["100"] == pytest.approx(1 - comb(395, 100) / comb(400, 100))
    assert fault["probe_label"]["1"] == pytest.approx(0.25)    # one of four pairs fails
    assert fault["probe_label"]["5"] == 1.0                     # budget covers all pairs


# --- tolerance calibration helpers ------------------------------------------------------------

def test_clean_names():
    assert calibrate_tolerance.clean_names("jetson_trt_fp16_r") == [
        "jetson_trt_fp16_r0", "jetson_trt_fp16_r1", "jetson_trt_fp16_r2"]
    assert calibrate_tolerance.clean_names("jetson_ort_cuda") == [
        "jetson_ort_cuda", "jetson_ort_cuda_r1", "jetson_ort_cuda_r2"]


def test_finite_max_and_bad_rows():
    assert calibrate_tolerance.finite_max(np.array([np.nan, 2.0, np.inf, 1.0])) == 2.0
    assert calibrate_tolerance.finite_max(np.array([np.nan])) == 0.0
    ref = np.array([1.0, 1.0, 1.0])
    z = np.array([1.0, 1.0 + 1e-3, np.nan])
    assert calibrate_tolerance.bad_rows(z, ref, 1e-4).tolist() == [False, True, True]


# --- seed spread statistics -------------------------------------------------------------------

def test_wilson_known_values():
    lo, hi = seed_spread.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = seed_spread.wilson(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert all(np.isnan(seed_spread.wilson(0, 0)))


def test_spread():
    s = seed_spread.spread([1.0, 2.0, 3.0])
    assert s == {"mean": 2.0, "sd": 1.0, "min": 1.0, "max": 3.0}
    assert seed_spread.spread([4.0])["sd"] == 0.0


def test_cluster_boot_degenerate_and_bounds():
    subs = [{"model": f"m{i}", "x": True} for i in range(6)]
    assert seed_spread.cluster_boot(subs, lambda s: s["x"]) == (1.0, 1.0, 1.0)
    subs = [{"model": f"m{i % 6}", "x": i % 3 == 0} for i in range(60)]
    point, lo, hi = seed_spread.cluster_boot(subs, lambda s: s["x"])
    assert point == pytest.approx(20 / 60)
    assert 0.0 <= lo <= point <= hi <= 1.0


# --- typed FP16 graph -------------------------------------------------------------------------

def test_typed_fp16_keeps_scaler_float32_and_stays_close(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper
    import typed_fp16

    rng = np.random.default_rng(2)
    n = 6
    mean, scale = rng.uniform(0, 5, n), rng.uniform(0.5, 3, n)
    w, b = rng.normal(0, 0.5, (n, 1)), rng.normal(0, 0.1, 1)
    inits = [numpy_helper.from_array(a.astype(np.float32), k)
             for k, a in [("mean", mean), ("scale", scale), ("w", w), ("b", b)]]
    nodes = [helper.make_node("Sub", ["x", "mean"], ["c"]),
             helper.make_node("Div", ["c", "scale"], ["h"]),
             helper.make_node("Gemm", ["h", "w", "b"], ["logit"])]
    g = helper.make_graph(nodes, "toy", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", n])],
                          [helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["N", 1])], inits)
    src = tmp_path
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), src / "model.onnx")
    typed_fp16.convert(str(src / "model.onnx"), str(src / "typed.onnx"))

    m = onnx.load(src / "typed.onnx")
    types = {i.name: i.data_type for i in m.graph.initializer}
    assert types == {"mean": TensorProto.FLOAT, "scale": TensorProto.FLOAT,
                     "w": TensorProto.FLOAT16, "b": TensorProto.FLOAT16}
    x = rng.uniform(0, 10, (256, n)).astype(np.float32)
    run = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]  # noqa: E731
    z32, z16 = run(src / "model.onnx"), run(src / "typed.onnx")
    assert z16.dtype == np.float32
    np.testing.assert_allclose(z16, z32, atol=5e-2)


# --- torch side: reference, probes, export ----------------------------------------------------

def _common():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("nn_common", NN / "common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _toy_net(c, arch="mlp", n=8):
    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(3)
    net = c.Net(arch, n, rng.uniform(1, 5, n), rng.uniform(0.5, 2, n)).eval()
    last = net.head if arch == "mlp" else net.head[-1]
    with torch.no_grad():   # untrained logits sit within +-0.1; spread them so both verdicts occur
        last.weight.mul_(100.0)
        last.bias.zero_()
    return net, n


def test_ref64_matches_float32_forward():
    torch = pytest.importorskip("torch")
    c = _common()
    net, n = _toy_net(c)
    x = np.random.default_rng(4).uniform(0, 8, (300, n)).astype(np.float32)
    with torch.no_grad():
        z32 = net(torch.from_numpy(x))[:, 0].numpy()
    ref = c.ref64(net, x, batch=128)
    assert ref.dtype == np.float64
    np.testing.assert_allclose(ref, z32, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch", ["mlp", "cnn"])
def test_probes_sit_on_the_margin_ladder(arch):
    c = _common()
    net, _ = _toy_net(c, arch)
    x, tgt, pair, info = c.make_probes(net, n_pairs=40, seed=1)
    k = info["pairs"]
    assert k > 0 and len(x) == len(tgt) == len(pair) == 12 * k
    assert set(np.unique(np.abs(tgt))) == set(c.LADDER)
    assert (x >= 0).all()
    ref = c.ref64(net, x.astype(np.float64))
    big = np.abs(tgt) >= 1e-3     # float32 rounding of the input moves the smallest levels
    assert (np.sign(ref[big]) == np.sign(tgt[big])).all()
    np.testing.assert_allclose(ref[big], tgt[big], rtol=0.5)


def test_export_runs_in_onnxruntime(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    c = _common()
    net, n = _toy_net(c)
    c.export(net, tmp_path / "model.onnx", n)
    x = np.random.default_rng(5).uniform(0, 8, (64, n)).astype(np.float32)
    z = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    with torch.no_grad():
        np.testing.assert_allclose(z[:, 0], net(torch.from_numpy(x))[:, 0].numpy(), rtol=1e-5, atol=1e-6)

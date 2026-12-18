"""Boundary probes are built from the shipped ONNX graph alone; no dataset needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from onnx_edge_ids.boundary_probe import VARIANTS, build_probes, probes_reaching_node  # noqa: E402
from onnx_edge_ids import create_inference_engine  # noqa: E402

NPZ = ROOT / "artifacts" / "ids_rf_numpy.npz"
ONNX = ROOT / "artifacts" / "ids_rf.onnx"


@pytest.fixture(scope="module")
def probes():
    return build_probes(ONNX)


def test_probes_from_graph_and_from_artifact_are_identical(probes):
    from_npz = build_probes(NPZ)
    assert np.array_equal(probes.rows, from_npz.rows)
    assert np.array_equal(probes.node, from_npz.node)


def test_one_probe_per_internal_node_and_variant(probes):
    assert len(probes) == probes.internal_nodes * len(VARIANTS)
    assert probes.rows.dtype == np.float32
    assert np.isfinite(probes.rows).all()
    assert probes.distinct_pairs < probes.internal_nodes


def test_probes_reach_their_node_under_float32(probes):
    # a few paths are narrower than float32 can represent after inverse scaling
    assert probes_reaching_node(ONNX, probes, np.float32) > 0.99
    assert probes_reaching_node(ONNX, probes, np.float64) == 1.0


def test_numpy_engine_agrees_with_onnx_on_every_probe(probes):
    pytest.importorskip("onnxruntime")
    onnx = create_inference_engine("onnx", str(ONNX))
    numpy_engine = create_inference_engine("numpy", str(NPZ))
    po, pn, co, cn = [], [], [], []
    for i in range(0, len(probes), 20000):
        chunk = probes.rows[i:i + 20000]
        a, b = onnx.predict_batch(chunk), numpy_engine.predict_batch(chunk)
        po.append(a.predictions); pn.append(b.predictions)
        co.append(a.confidences); cn.append(b.confidences)
    po, pn = np.concatenate(po), np.concatenate(pn)
    assert int((po != pn).sum()) == 0
    assert float(np.abs(np.concatenate(co) - np.concatenate(cn)).max()) <= 1e-5


def test_reach_report_names_unreached_nodes_and_their_pairs():
    from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, reach_report
    crossing = build_probes(ONNX, CROSSING_VARIANTS)
    rep = reach_report(ONNX, crossing)
    assert rep["nodes_targeted"] == crossing.internal_nodes
    assert rep["fraction_of_probes_reaching"] == probes_reaching_node(ONNX, crossing)
    # a few paths are narrower than float32 resolves; each such split is exercised elsewhere
    assert 0 < len(rep["unreached_nodes"]) < 100
    assert rep["unreached_pair_exercised_elsewhere"] == len(rep["unreached_nodes"])
    assert rep["unreached_pair_not_exercised"] == []
    assert len(crossing.no_crossing_nodes) == 0


def test_node_without_float32_crossing_is_reported(tmp_path):
    from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS
    data = dict(np.load(NPZ, allow_pickle=False))
    node = int(np.flatnonzero(~data["is_leaf"].astype(bool))[0])
    thr = data["threshold"].astype(np.float64).copy()
    thr[node] = 1e39            # beyond float32: every finite input takes the true branch
    data["threshold"] = thr.astype(data["threshold"].dtype)
    path = tmp_path / "no_crossing.npz"
    np.savez(path, **data)
    probes = build_probes(path, CROSSING_VARIANTS)
    assert probes.no_crossing_nodes.tolist() == [node]
    assert np.isfinite(probes.rows[probes.node == node]).all()   # the fallback stays a finite float32


def test_reroute_reaches_every_float32_reachable_node():
    from onnx_edge_ids.boundary_probe import CROSSING_VARIANTS, float32_routes, load_forest_arrays, reach_report
    plain = reach_report(ONNX, build_probes(ONNX, CROSSING_VARIANTS))
    assert plain["unreached_but_reachable"]           # the midpoint misses some reachable nodes
    rerouted = build_probes(ONNX, CROSSING_VARIANTS, reroute=True)
    rep = reach_report(ONNX, rerouted)
    assert rep["unreached_but_reachable"] == []
    assert rep["unreached_nodes"] == rep["unreachable_in_float32"] == plain["unreachable_in_float32"]
    # nodes the midpoint already reached keep their probes
    kept = ~np.isin(rerouted.node, plain["unreached_nodes"])
    assert np.array_equal(rerouted.rows[kept], build_probes(ONNX, CROSSING_VARIANTS).rows[kept])
    # an unreachable node really has an empty float32 interval on its path
    ok, _ = float32_routes(load_forest_arrays(ONNX, np.float64), np.asarray(rep["unreachable_in_float32"]))
    assert not ok.any()

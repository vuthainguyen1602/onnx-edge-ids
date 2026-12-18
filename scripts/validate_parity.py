#!/usr/bin/env python
"""
Validate that the NumPy serving artifact reproduces the ONNX artifact.

Three checks, each failing the release (non-zero exit) on any difference:

0. Structure: the NumPy artifact must hold the ONNX graph's tree layout,
   split features, thresholds, split modes, leaf weights, scaler and base
   values, compared at float32. This catches an exporter that mis-reads the
   graph before any arithmetic is compared.
1. Replay: both backends run over the same flow records (a CSV, or synthetic
   rows); labels must agree and confidences must stay within a tolerance.
2. Boundary probes (default on): rows routed to every internal node of the
   forest, built from the ONNX graph itself (the reference runtime's own
   thresholds, so an exporter bug cannot move the probes with it). By default
   two per node, on the exact float32 crossing of the split: the last raw value
   ONNX Runtime's float32 scaler sends to the true branch and its successor.
   That pair catches, at every node it reaches, any fault whose decision at the
   node is a monotone threshold on the node's own feature (float64 arithmetic,
   a reordered scaler, rounded thresholds, an exchanged < and <=), which the
   three-probe placement (on the threshold and one float32 step either side,
   --probe-set three) does not guarantee where the scale is below one.
   Replayed traffic almost never sits on a threshold, which is the only place
   two tree runtimes can route a row differently, so a replay check catches
   such a fault only by luck.

Usage:
    python scripts/validate_parity.py \
        --onnx  artifacts/ids_rf.onnx \
        --numpy artifacts/ids_rf_numpy.npz \
        --features artifacts/feature_columns.json \
        --csv data/replay_cicids2017.csv --rows 2000

    python scripts/validate_parity.py --no-boundary-probes   # replay check only
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from onnx_edge_ids import FeatureMatrixBuilder, create_inference_engine, load_feature_columns
from onnx_edge_ids.boundary_probe import ALL_VARIANTS, CROSSING_VARIANTS, VARIANTS, build_probes, reach_report
from onnx_edge_ids.localize import first_divergences, summarize_failures
from onnx_edge_ids.onnx_artifact import check_npz_matches_onnx
from onnx_edge_ids.parity import split_label_disagreements

PROBE_SETS = {"crossing": CROSSING_VARIANTS, "three": VARIANTS, "both": VARIANTS + CROSSING_VARIANTS}


def parse_args():
    ap = argparse.ArgumentParser(description="ONNX vs NumPy serving parity check")
    ap.add_argument("--onnx", default=str(ROOT / "artifacts" / "ids_rf.onnx"))
    ap.add_argument("--numpy", default=str(ROOT / "artifacts" / "ids_rf_numpy.npz"))
    ap.add_argument("--features", default=str(ROOT / "artifacts" / "feature_columns.json"))
    ap.add_argument("--csv", default=None, help="Replay CSV; omit to probe with random flows")
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-confidence-delta", type=float, default=1e-5,
                    help="Fail if any confidence differs by more than this.")
    ap.add_argument("--min-agreement", type=float, default=1.0,
                    help="Fail below this label-agreement fraction (1.0 = exact).")
    ap.add_argument("--report-json", default="", help="Optional path for a machine-readable report")
    ap.add_argument("--boundary-probes", dest="boundary", action="store_true", default=True,
                    help="Also probe every split threshold of the forest (default).")
    ap.add_argument("--no-boundary-probes", dest="boundary", action="store_false",
                    help="Skip the boundary probes and run the replay check only.")
    ap.add_argument("--probe-set", choices=tuple(PROBE_SETS), default="crossing",
                    help="crossing (default): two probes per node on the exact float32 crossing, complete for "
                         "faults that keep each node's decision a monotone threshold on its feature; three: on the "
                         "threshold and one float32 step either side; both: all five.")
    ap.add_argument("--require-reach", dest="require_reach", action="store_true", default=True,
                    help="Fail if any node that some float32 row reaches is unreached by its probes, or a node "
                         "has no float32 crossing (the completeness guarantee does not cover such nodes). Nodes "
                         "that no finite float32 row reaches are reported but do not fail. On by default.")
    ap.add_argument("--allow-unreached", dest="require_reach", action="store_false",
                    help="Report such nodes without failing the release.")
    ap.add_argument("--tie-band", type=float, default=0.0,
                    help="Report a label difference as indeterminate, not as a failure, when both runtimes put "
                         "P(class 1) within this distance of 0.5 (an exact score tie; e.g. 1e-6). Default 0: off.")
    ap.add_argument("--probe-batch", type=int, default=2000,
                    help="Batch size used for the boundary probes.")
    return ap.parse_args()


def load_rows(csv_path, columns, rows, seed):
    """Replayed flow records when a CSV is given, otherwise random rows."""
    if csv_path:
        out = []
        with open(csv_path, encoding="utf-8") as f:
            for i, record in enumerate(csv.DictReader(f)):
                if i >= rows:
                    break
                out.append(record)
        if not out:
            raise SystemExit(f"[ERR] No rows read from {csv_path}")
        return out, f"{len(out)} rows from {csv_path}"

    rng = np.random.default_rng(seed)
    out = [
        {c: float(v) for c, v in zip(columns, rng.lognormal(3.0, 3.0, len(columns)))}
        for _ in range(rows)
    ]
    return out, f"{rows} synthetic rows (lognormal, seed={seed})"


def percentile(values, p):
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def run_engine(name, model, matrix, batch):
    """Labels, confidences and per-row milliseconds of one backend over `matrix`."""
    engine = create_inference_engine(name, str(model))
    preds, confs, per_row_ms = [], [], []
    for i in range(0, len(matrix), batch):
        chunk = matrix[i:i + batch]
        result = engine.predict_batch(chunk)
        preds.append(result.predictions)
        confs.append(result.confidences)
        per_row_ms.append(result.stats["inference_time_ms"] / len(chunk))
    return np.concatenate(preds), np.concatenate(confs), per_row_ms


def replay_check(args, matrix):
    """Run both backends on the replayed rows and print throughput and agreement."""
    onnx_pred, onnx_conf, onnx_ms = run_engine("onnx", args.onnx, matrix, args.batch)
    numpy_pred, numpy_conf, numpy_ms = run_engine("numpy", args.numpy, matrix, args.batch)

    total = int(onnx_pred.shape[0])
    agree = int(np.count_nonzero(onnx_pred == numpy_pred))
    fail_rows, tie_rows = split_label_disagreements(onnx_pred, onnx_conf, numpy_pred, numpy_conf, args.tie_band)
    ties = int(tie_rows.sum())
    max_delta = float(np.abs(onnx_conf - numpy_conf).max())

    for label, preds, per_row in (("onnx", onnx_pred, onnx_ms), ("numpy", numpy_pred, numpy_ms)):
        print(f"\n[{label}] attacks={int(np.count_nonzero(preds == 1))}/{total}")
        print(f"  per-row ms: mean={np.mean(per_row):.4f} "
              f"p50={percentile(per_row, 50):.4f} p95={percentile(per_row, 95):.4f}")
        print(f"  capacity  : {1000.0 / np.mean(per_row):,.0f} rows/s")

    print(f"\n[PARITY] label agreement    : {agree}/{total} ({100.0 * agree / total:.4f}%)"
          + (f", {ties} differing at a tie (indeterminate)" if ties else ""))
    print(f"[PARITY] max confidence delta: {max_delta:.3e}")
    return {
        "total": total, "agree": agree, "ties": ties, "agreement": (agree + ties) / total,
        "max_delta": max_delta, "fail_rows": fail_rows,
        "onnx": (onnx_pred, onnx_conf, onnx_ms), "numpy": (numpy_pred, numpy_conf, numpy_ms),
    }


def replay_failures(args, replay):
    failures = []
    if replay["agreement"] < args.min_agreement:
        failures.append(f"label agreement {replay['agreement']:.6f} < {args.min_agreement}")
        onnx_pred, onnx_conf, _ = replay["onnx"]
        numpy_pred, numpy_conf, _ = replay["numpy"]
        for row in np.flatnonzero(replay["fail_rows"])[:10]:
            print(f"  row {row}: onnx={onnx_pred[row]} ({onnx_conf[row]:.6f}) "
                  f"numpy={numpy_pred[row]} ({numpy_conf[row]:.6f})")
    if replay["max_delta"] > args.max_confidence_delta:
        failures.append(f"confidence delta {replay['max_delta']:.3e} > {args.max_confidence_delta:.3e}")
    return failures


def localize(args, probes, tripped):
    """Point failing probes to the nodes, features or trees behind them, and to the exported arrays."""
    from_targets = summarize_failures(args.onnx, probes, tripped)
    sample = np.flatnonzero(tripped)[:5000]
    vs_graph = first_divergences(args.onnx, args.numpy, probes.rows[sample])
    print(f"\n[LOCALIZE] {from_targets['failing_probes']:,} failing probes point to scope '{from_targets['scope']}'"
          + (f": {from_targets['suspects']}" if from_targets["suspects"] else
             f" ({from_targets['features_implicated']} of {from_targets['features_probed']} features, "
             f"{from_targets['trees_implicated']} trees)"))
    if vs_graph.get("comparable"):
        print(f"[LOCALIZE] artifact vs graph, first divergences on {vs_graph['rows']:,} failing probes: "
              f"{vs_graph['by_kind'] or 'none'}" + ("; base value differs" if vs_graph["base_value_differs"] else ""))
        for d in vs_graph["top_nodes"][:5]:
            print(f"  {d['kind']:13s} tree {d['tree']} node {d['node']} feature {d['feature']}: {d['rows']} probes")
        if not vs_graph["by_kind"] and not vs_graph["base_value_differs"]:
            print("  none: the artifact matches the graph on these probes, so the difference is in the "
                  "engine's arithmetic, not in the exported arrays")
    else:
        print(f"[LOCALIZE] {vs_graph.get('reason')}")
    return {"from_probe_targets": from_targets, "artifact_vs_graph_on_failing_probes": vs_graph}


def boundary_check(args):
    """Build the probes from the graph, run them through both backends; return (report, failures)."""
    t0 = time.perf_counter()
    chosen = PROBE_SETS[args.probe_set]
    probes = build_probes(args.onnx, chosen, reroute=True)
    reach_info = reach_report(args.onnx, probes)
    reach = reach_info["fraction_of_probes_reaching"]
    unreached = reach_info["unreached_nodes"]
    dead = reach_info["unreachable_in_float32"]
    missed = reach_info["unreached_but_reachable"]
    no_crossing = probes.no_crossing_nodes.tolist() if any(v in chosen for v in CROSSING_VARIANTS) else []

    onnx_pred, onnx_conf, _ = run_engine("onnx", args.onnx, probes.rows, max(args.probe_batch, 20000))
    numpy_pred, numpy_conf, _ = run_engine("numpy", args.numpy, probes.rows, args.probe_batch)
    fail, tie = split_label_disagreements(onnx_pred, onnx_conf, numpy_pred, numpy_conf, args.tie_band)
    disagree = int(fail.sum())
    ties = int(tie.sum())
    delta = float(np.abs(onnx_conf - numpy_conf).max())
    per_variant = {name: int(np.count_nonzero(fail & (probes.variant == k)))
                   for k, name in enumerate(ALL_VARIANTS) if name in chosen}

    print(f"\n[BOUNDARY] probes             : {len(probes):,} "
          f"({probes.internal_nodes:,} internal nodes x {len(chosen)} values, "
          f"{probes.distinct_pairs:,} distinct feature/threshold pairs)")
    print(f"[BOUNDARY] reach their node    : {100.0 * reach:.2f}% of probes under float32; "
          f"{len(unreached)} of {reach_info['nodes_targeted']:,} nodes unreached"
          + (f" ({reach_info['unreached_pair_exercised_elsewhere']} with their feature/threshold pair "
             f"exercised at a reached node)" if unreached else ""))
    if unreached:
        print(f"[BOUNDARY] of those unreached  : {len(dead)} unreachable by any finite float32 row "
              f"(no output depends on them), {len(missed)} reachable but missed")
    if no_crossing:
        print(f"[BOUNDARY] no float32 crossing : {len(no_crossing)} nodes (non-positive scale or a decision "
              f"constant over finite inputs); their crossing probes fall back to float32(x*)")

    failures = []
    if args.require_reach and (missed or no_crossing):
        failures.append(f"boundary probes: {len(missed)} reachable nodes unreached, {len(no_crossing)} without "
                        f"a float32 crossing (pass --allow-unreached to report only)")
    print(f"[BOUNDARY] label disagreements : {disagree} {per_variant}"
          + (f", {ties} more at a tie (indeterminate)" if ties else ""))
    print(f"[BOUNDARY] max confidence delta: {delta:.3e}  ({time.perf_counter() - t0:.1f} s)")
    if disagree:
        failures.append(f"boundary probes: {disagree} label disagreements")
        for row in np.flatnonzero(fail)[:10]:
            print(f"  probe {row} (node {probes.node[row]}, {ALL_VARIANTS[probes.variant[row]]}): "
                  f"onnx={onnx_pred[row]} numpy={numpy_pred[row]}")
    if delta > args.max_confidence_delta:
        failures.append(f"boundary probes: confidence delta {delta:.3e} > {args.max_confidence_delta:.3e}")

    tripped = fail | (np.abs(onnx_conf - numpy_conf) > args.max_confidence_delta)
    report = {
        "probe_set": args.probe_set,
        "probes": int(len(probes)),
        "internal_nodes": probes.internal_nodes,
        "distinct_feature_threshold_pairs": probes.distinct_pairs,
        "fraction_reaching_node_float32": reach,
        "unreached_nodes": unreached,
        "unreached_pair_exercised_elsewhere": reach_info["unreached_pair_exercised_elsewhere"],
        "unreached_pair_not_exercised": reach_info["unreached_pair_not_exercised"],
        "unreachable_in_float32": dead,
        "unreached_but_reachable": missed,
        "no_crossing_nodes": no_crossing,
        "label_disagreements": disagree,
        "label_disagreements_by_variant": per_variant,
        "label_differences_at_a_tie": ties,
        "localization": localize(args, probes, tripped) if tripped.any() else None,
        "max_confidence_delta": delta,
    }
    return report, failures


def write_report(path, args, source, replay, structure, boundary, failures):
    _, _, onnx_ms = replay["onnx"]
    _, _, numpy_ms = replay["numpy"]
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": source,
        "rows": replay["total"],
        "batch_size": args.batch,
        "label_agreement": replay["agree"] / replay["total"],
        "tie_band": args.tie_band,
        "label_differences_at_a_tie": replay["ties"],
        "max_confidence_delta": replay["max_delta"],
        "onnx_per_row_ms_mean": float(np.mean(onnx_ms)),
        "onnx_per_row_ms_p95": percentile(onnx_ms, 95),
        "numpy_per_row_ms_mean": float(np.mean(numpy_ms)),
        "numpy_per_row_ms_p95": percentile(numpy_ms, 95),
        "structure_mismatches": structure,
        "boundary_probes": boundary,
        "passed": not failures,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Wrote {path}")


def main():
    args = parse_args()
    columns = load_feature_columns(args.features)
    rows, source = load_rows(args.csv, columns, args.rows, args.seed)
    matrix = FeatureMatrixBuilder(args.features).build(rows)
    print(f"[INFO] input     : {source}")
    print(f"[INFO] matrix    : {matrix.shape} dtype={matrix.dtype}")
    print(f"[INFO] batch size: {args.batch}")

    replay = replay_check(args, matrix)

    structure = check_npz_matches_onnx(args.numpy, args.onnx)
    print(f"[STRUCTURE] NumPy artifact vs ONNX graph: {'; '.join(structure) if structure else 'identical'}")
    failures = ["structure: " + "; ".join(structure)] if structure else []
    failures += replay_failures(args, replay)

    boundary = None
    if args.boundary:
        boundary, boundary_failures = boundary_check(args)
        failures += boundary_failures

    if args.report_json:
        write_report(args.report_json, args, source, replay, structure, boundary, failures)

    if failures:
        print("\n[FAIL] " + "; ".join(failures))
        return 1
    what = "on replay and on every split boundary" if args.boundary else "on replay"
    print(f"\n[OK] NumPy artifact reproduces the ONNX artifact {what}")
    return 0


if __name__ == "__main__":
    code = main()
    # Exit without interpreter teardown: on macOS, ONNX Runtime's thread pool can abort
    # (libc++abi recursive_mutex) while Python finalizes, turning a verdict into exit code 134.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

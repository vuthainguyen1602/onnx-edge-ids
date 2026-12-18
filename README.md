# ONNX-EdgeIDS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22731927.svg)](https://doi.org/10.5281/zenodo.22731927)

Serve one exported tree-ensemble IDS model on Jetson-class boards with either
ONNX Runtime or a dependency-light NumPy engine, and gate each release on the
two returning the same verdict.

## Layout

| Path | What it is |
|---|---|
| `src/onnx_edge_ids/` | Inference package: ONNX and NumPy engines, boundary probes, parity checks |
| `scripts/` | Exporter (`export_numpy.py`), release gate (`validate_parity.py`), pipeline nodes |
| `artifacts/` | The served forest (`ids_rf.onnx`, `ids_rf_numpy.npz`) and its feature order |
| `research/` | Experiment code and result files of the paper; see [`research/README.md`](research/README.md) |
| `experiments/nn/` | Neural-network release-gate study; see its README |
| `docs/` | Dataset note and the two-Jetson deployment guide |

## Quick start

```bash
pip install -e ".[onnx]" pytest
pytest tests/
python scripts/validate_parity.py --rows 2000          # synthetic rows, no dataset needed
```

## The release gate

`scripts/validate_parity.py` exits non-zero if any of three checks fails:

1. **Structure**: the NumPy artifact must hold exactly the graph's trees,
   thresholds, split modes, leaf weights, scaler and base values (at float32).
2. **Replay**: both engines on the same rows (`--csv`, or synthetic rows);
   labels must agree and confidences stay within `1e-5`.
3. **Boundary probes**: two rows per split node, routed to it and placed on its
   exact float32 crossing, built from the ONNX graph alone. They need no
   dataset and catch precision and comparison faults that replayed traffic
   almost never reaches. On the shipped forest: 191,482 probes, about 20 s.

Useful options: `--probe-set three|both`, `--tie-band 1e-6` (exact score ties
are reported, not failed), `--allow-unreached` (report nodes the probes miss
instead of failing), `--report-json PATH`. When probes fail, the gate also
names the first node where the artifact and the graph part.

CI runs the tests and the gate on every push.

## On a Jetson

```bash
pip install -e ".[kafka,zeromq]" -r requirements_jetson_onnx.txt
python scripts/classifier_node.py --bootstrap <host>:9092 --topic ids-suspicious-flow \
  --engine onnx --model artifacts/ids_rf.onnx --features artifacts/feature_columns.json
```

Use `--engine numpy --model artifacts/ids_rf_numpy.npz` where no ONNX Runtime
build exists. The full two-board setup is in
[`docs/deploy_2jetson.md`](docs/deploy_2jetson.md).

## Data, citation, license

CICIDS2017 is not redistributed; see [`docs/data.md`](docs/data.md).
MIT license. Release `v0.13.0` is archived on Zenodo (concept DOI
[10.5281/zenodo.22731927](https://doi.org/10.5281/zenodo.22731927); per-version
DOIs in `CITATION.cff`).

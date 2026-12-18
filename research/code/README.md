# Experiment code

Every experiment imports the `edgeids` library and writes one JSON file to `results/`.
[`../REPRODUCE.md`](../REPRODUCE.md) maps each table and number of the paper to its
script and result file, and gives the run commands.

```
research/code/
  edgeids/              experiment library (pip install -e research/code)
    data.py             test split loader, deployed anomaly gate
    datasets.py         CICIDS2017 / UNSW-NB15 / ToN-IoT splits
    forest.py           deployed forest: per-tree, lockstep, exact early exit
    onnx_forest.py      any ONNX Scaler + TreeEnsembleClassifier graph
    treelite_forest.py  the same graph as a Treelite model
    models.py           the four trained ensemble families and their export
    runtime.py          ONNX Runtime and NumPy outputs, comparisons
    gates.py            replay gate and probe gate
    probes.py           boundary probes; probes_ext.py: extra probe sets
    faults.py           injected arithmetic and exporter faults
    graph_faults.py     faults written into the ONNX graph
  experiments/          scripts behind the EASE 2027 paper (expN_*.py), board runners (*.sh)
    extended/           scripts no EASE number depends on (longer version, earlier versions)
  results/              result files (Apple M3); results_jetson/: on-board runs
  tests/                tests that need no dataset
  tools/                compare a re-run result or artifact with the committed one
  run_ease_checks.sh    re-runs the dataset-free checks and compares the results
```

## Setup

```bash
pip install -e . -e research/code -r research/code/requirements-lock.txt
python -m pytest research/code/tests -q
research/code/run_ease_checks.sh
```

The datasets are not redistributed; `../REPRODUCE.md` (Step 3) describes how to
prepare them. `exp3` and `exp4` also need the deployed anomaly gate
(`artifacts/anomaly_*`), which is not redistributed either; the other
experiments and the tests do not.

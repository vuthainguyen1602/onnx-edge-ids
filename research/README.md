# Research: experiment code and results

Experiments behind the paper on release gates for tree-ensemble runtimes: how
often replay passes a divergent runtime, what traffic-free boundary probes add,
and what the NumPy fallback costs on the boards. The manuscript is kept outside
this repository.

| Path | What it is |
|---|---|
| [`REPRODUCE.md`](REPRODUCE.md) | Step-by-step guide from a bare clone; maps every table and number of the paper to its script and result file |
| [`code/experiments/`](code/experiments/) | Scripts behind the EASE 2027 paper (`expN_*.py`), board runners (`*.sh`); `extended/` holds the rest |
| [`code/results/`](code/results/), [`code/results_jetson/`](code/results_jetson/) | Result files behind every number (workstation and on-board) |
| [`code/edgeids/`](code/edgeids/) | Shared experiment library: traversals, probes, fault injection |
| [`code/tests/`](code/tests/) | Tests that run without any dataset |
| [`code/run_ease_checks.sh`](code/run_ease_checks.sh) | Re-runs the dataset-free checks and compares with the committed results |

The serving software is the rest of the repository (`../src/onnx_edge_ids/`,
`../scripts/`). A test pins the experiment traversal to the packaged NumPy
engine, so the paper and the package cannot drift apart.

No Jetson is needed except for the board measurements: counts and verdicts come
out the same on any x86-64 or ARM64 machine, and throughput is labelled by
machine wherever it appears.

Earlier distributed-deployment work: [`vuthainguyen1602/Thesis_IDS`](https://github.com/vuthainguyen1602/Thesis_IDS).

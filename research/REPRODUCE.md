# Reproducing the paper on your own machine

Everything in this guide runs on an ordinary laptop or server (x86-64 or ARM64, Linux or macOS). No Jetson board is needed: the disagreement and label-identity counts in the paper's tables are machine-independent, and throughput is labelled by machine wherever it appears. The one exception is the on-board power and energy figures, which come from `tegrastats` on the boards.

The steps go from a bare clone to regenerated result files and a compiled PDF. Steps 1 and 2 need no dataset. Steps 3 onward need the CICIDS2017 test split (and, for `exp4`, which the EASE paper does not report, the CSE-CIC-IDS2018 test split).

## The EASE 2027 paper: which scripts back which result

This package serves more than one paper. The EASE 2027 paper's tables and numbers come from the scripts below, all directly under `research/code/experiments/` (results under `research/code/results/` unless marked `results_jetson/`). `research/code/experiments/extended/` holds the scripts no number in this paper depends on: material for a longer version (fault localization, gradual and temporal drift, extended split modes, compiled Treelite, GPU providers) and earlier versions of listed scripts (`exp2c` → `exp11b`, `exp33` → `exp49`, `exp52` → `exp58`). They still run and write to the same results folder.

| Paper item | Scripts | Result files |
|---|---|---|
| Table 2, datasets | Step 3, `exp10`, `exp61` | `exp10_cross_dataset.json`, `exp61_defect_prediction.json` |
| RQ1: six injected faults on the deployed forest | `exp2`, `exp11b` | `exp2_boundary_parity.json`, `exp11b_fault_confidence_gate.json` |
| Table 3, label flips (seed 0; seeds 1--4 in RQ2) | `exp2`, `exp5`, `exp10`, `seeds_table.py` | `exp5_generalization.json`, `exp10_cross_dataset.json`, `exp5_seeds_summary.json`, `exp10_seeds_summary.json` |
| Fig. 3, replay pass rates; Table 3, the traffic-free gate | `exp16`, `exp17`, `exp19` (also `--crossing`), `exp58` (rerouted probes) | `exp16_confidence_replay.json`, `exp17_converter_confidence.json`, `exp19_datafree_probes.json`, `exp19_datafree_probes_crossing.json`, `exp58_unreached_feasibility.json` |
| RQ2: generators at equal budget, coverage and label flips | `exp37` (generators of `exp30`) | `exp37_generator_coverage.json` |
| Table 4, one-node faults over ten seeds and four sizes, McNemar/Holm | `exp59` | `exp59_baselines_seeds_distance.json` |
| Table 5, one-node faults drawn without reference to the crossing, seventeen models | `exp62` (four `--only` groups, then `--merge`) | `exp62_random_faults.json` |
| Section 6: shared probe rows, sharding | `exp63` (then `--shards`) | `exp63_shared_probe_rows.json` |
| Table 6, faults by class | `exp40`, `exp44` (folds in `exp25`, `exp39`, `exp41`, `exp47`); `exp57` for the structure check on moved thresholds | `exp40_fault_class_ablation.json`, `exp44_fault_benchmark.json`, `exp57_structure_check.json` |
| Table 7 and Section 5.5, defect prediction (ApacheJIT) | `exp61` (`--faults-only` for the one-node faults) | `exp61_defect_prediction.json` |
| Sections 4 and 6: gate time and reach | `exp32`, `exp58` | `exp32_gate_timing.json`, `exp58_unreached_feasibility.json` |
| Section 4: A3/A5 checked by outcome on three architectures, ties | `exp27`, `exp5c` | `exp27_cross_arch_ties.json`, `exp10c_float32_ties_unsw.json` |
| Section 4: unreached nodes, float32-order rerouting, release policy | `exp58` | `exp58_unreached_feasibility.json` |
| Section 4: probes without routing reach 27% of nodes | `exp2b` | `exp2b_probe_ablation.json` |
| RQ1: equal-row replay, stratified draws, tolerance sweep | `exp60`, `exp36` | `exp60_replay_equal_rows.json`, `exp36_replay_sampling.json` |
| RQ1/RQ3: margins vs probabilities, contiguous windows, saturation | `exp51` | `exp51_margin_contiguous_saturation.json` |
| RQ2: fleet divergence on real attack flows | `exp14` | `exp14_fleet_divergence.json` |
| RQ2: training seeds, both gates | `exp38` | `exp38_seed_gates.json` |
| RQ2: other runtimes (Treelite, Hummingbird) | `exp22`, `exp39` | `exp22_treelite_runtime.json`, `exp39_hummingbird.json` |
| RQ2: Leafparity | `exp21`, `exp43` | `exp21_leafparity.json`, `exp43_converter_faults_leafparity.json` |
| Section 4: three-probe set against the crossing pair | `exp24` | `exp24_probe_straddle.json` |
| RQ2: structure check cost, exporter faults | `exp57`, `exp25` | `exp57_structure_check.json`, `exp25_exporter_mutations.json` |
| RQ3: ONNX Runtime 1.26/1.27 regression, release sweep | `exp5b`, `exp41`, `exp53` | `exp5b_ort_label_regression.json`, `exp41_ort_release_gate_<version>.json`, `exp53_ort_regression_minimal.json` |
| RQ3/Discussion: skl2onnx HistGradientBoosting threshold rounding | `exp12`, `exp12b` | `exp12_hgb_threshold_rounding_skl2onnx_1.20.0.json`, `exp12b_cicids_hgb_frontend_skl2onnx_1.20.0.json` |
| Section 3, cost of the fallback: lockstep speed, early exit | `exp1`, `exp3` | `exp1_lockstep_benchmark.json`, `results_jetson/exp3_exact_early_exit.json` |
| Section 3, cost of the fallback: board throughput, memory, energy | `exp8`, `exp46`, `exp18`, `exp20` | `results_jetson/exp8_summary.json`, `results_jetson/exp46_board_batch_sweep.json`, `results_jetson/exp18_repeats/exp18_summary.json` |
| RQ2: exact score ties, tie band | `exp5c` (also `--unsw`, `--jit`), `exp38`, `exp54` | `exp5c_float32_ties.json`, `exp10c_float32_ties_unsw.json`, `exp61c_float32_ties_jit.json`, `exp38_seed_gates.json`, `exp54_tie_band_tradeoff.json` |
| Discussion: gate on forests up to 3.0 million nodes | `exp55`, `exp56` | `exp55_gate_scaling.json`, `exp56_scaling_float64.json` |

Table 1 (prior work) and Table 8 (which check to run) summarize the above and have no script of their own. Six experiments are in the package but not reported in the paper:

- `exp4`: distribution shift, the frozen detector on CSE-CIC-IDS2018 (`exp4_drift.json`)
- `exp7`: end-to-end latency (`results_jetson/exp7_e2e.json`)
- `exp11`: ten draws of base rows (`exp11_probe_seeds_and_faults.json`)
- `exp26`: early exit on the twelve trained models (`exp26_early_exit_all_models.json`)
- `exp31`: disagreement set of each single-switch fault at every node (`exp31_probe_completeness.json`)
- `exp42`: Hummingbird on a CUDA GPU (`exp42_hummingbird_cuda.json`)

## What you need

| Item | Notes |
|------|-------|
| Python 3.9 or newer | The paper's runs used 3.12.4 |
| A C compiler is **not** needed | Every dependency ships wheels for x86-64 and ARM64 |
| Disk | Your Parquet splits, about 11 MB for the `exp5` exported models, and one throwaway virtualenv per ONNX Runtime release for `exp5b` |
| Time (Apple M3) | `exp2`: about 2 minutes; `exp5`: training the four forests takes about a minute, probing them longer; `exp5b`: dominated by seven `pip install onnxruntime==...` downloads; the rest: minutes |
| XeLaTeX | Only for Step 7 (the PDF); TeX Live or MacTeX |

Library versions the paper's result files were produced with (`research/code/results/exp5_generalization.json` records them):

| numpy | onnxruntime | scikit-learn | lightgbm | xgboost | skl2onnx | onnxmltools | pyarrow |
|-------|-------------|--------------|----------|---------|----------|-------------|---------|
| 2.5.3 | 1.30.0 | 1.9.1 | 4.7.0 | 3.4.1 | 1.20.0 | 1.16.0 | 25.0.1 |

Newer versions should work. ONNX Runtime is the one to pin if you want the counts against ONNX Runtime to match exactly: a different release is a different runtime, and `exp5b` exists precisely because two releases label differently.

## Step 1: clone and install

```bash
git clone https://github.com/vuthainguyen1602/onnx-edge-ids.git
cd onnx-edge-ids
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install -e ".[kafka,zeromq]"             # the served package (numpy, kafka-python, pyzmq)
pip install -e research/code                  # the experiments' library (edgeids)
pip install -r research/code/requirements.txt    # experiments: onnxruntime, pyarrow, scikit-learn, lightgbm, xgboost, skl2onnx, onnxmltools, pytest
```

The served forest is already in the repository: `artifacts/ids_rf.onnx` (ONNX), `artifacts/ids_rf_numpy.npz` (the NumPy export of the same graph) and `artifacts/feature_columns.json` (the 29 input columns in order).

## Step 2: checks that need no dataset

Run the test suite. It loads the shipped artifact, checks that the per-tree, block-lockstep and early-exit traversals agree, that the generic ONNX traversal reproduces ONNX Runtime, and that the experiment traversal matches the packaged `NumpyInferenceEngine`:

```bash
python -m pytest research/code/tests -q
```

Then exercise both serving backends on random rows and run the replay parity gate the same way (omit `--csv` and it probes with random flows):

```bash
python scripts/smoke_predict.py --engine onnx  --model artifacts/ids_rf.onnx
python scripts/smoke_predict.py --engine numpy --model artifacts/ids_rf_numpy.npz
python scripts/validate_parity.py --rows 2000 --report-json results/parity_report.json
```

`validate_parity.py` exits non-zero if label agreement drops below 100% or the confidence delta exceeds 1e-5. You can also re-export the NumPy artifact from the ONNX file and confirm that it serves the same forest as the committed one. Every shared array is identical; the committed file predates three arrays the current exporter adds (`strict`, `missing_true`, `base_values`), which hold the values the engine assumes when they are absent:

```bash
NUMPY_OUT=/tmp/ids_rf_numpy.npz ./scripts/export_artifacts.sh
python research/code/tools/compare_artifact.py artifacts/ids_rf_numpy.npz /tmp/ids_rf_numpy.npz && echo "same forest"
```

`research/code/run_ease_checks.sh` runs all of the above, then re-runs the EASE paper's experiments that need no dataset and compares each regenerated result file with the committed one (counts and verdicts exactly; times, versions and hosts ignored). Install `research/code/requirements-lock.txt`, the exact versions behind the paper, to make that comparison meaningful.

If everything above passes, the software side is reproduced. The rest is about the data.

## Step 3: prepare the data

The datasets are not redistributed. Get them from the Canadian Institute for Cybersecurity and cite the source papers (see `docs/data.md`):

- CICIDS2017: https://www.unb.ca/cic/datasets/ids-2017.html (Sharafaldin et al., ICISSP 2018)
- CSE-CIC-IDS2018: https://www.unb.ca/cic/datasets/ids-2018.html (only for `exp4`)

The experiments read each split as a **directory of Parquet part files** (`<dir>/*.parquet`) with these columns:

- the 29 feature columns named exactly as in `artifacts/feature_columns.json` (CICFlowMeter headers lower-cased, spaces and slashes replaced by underscores: `flow_duration`, `total_fwd_packets`, `flow_bytes_s`, ...), numeric;
- `label`: the attack name string (`BENIGN`, `DoS Hulk`, ...);
- `label_binary`: integer, 0 for benign and 1 for attack.

Extra columns are ignored. NaN and Inf in the features are set to 0 by the loader, the same policy as the serving path. The splits behind the paper's numbers:

| Split | Rows | Attack share | Used by |
|-------|------|--------------|---------|
| CICIDS2017 test | 447,275 | 15.0% | `exp1` to `exp5b` |
| CICIDS2017 train | the rest of the same dataset | | `exp5` samples 600,000 rows from it |
| CSE-CIC-IDS2018 test | 477,771 | 12.7% | `exp4` |

If you build the split yourself, the pandas skeleton below produces the expected layout from any DataFrame with those columns:

```python
import json, pandas as pd
cols = json.load(open("artifacts/feature_columns.json"))
df = ...                                        # your merged, cleaned CICIDS2017 frame
df.columns = [c.strip().lower().replace(" ", "_").replace("/", "_") for c in df.columns]
df["label_binary"] = (df["label"].str.upper() != "BENIGN").astype("int32")
test = df.sample(frac=0.2, random_state=42)
train = df.drop(test.index)
for name, part in [("train_data.parquet", train), ("test_data.parquet", test)]:
    part[cols + ["label", "label_binary"]].to_parquet(f"data/{name}/part-0.parquet", index=False)
```

A different split reproduces every mechanism the paper reports (0 flips for the float32 traversal, probes denser than replay, the ONNX Runtime 1.26/1.27 relabelling) but not the exact row counts, which belong to the paper's split. The boundary probes of `exp2` do not depend on the split at all beyond the row count: they are derived from the forest.

For Step 6 (the Kafka pipeline) and the replay gate on real flows you also want a CSV with the 29 feature columns as header:

```python
pd.read_parquet("data/test_data.parquet")[cols].head(20000).to_csv("replay_cicids2017.csv", index=False)
```

This CSV exercises the pipeline but does not reproduce the board figures of the paper. The board runs (`exp6`, `exp7`, `exp8` and their `*_kafkareplay` ZeroMQ counterparts in `code/results_jetson/`) replayed `jetson/sender/replay_cicids2017.csv` from the upstream thesis repository (10,000 rows rebuilt from that repository's own test split, 77 columns of which the producer sends the 29 above, sha1 `b4ec528bf3cb…`). The gate forwards 1,181 of its rows (11.81%), against 1,560 of the first 10,000 rows above (15.6%) and 1,694 of the first 20,000 (8.47%), and forwarded flows set the classifier's per-row cost: on the same board and transport, the first 10,000 rows above give ONNX Runtime 1.8x the throughput of the thesis replay (`exp8_summary_zeromq_head10k.json` vs `exp8_summary_zeromq_kafkareplay.json`). Use the thesis CSV to compare against the paper's board numbers.

## Step 4: gate artifacts (only for `exp3`, `exp4` and the pipeline)

The anomaly gate (autoencoder, scaler, threshold) is not redistributed. Copy `anomaly_autoencoder.pkl`, `anomaly_scaler.pkl` and `anomaly_threshold.json` into `artifacts/` from the upstream thesis repository as described in `docs/deploy_2jetson.md`. `exp1`, `exp2`, `exp2b`, `exp5`, `exp5b` and the tests do not need them. The pickles were written with an older scikit-learn and print a version warning on load; that is expected.

## Step 5: run the experiments

Each script writes one JSON under `research/code/results/`, overwriting the committed file of the same name, so `git diff research/code/results/` afterwards shows exactly what changed against the paper. 
`research/code/experiments/rerun_local.sh` runs the first experiments in one go: `exp1`, `exp2`, `exp2b`, `exp2c`, `exp3`, `exp4`, `exp5`, `exp5b` and `exp9`. Set `DATA` (required), and `SHIFTED`, `TRAIN` and `REPLAY_CSV` to run the steps that need them; a step whose input is unset is skipped. `exp3`, `exp4` and `exp9` also need the gate artifacts of Step 4. Every later experiment is run on its own, as listed below. For a check that needs no dataset, use `research/code/run_ease_checks.sh` (Step 2).

Run them from the repository root:

```bash
DATA=/path/to/data/test_data.parquet
TRAIN=/path/to/data/train_data.parquet
DATA2018=/path/to/data_2018/test_data.parquet

python research/code/experiments/exp1_lockstep_benchmark.py --data $DATA
python research/code/experiments/extended/exp1b_whole_forest_lockstep.py --data $DATA
python research/code/experiments/exp2_boundary_parity.py    --data $DATA
python research/code/experiments/exp2b_probe_ablation.py    --data $DATA        # reads exp2's JSON for the density ratios
python research/code/experiments/exp3_exact_early_exit.py   --data $DATA        # needs Step 4
python research/code/experiments/exp4_drift.py --in-dist $DATA --shifted $DATA2018   # needs Step 4
python research/code/experiments/exp5_generalization.py --train $TRAIN --test $DATA
python research/code/experiments/exp5b_ort_label_regression.py \
    --model research/code/results/exp5_models/sklearn_rf.onnx --data $DATA
python research/code/experiments/exp11_probe_seeds_and_faults.py --data $DATA   # ten base-row draws, data-free probes, six injected faults (~15 min)
for s in 1 2 3 4; do                                                        # four more training seeds (~9 min each)
  python research/code/experiments/exp5_generalization.py --train $TRAIN --test $DATA --seed $s \
      --models sklearn_rf,sklearn_hgb,lightgbm,xgboost_hist \
      --model-dir /tmp/exp5_models_seed$s --out research/code/results/exp5_seeds/seed$s.json
done
python research/code/experiments/exp5_seeds_summary.py                          # ranges over seeds 0 to 4
python research/code/experiments/exp12_hgb_threshold_rounding.py                # no dataset; rerun after installing skl2onnx 1.21.0 to see the fix
python research/code/experiments/exp12b_cicids_hgb_frontend.py --train $TRAIN --test $DATA
python research/code/experiments/exp14_fleet_divergence.py --data $DATA         # fleet divergence on real attack flows
python research/code/experiments/extended/exp15_converter_sweep.py --train $TRAIN --test $DATA --out research/code/results/exp15_converter_sweep_released.json
python research/code/experiments/exp11b_fault_confidence_gate.py --data $DATA   # the six faults against a gate that also checks confidences

UNSW=/path/to/unsw_nb15     # UNSW_NB15_training-set.csv (175,341 rows) and UNSW_NB15_testing-set.csv (82,332 rows)
python research/code/experiments/exp10_cross_dataset.py --name UNSW-NB15 \
    --train $UNSW/UNSW_NB15_training-set.csv --test $UNSW/UNSW_NB15_testing-set.csv --label-col label
TON=/path/to/ton_iot/Train_Test_Network_dataset   # train_test_network.csv (211,043 rows); no test file, so a stratified 70/30 split
python research/code/experiments/exp10_cross_dataset.py --name ToN-IoT --train $TON/train_test_network.csv --label-col label
python research/code/experiments/extended/exp10_table.py                                 # LaTeX rows from exp10's JSON
for s in 1 2 3 4; do                                                        # four more training seeds per dataset
  python research/code/experiments/exp10_cross_dataset.py --name UNSW-NB15 --train $UNSW/UNSW_NB15_training-set.csv \
      --test $UNSW/UNSW_NB15_testing-set.csv --label-col label --seed $s \
      --model-dir /tmp/exp10_models_seed$s --out research/code/results/exp10_seeds/unsw_nb15_seed$s.json
  python research/code/experiments/exp10_cross_dataset.py --name ToN-IoT --train $TON/train_test_network.csv --label-col label \
      --seed $s --model-dir /tmp/exp10_models_seed$s --out research/code/results/exp10_seeds/ton_iot_seed$s.json
done
python research/code/experiments/exp10_seeds_summary.py                         # ranges over seeds 0 to 4
python research/code/experiments/seeds_table.py                                # LaTeX rows of the five-seed appendix table
python research/code/experiments/exp5c_float32_ties.py --unsw $UNSW --run 2:/tmp/exp10_models_seed2/unsw_nb15 \
    --out research/code/results/exp10c_float32_ties_unsw.json                   # the 3 float32 flips of seed 2 are ties
# replay with the 1e-5 confidence check on all 13 models (runtime parity), and converter parity
# with the same check (retrains the 12 models with seed 0; the label-flip counts must match exp5/exp10)
python research/code/experiments/exp16_confidence_replay.py --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
python research/code/experiments/exp17_converter_confidence.py --cicids-train $TRAIN --cicids-test $DATA \
    --unsw $UNSW --ton-iot $TON/train_test_network.csv
# the release gate's data-free probes (scaler-offset base rows, all nodes) on all 13 models, with timings;
# --converter retrains the 12 models as exp17 does and also tests framework vs export (~5 min on an M3)
python research/code/experiments/exp19_datafree_probes.py --converter --cicids-train $TRAIN --cicids-test $DATA \
    --unsw $UNSW --ton-iot $TON/train_test_network.csv
# the same with the gate's default probe set, the crossing pair (writes exp19_datafree_probes_crossing.json)
python research/code/experiments/exp19_datafree_probes.py --probe-set crossing --converter --cicids-train $TRAIN --cicids-test $DATA \
    --unsw $UNSW --ton-iot $TON/train_test_network.csv
# Leafparity 0.1.2 on the 12 converter pairs; run from a separate venv with leafparity and the exp5 library
# versions (scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, ONNX Runtime 1.30), e.g. .lpvenv/
.lpvenv/bin/python research/code/experiments/exp21_leafparity.py --cicids-train $TRAIN --cicids-test $DATA \
    --unsw $UNSW --ton-iot $TON/train_test_network.csv
# Treelite 4.8 (GTIL) as a third runtime, rebuilt from each ONNX graph's node table; needs Python >= 3.11 and
# treelite in its own venv, e.g. .tlvenv/ (plus the numpy/onnxruntime/scikit-learn versions above)
.tlvenv/bin/python research/code/experiments/exp22_treelite_runtime.py --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
# lockstep block-budget ablation; --export-npy writes the 20,000 rows so a board without pandas can run the same rows
python research/code/experiments/extended/exp23_lockstep_block_ablation.py --data $DATA
python research/code/experiments/extended/exp23_lockstep_block_ablation.py --data $DATA --export-npy rows20k.npy   # then on the board: --npy rows20k.npy
# do the three probes straddle the threshold after float32 scaling? plus a two-probe set on the exact float32
# crossing (bisection), both through the data-free gate on all 13 models; needs no data (~6 min on an M3)
python research/code/experiments/exp24_probe_straddle.py
# exporter faults injected into the .npz of two models, against every gate (~20 min on an M3)
python research/code/experiments/exp25_exporter_mutations.py --data $DATA
python research/code/experiments/extended/exp25_table.py                               # LaTeX rows of the fault table
# exact early exit on the twelve trained models
python research/code/experiments/exp26_early_exit_all_models.py --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
# shipped exporter, engine and gate on all thirteen models (structure, probes, reach)
python research/code/experiments/extended/exp28_shipped_toolkit_all_models.py
# fault localization: the gate's two levels on the fourteen exporter faults and the six arithmetic faults
python research/code/experiments/extended/exp29_fault_localization.py
python research/code/experiments/extended/exp29_table.py                               # LaTeX rows of the localization table
# probe completeness: exact per-node disagreement sets of six arithmetic faults on the 13 models (seconds; no data)
python research/code/experiments/exp31_probe_completeness.py
python research/code/experiments/extended/exp31_table.py                               # LaTeX rows of the completeness table
# probes vs. replay, uniform, boundary and coverage-guided fuzzing on the same faults and budgets (~4 h on an M3)
python research/code/experiments/exp30_testing_baselines.py --data $DATA
python research/code/experiments/extended/exp30_table.py                               # LaTeX rows of the baselines table
# cost of the shipped gate's probe check on the 13 models, crossing pair vs. three-probe set (~10 min)
python research/code/experiments/exp32_gate_timing.py
# ranked localization (top-1, top-3, MRR) over exporter and single-node faults, crossing pair (~5 min)
python research/code/experiments/extended/exp33_localization_ranking.py
# gradual shift: windows mixing CICIDS2017 and CSE-CIC-IDS2018 in steps from 0 to 100% (~5 min)
python research/code/experiments/extended/exp34_gradual_drift.py --in-dist $DATA --shifted $DATA2018
# Treelite compiled to C (TL2cgen, needs a C compiler) against ONNX Runtime on the data-free probes; in .tlvenv/ plus `pip install tl2cgen`
.tlvenv/bin/python research/code/experiments/extended/exp35_treelite_compiled.py
# replay gate: 1,000 repeated 2,000-row draws (uniform, stratified proportional and balanced) and a
# confidence-tolerance sweep 1e-7..1e-2 on all 13 models, runtime parity (~5 min)
python research/code/experiments/exp36_replay_sampling.py --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
# ablation: node, branch and crossing coverage, float64 flips and single-node faults of the six exp30 generators (~5 min)
python research/code/experiments/exp37_generator_coverage.py --data $DATA
# confidence-checking replay and the data-free gate (both probe sets) over training seeds 1-4; seed 0 is exp16/17/19 (~2 h)
python research/code/experiments/exp38_seed_gates.py --cicids-train $TRAIN --cicids-test $DATA --unsw $UNSW \
    --ton-iot $TON/train_test_network.csv --seeds 1,2,3,4
# Hummingbird (tensor-compiled trees, PyTorch CPU and Apple GPU via MPS) as a further runtime; own venv .hbvenv/
# (pip install torch hummingbird-ml onnxruntime==1.30.0 onnx pyarrow pandas scikit-learn); then the base_values check (~30 min)
PYTHONPATH=research/code .hbvenv/bin/python research/code/experiments/exp39_hummingbird.py --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
PYTHONPATH=research/code .hbvenv/bin/python research/code/experiments/exp39_hummingbird.py --base-values-check --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
# fault-class ablation: coupled faults confined to one element (one leaf, one split feature) through the exp30 generators (~45 min)
python research/code/experiments/exp40_fault_class_ablation.py --data $DATA
# the gate under the ONNX Runtime releases with the changed decision rule, one venv per release
# (pip install onnxruntime==1.26.0 / 1.27.0 numpy onnx pyarrow pandas scikit-learn); 1.30.0 from the main venv as control
for py in /path/to/ort1.26.0/bin/python /path/to/ort1.27.0/bin/python venv/bin/python; do
  PYTHONPATH=research/code $py research/code/experiments/exp41_ort_release_gate.py --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
done
# crossing-pair edge cases as the shipped gate reports them: unreached nodes, nodes without a float32 crossing (seconds; no data)
python research/code/experiments/extended/exp52_reach_and_crossing.py
# tie band: how many genuine float64 label flips a band of width eps would excuse, eps = 0 to 1e-2 (~3 min; needs the exp5 and exp10 models, no dataset)
python research/code/experiments/exp54_tie_band_tradeoff.py
# gate cost on larger synthetic random forests: 1,000 trees, depth 25, 1,000 features (~45 min, ~3 GB RAM; no data)
python research/code/experiments/exp55_gate_scaling.py
# the same forests against a faulty float64 traversal and a float32 control, on 200,000 sampled crossing-pair probes each (~30 min; no data)
python research/code/experiments/exp56_scaling_float64.py
# structure check: cost and false alarms on the thirteen correct artifacts, and exp30's forty moved thresholds (~1 min; needs the exp5 and exp10 models)
python research/code/experiments/exp57_structure_check.py
# unreached nodes: float32 feasibility, rerouting, release policy and verdicts on rerouted probes (~1 min; needs the exp5 and exp10 models, no data)
python research/code/experiments/exp58_unreached_feasibility.py
# one-node faults over seeds 0-9 and four fault sizes, all six generators at equal rows, timing, paired McNemar tests (~25 min on an M3)
python research/code/experiments/exp59_baselines_seeds_distance.py --data $DATA
# replay pass probability at the crossing pair's row count, from exp16/exp17/exp32 (seconds, no runs)
python research/code/experiments/exp60_replay_equal_rows.py
# just-in-time defect prediction (ApacheJIT, MSR 2022): download apachejit_train.csv and apachejit_test_large.csv from
# https://github.com/hosseinkshvrz/apachejit/tree/master/dataset into $APACHEJIT; trains the four families and runs every gate
# (~35 min on an M3, mostly the 551k-node random forest); --faults-only then adds the ten-seed one-node faults (~25 min)
python research/code/experiments/exp61_defect_prediction.py --data $APACHEJIT
python research/code/experiments/exp61_defect_prediction.py --data $APACHEJIT --faults-only
# one-node faults drawn without reference to the crossing, seventeen models (needs the exp5, exp10 and exp61 models; the groups can run
# side by side, ~30 min on an M3, mostly the two largest forests); --check first reproduces 96 exp59 cells (~15 s)
python research/code/experiments/exp62_random_faults.py --check --cicids $DATA
python research/code/experiments/exp62_random_faults.py --only cicids --cicids $DATA
python research/code/experiments/exp62_random_faults.py --only unsw --unsw $UNSW
python research/code/experiments/exp62_random_faults.py --only ton --ton-iot $TON/train_test_network.csv
python research/code/experiments/exp62_random_faults.py --only jit --jit $APACHEJIT
python research/code/experiments/exp62_random_faults.py --merge
# shared probe rows on the same models (~12 min), then the gate split over 1, 2 and 4 processes (~12 min); no data needed
python research/code/experiments/exp63_shared_probe_rows.py
python research/code/experiments/exp63_shared_probe_rows.py --shards --only cicids/deployed_rf unsw/sklearn_rf jit/sklearn_rf
python research/code/experiments/exp5c_float32_ties.py --jit $APACHEJIT --run 0:research/code/results/exp61_models \
    --out research/code/results/exp61c_float32_ties_jit.json                   # its one float32 flip is a tie (~30 s)
# Hummingbird on a CUDA GPU (Jetson Orin, JetPack 6.2 with cuda-libraries-12-6 installed): venv with NVIDIA's JetPack 6.1
# PyTorch wheel (torch-2.5.0a0+872d972e41.nv24.08), numpy<2, hummingbird-ml, onnxruntime==1.23.2; cusparseLt 0.6.2.3 from
# NVIDIA's redistributable archive on LD_LIBRARY_PATH (~25 min on the board)
PYTHONPATH=research/code ~/hbvenv2/bin/python research/code/experiments/exp42_hummingbird_cuda.py --cicids $DATA --unsw $UNSW --ton-iot $TON/train_test_network.csv
# Leafparity and the data-free probes on the same converter faults written into the graph (whole-graph, single-node,
# coupled and multi-node), XGBoost and scikit-learn RF trained without a scaler so the unmutated pairs are EQUIVALENT;
# the .lpvenv of exp21 (~45 min)
PYTHONPATH=research/code .lpvenv/bin/python research/code/experiments/exp43_converter_faults_leafparity.py --cicids-train $TRAIN --cicids-test $DATA
# the fault benchmark: every fault of exp30/40/43 and the real defects of exp12/39/41, with class, provenance and outcomes (no new runs)
python research/code/experiments/exp44_fault_benchmark.py
# temporal evaluation on CSE-CIC-IDS2018: pooled thesis splits re-split by day; frozen (train 14-16 Feb) and expanding-window
# RF and XGBoost plus the deployed forest; runtime parity, data-free gate, replay power, detection and feature drift per day (~1 h)
python research/code/experiments/extended/exp45_temporal_drift.py --data2018 "$(dirname $DATA2018)"   # the directory holding train_data.parquet and test_data.parquet
# batch-size sweep ON a Jetson board (Jetson #2, 25 W): latency p50/p99, rows/s, CPU cores, backend memory and idle-subtracted
# energy per row for ONNX Runtime, the lockstep and the per-tree NumPy engines at batches 1-2,000, plus the gate's cost on the
# board (~40 min). Copy src/, artifacts/, research/code/edgeids/ and this script to the board, and a venv with numpy 2.2.6,
# onnxruntime 1.23.2 and onnx (the gate reads the graph); results go to code/results_jetson/
python research/code/experiments/exp46_board_batch_sweep.py --csv replay.csv --out exp46_board_batch_sweep.json
# real converter defects in onnxmltools 1.16.0 and skl2onnx 1.20.0 vs the releases that fix them (1.17.0 and 1.21.0);
# after810 is the onnxmltools build with only the threshold fix, to separate the two LightGBM defects:
# train in .lpvenv, convert in a separate venv (.e3venv, same library pins as .lpvenv) once per converter build, evaluate in .lpvenv
PYTHONPATH=research/code .lpvenv/bin/python research/code/experiments/exp47_converter_releases.py train --cicids-train $TRAIN --cicids-test $DATA
PYTHONPATH=research/code .e3venv/bin/python research/code/experiments/exp47_converter_releases.py convert --tag released
.e3venv/bin/pip install --no-deps --force-reinstall git+https://github.com/onnx/onnxmltools@edef44c56a
PYTHONPATH=research/code .e3venv/bin/python research/code/experiments/exp47_converter_releases.py convert --tag after810 --models lgbm_zero
.e3venv/bin/pip install --no-deps --force-reinstall onnxmltools==1.17.0 skl2onnx==1.21.0
PYTHONPATH=research/code .e3venv/bin/python research/code/experiments/exp47_converter_releases.py convert --tag fixed
PYTHONPATH=research/code .lpvenv/bin/python research/code/experiments/exp47_converter_releases.py evaluate --cicids-test $DATA   # ~15 min
python research/code/experiments/exp44_fault_benchmark.py   # rerun to fold exp47 into the benchmark
# three levels of the crossing pair's guarantee (routing, output, label) on 80 single-node faults (needs the exp5 and exp43 models)
python research/code/experiments/extended/exp48_guarantee_levels.py
# localization of complex faults, ranked (top-1/top-3/MRR, entries inspected), probes vs Leafparity on the exp43 faults (~2 h)
PYTHONPATH=research/code .lpvenv/bin/python research/code/experiments/extended/exp49_localization_ranks.py --cicids-train $TRAIN --cicids-test $DATA
# extended probes for equality, categorical and missing-value splits (edgeids/probes_ext.py); --fixed-python is exp47's .e3venv,
# left with onnxmltools 1.17.0 by the last convert step
PYTHONPATH=research/code .lpvenv/bin/python research/code/experiments/extended/exp50_split_modes.py --cicids-train $TRAIN --cicids-test $DATA \
    --unsw $UNSW --fixed-python .e3venv/bin/python
# margins as the comparison, contiguous 2,000-row replay windows and probe saturation on the thirteen models (exp51):
# stage the models, probes and framework outputs on the Mac, run the runtimes on Jetson #2, analyse on the Mac.
# On the board: a venv with onnxruntime==1.23.2 (the board release) for cpu123 and --numpy, and one with a CUDA
# build of onnxruntime 1.24 for cuda124 (op placement from ORT's profiler goes to cuda124_placement.json)
EXP51=results/exp51
python research/code/experiments/exp51_prepare.py --out $EXP51 --cicids-train $TRAIN --cicids-test $DATA \
    --unsw $UNSW --ton $TON/train_test_network.csv
rsync -a $EXP51/ <jetson2>:exp51/ && rsync -a --exclude results --exclude results_jetson research/code/ <jetson2>:exp51_code/
#   on the board (needs numpy and onnxruntime only; reruns skip finished outputs):
#   /path/to/ort1.23.2/bin/python ~/exp51_code/experiments/exp51_board.py ~/exp51 --numpy
#   /path/to/ort1.23.2/bin/python ~/exp51_code/experiments/exp51_board.py ~/exp51 --ort cpu123
#   /path/to/ort1.24-cuda/bin/python ~/exp51_code/experiments/exp51_board.py ~/exp51 --ort cuda124 \
#       --providers CUDAExecutionProvider,CPUExecutionProvider
rsync -a <jetson2>:exp51/ $EXP51/
python research/code/experiments/exp51_analyze.py $EXP51
# cross-architecture ties: write probe sets, run both runtimes on each machine, compare.
# the two tie-prone models are the CICIDS2017 RF of seed 4 (exp5 --seed 4 --models sklearn_rf) and the UNSW-NB15 RF of seed 2
python research/code/experiments/exp27_make_probe_sets.py --out $EXP27 --cicids $DATA --unsw $UNSW \
    --ton-iot $TON/train_test_network.csv --extra CICIDS2017:4:/tmp/exp5_models_seed4/sklearn_rf.onnx \
    --extra UNSW-NB15:2:/tmp/exp10_models_seed2/unsw_nb15/sklearn_rf.onnx
for f in research/code/experiments/exp27_run_ort.py research/code/experiments/exp27_run_numpy.py; do
  python $f --dir $EXP27 --tag m3                                              # repeat with --tag x86 in an x86-64
done                                                                           # container and --tag jetson on the board
python research/code/experiments/exp27_compare.py --dir $EXP27 --pair m3:x86 --pair m3:jetson \
    --pair m3_numpy:x86_numpy --pair m3_numpy:jetson_numpy --pair m3:m3_numpy --pair x86:x86_numpy --pair jetson:jetson_numpy
# exp13 (GPU providers) runs on Jetson #2 with a GPU build of ONNX Runtime; see results_jetson/exp13_ort_providers.json
```

What to expect, and which numbers depend on your machine:

| Script | Paper table | Machine-independent | Machine-dependent |
|--------|-------------|---------------------|-------------------|
| `exp1` | per-tree vs lockstep | label agreement on 5,000 rows | all rows/s and speedups (71x at batch 1 ... 0.9x at 2,000 on Apple M3; 80x ... 1.2x on Jetson #2) |
| `exp2` | boundary parity | 95,741 internal nodes, 815 distinct (feature, threshold) pairs, 287,223 probes, float64 flips 328 on probes and 15 on replay, float32 flips 0 and 0 | the `seconds` field |
| `exp2b` | probe ablation (unrouted row of the boundary table) | 133 float64 flips on 286,065 unrouted probes (117 rows per pair, seed 0), 38% of probes exercising their pair, 27% of internal nodes exercised, float32 flips 0 | the `seconds` field |
| `exp3` | exact early exit | 104.1 of 200 trees on gate-forwarded rows, labels identical on every row, share of rows decided at the first check | the `*_seconds` and `speedup` fields (2.05x on Apple M3, 1.94x on Jetson #2) |
| `exp4` | distribution shift | F1 and gate recall on both splits, 0 parity flips, early exit exact, undecided share 4.8% vs 28.2% | none |
| `exp5` | other forests | float32 flips 0 on every forest; probe-vs-replay density ratios; trees per shared threshold (72 / 4 / 2) | `train_seconds` |
| `exp10` | UNSW-NB15 and ToN-IoT (`tab:datasets`) | 39 / 14 features; float32 flips 0 on every model; float64 / framework flips on probes and replay; framework fed the graph's float32 scaling: 0-5 replay flips, except 1,014 for UNSW-NB15 HGB | `train_seconds`, `seconds` |
| `exp5b` | release sweep | 1.26.0 and 1.27.0 label attack whenever P > 0 (negative first probability column); the other releases agree with scikit-learn | none |

Notes:

- `exp5` trains scikit-learn RandomForest and HistGradientBoosting, LightGBM and XGBoost on a 600,000-row sample (`--train-rows`, seed 0), writes the exported models to `research/code/results/exp5_models/` and probes up to 100,000 internal nodes per model (`--max-nodes`). The counts for the four trained forests depend on the training sample; the row for the deployed forest (`deployed_rf`) does not. Use `--models` to run a subset.
- `exp5b` creates one virtualenv per release under `$TMPDIR/exp5b_ort_venvs` (`--venv-dir`) and installs `onnxruntime==<version>` into each, so it needs network access and a Python for which wheels of every listed release exist (the paper's run used Python 3.12; trim `--versions` if a release has no wheel for yours). The committed result was taken on this same export (`exp5` with the default seed and 600,000 training rows), so a re-run with the defaults reproduces the count exactly; a different training sample reproduces the relabelling pattern (0 flips on agreeing releases, hundreds of thousands on 1.26.0 and 1.27.0), not the count.
- `exp10` uses the whole UNSW-NB15 training and test files (both are under the `--train-rows`/`--test-rows` caps), so with the versions above a re-run reproduces the committed counts. In five full runs one count moved once: LightGBM's framework-vs-ORT flips on the on-threshold probes read 89 instead of 90 (261 instead of 262 in total); the trained model and every other count were identical. A run replaces the whole entry for `--name`, so run a `--models` subset with its own `--out` or it drops the other models from the committed file.
- `exp1` timings are noisy on a busy machine. Close other work and, on laptops, keep the machine on mains power.

### Other runtimes: the full results

The paper summarizes these in one sentence (RQ2, *Other runtimes*). Every graph was also served by Treelite 4.8, both interpreted (GTIL, `exp22`) and compiled to C (TL2cgen, `exp35`), and by Hummingbird 0.4.12, which compiles trees into PyTorch tensor programs (`exp39`, CPU and the Apple GPU through MPS; `exp42`, the Jetson's GPU through CUDA).

- In float32, Treelite passes the gate and replay on all thirteen models. Hummingbird does too on the seven graphs without base values, with every implementation and on the Apple GPU (confidence deviation at most 8.3e-7). In float64 the probes fail both runtimes on all thirteen models.
- On the six HistGradientBoosting and XGBoost graphs, Hummingbird drops the base values. Replay (75 to 4,213 flipped labels) and both probe sets fail it.
- On the Jetson's GPU through CUDA, every implementation also passes (deviation at most 6.9e-7), apart from 16 exact score ties on the ToN-IoT forest. Switching the matrix products to TF32 or bf16 changed no output.

### The ONNX Runtime 1.26.0 / 1.27.0 regression

Two ONNX Runtime releases, 1.26.0 and 1.27.0 (CPU provider), change the decision rule of a binary random forest exported by skl2onnx: such a graph is a `TreeEnsembleClassifier` with a **single weight column** (P(class 1) per leaf, summed over trees) and `post_transform` `NONE`. Under those two releases the first probability column is negative and the label output is class 1 whenever P(class 1) > 0, instead of > 0.5. 1.19.2, 1.22.1, 1.25.1, 1.28.0 and 1.30.0 agree with scikit-learn. Graphs with two weight columns (HistGradientBoosting, LightGBM, XGBoost exports and the deployed forest) are not affected. It can be reproduced at three levels; the first needs no dataset:

```bash
# one virtualenv per affected release; each needs only onnxruntime and numpy (the committed run used Python 3.12 on macOS arm64)
python3.12 -m venv /tmp/ort1.26.0 && /tmp/ort1.26.0/bin/pip install onnxruntime==1.26.0 "numpy<2.3"
python3.12 -m venv /tmp/ort1.27.0 && /tmp/ort1.27.0/bin/pip install onnxruntime==1.27.0 "numpy<2.3"

# 1. no data (seconds): a 20-tree forest on synthetic data, exported with skl2onnx, under each release and the main venv's as control
python research/code/experiments/exp53_ort_regression_minimal.py /tmp/ort1.26.0/bin/python /tmp/ort1.27.0/bin/python
#    expected: 1.26.0 and 1.27.0 label 1000 of 1000 rows class 1 (879 differ from P > 0.5); 1.30.0 labels 121, as scikit-learn does

# 2. the CICIDS2017 random-forest export of exp5 on the whole test split (installs every release itself into throwaway venvs)
python research/code/experiments/exp5b_ort_label_regression.py --model research/code/results/exp5_models/sklearn_rf.onnx --data $DATA
#    expected: 1.26.0 and 1.27.0 change 380,842 of 447,275 labels (85%); the other releases change none

# 3. the release gate itself (probes and replay) under each release: the exp41 loop above
#    expected: both checks fail the three single-column random forests under 1.26.0 and 1.27.0, and pass them under 1.30.0
```

The committed results record the release, NumPy, Python and platform of each run: `results/exp53_ort_regression_minimal.json` (macOS 15.5 arm64, Python 3.12.4, scikit-learn 1.9.1, skl2onnx 1.20.0), `results/exp5b_ort_label_regression.json` and `results/exp41_ort_release_gate_<version>.json`.

## Step 6 (optional): the two-node pipeline on two ordinary hosts

The on-board table needs the pipeline, not the boards. Any two Linux/macOS hosts plus a third (or one of the two) as producer will do, with a Kafka broker on it for the Kafka transport. ZeroMQ needs no broker (`pip install -e ".[zeromq]"`):

```bash
# classifier host (binds :5556; serves exactly --batch-size rows unless the linger expires)
python scripts/classifier_node.py --transport zeromq --zmq-endpoint 'tcp://*:5556' --engine onnx --batch-size 20 --metrics-csv results/onnx_b20.csv

# gate host (binds :5555, scores each producer batch as it arrives)
python scripts/gate_node.py --transport zeromq --zmq-in 'tcp://*:5555' --zmq-out tcp://<classifier-ip>:5556

# producer host: 100-row batches, standing in for the Kafka gate's batch of 100
python scripts/csv_producer.py --csv replay_cicids2017.csv --transport zeromq --zmq-endpoint tcp://<gate-ip>:5555 --batch-size 100 --rate 0
```

The board scripts take `TRANSPORT=zeromq` for the same runs: `exp6_gate_node_run.sh` (with `zmq_sink.py` draining the gate's output on the coordinator), `exp7_e2e_run.sh` and `exp8_classifier_repeat.sh`. The paper's ZeroMQ figures are the `*_kafkareplay` results; the gate needs scikit-learn and joblib in the venv it runs from.

**Repeating the single-run board figures.** `exp18_board_repeats.sh` (run on the coordinator) repeats, `REPS` times each, the four end-to-end rows and the gate-node rows over Kafka and ZeroMQ, with the parameters of the original runs, and `exp18_repeat_summary.py` reports mean, SD, median and range per configuration:

```bash
J1=bvdung@<jetson1> J2=bvdung@<jetson2> COORD=<coordinator-ip> BOOTSTRAP=<coordinator-ip>:9092 \
CSV=/path/to/replay_cicids2017.csv REPS=5 ./research/code/experiments/exp18_board_repeats.sh results_jetson_repeats/
```

`STEPS=energy` (not in the default) measures idle-subtracted inference energy per backend with `exp20_classifier_energy.py` on a quiet Jetson #2: idle, each backend at saturation, idle again, three times, in one session (about 10 minutes). `STEPS=e2e` or `STEPS=gate` runs one part; `E2E_CONFIGS` and `GATE_TRANSPORTS` narrow it further, e.g. to redo one failed repeat. Kafka must be running on the coordinator for the Kafka runs, and both boards need the venv the earlier board runs used, at `~/onnx-edge-ids-paper/venv` (with scikit-learn and joblib for the gate).

For Kafka, follow `docs/deploy_2jetson.md` and read "Jetson #1" as the gate host and "Jetson #2" as the classifier host. The only board-specific parts are `tegrastats` for the power column and `requirements_jetson_onnx.txt` for the ARM64 ONNX Runtime wheel; on a laptop or server, `pip install -e .[onnx]` installs the runtime instead.

```bash
# Kafka host (bring up any Kafka broker on :9092, then)
python scripts/init_topics.py --bootstrap localhost:9092 --partitions 2

# gate host
python scripts/gate_node.py --bootstrap <kafka-ip>:9092

# classifier host, once per backend and batch size
python scripts/classifier_node.py --bootstrap <kafka-ip>:9092 --engine onnx  --batch-size 20 --metrics-csv results/onnx_b20.csv
python scripts/classifier_node.py --bootstrap <kafka-ip>:9092 --engine numpy --batch-size 20 --metrics-csv results/numpy_b20.csv

# Kafka host: replay flows
python scripts/csv_producer.py --csv replay_cicids2017.csv --rate 0
```

Throughput, p95 latency, RSS and cold start will differ from the Jetson figures and should be reported as measured on your hosts. Label agreement between the two backends and the forward rate of the gate should not differ.

## Step 7 (optional): compare with the paper

The manuscript sources are not distributed in this repository. Numbers in the paper are typed in, not generated, so after re-running an experiment compare `git diff research/code/results/` with the paper's tables by hand.

## If something does not match

- **Counts differ against ONNX Runtime but the float32 traversal still shows 0 flips:** check `python -c "import onnxruntime; print(onnxruntime.__version__)"`. The paper's counts are against 1.30.0 with the CPU provider.
- **`exp2` flips differ by a handful on replay:** the replay rows are the test split, so a different split gives a different count; the probe counts should match exactly since they come from the forest. `exp2b`'s probes embed test-split rows too (base rows drawn with seed 0), so all of its counts move with the split; the routed-vs-unrouted density ratio should stay near 2.5x.
- **`exp3`/`exp4` fail to load `anomaly_*.pkl`:** Step 4 was skipped, or a very old scikit-learn is installed; 1.3 or newer loads them with a warning.
- **`exp5b` fails to install a release:** that release has no wheel for your Python or platform. Drop it from `--versions`; the regression is visible with `1.25.1,1.26.0,1.28.0` alone.

## Where each paper number comes from

Paths are relative to `research/code/`.

| Table or figure | Result files |
|---|---|
| Boundary parity (`tab:boundary`) | `results/exp2_boundary_parity.json`, `results/exp2b_probe_ablation.json` |
| Base-row draws, data-free probes, injected faults (`tab:faults`) | `results/exp11_probe_seeds_and_faults.json` |
| Fleet divergence on real attack flows (boundary section) | `results/exp14_fleet_divergence.json` |
| Other forests (`tab:generalize`) | `results/exp5_generalization.json` (seed 0), `results/exp5_seeds/seed1.json`..`seed4.json`, `results/exp5_seeds_summary.json` (ranges over five seeds) |
| CICIDS2017 HGB threshold rounding = 963 of 1,362 framework flips | `results/exp12b_cicids_hgb_frontend_skl2onnx_1.20.0.json`, `results/exp12b_cicids_hgb_frontend_skl2onnx_main.json` |
| skl2onnx 1.20.0 HGB threshold rounding (toy, datasets paragraph) | `results/exp12_hgb_threshold_rounding_skl2onnx_1.20.0.json`, `results/exp12_hgb_threshold_rounding_skl2onnx_main.json` |
| Converter/runtime sweep, seven families, faithful float32 always matches ORT | `results/exp15_converter_sweep_released.json`, `results/exp15_converter_sweep_skl2onnx_main.json` |
| GPU providers leave the forest on the CPU kernel (threats) | `results_jetson/exp13_ort_providers.json` |
| Other datasets (`tab:datasets`) | `results/exp10_cross_dataset.json` |
| Replay gate with the confidence check: six faults, label-only vs. labels + confidence | `results/exp11b_fault_confidence_gate.json` (and `results/exp2c_confidence_gate.json` for the float64 fault alone) |
| Replay gate with the confidence check on all 13 models, runtime parity | `results/exp16_confidence_replay.json` |
| Converter parity (framework vs. export) with the confidence check | `results/exp17_converter_confidence.json` |
| Data-free probes on all 13 models: gate verdicts and cost (`tab:datafree`) | `results/exp19_datafree_probes.json` |
| Data-free gate with the default crossing pair on all 13 models, runtime and converter parity | `results/exp19_datafree_probes_crossing.json` |
| Leafparity on the converter pairs (`tab:leafparity-run`) | `results/exp21_leafparity.json` |
| Treelite as a third runtime of the same graphs (`tab:treelite`) | `results/exp22_treelite_runtime.json` |
| Lockstep block-budget ablation (`tab:blockbudget`) | `results/exp23_lockstep_block_ablation.json` (Apple M3), `results_jetson/exp23_lockstep_block_ablation.json` (Jetson #2) |
| Five training seeds on UNSW-NB15 and ToN-IoT (sensitivity, threats) | `results/exp10_seeds_summary.json` (from `results/exp10_seeds/`), `results/exp10c_float32_ties_unsw.json` |
| Shipped gate's own run: probes in 16 s, 2,000-row replay 0.14 s (per-row means x 2,000, both runtimes) | `validation/parity_boundary_m3_20261013.json` (see `validation/README.md`) |
| Five-seed appendix table, all twelve trained models (`tab:seeds`) | `results/exp5_seeds_summary.json`, `results/exp10_seeds_summary.json` (rows printed by `experiments/seeds_table.py`) |
| Probe straddle after float32 scaling, and exact-crossing probes (Section 4, probe construction) | `results/exp24_probe_straddle.json` |
| Exporter faults vs. structure check, replay and probe sets (`tab:mutants`) | `results/exp25_exporter_mutations.json` |
| Exact early exit on the twelve trained models | `results/exp26_early_exit_all_models.json` |
| Cross-architecture ties: both runtimes on M3, x86-64 and Jetson | `results/exp27_cross_arch_ties.json` |
| Shipped exporter and engine on all thirteen models; reach and pair coverage | `results/exp28_shipped_toolkit_all_models.json` |
| Fault localization from failing probes (probe targets; first divergence artifact vs. graph; `tab:localize`) | `results/exp29_fault_localization.json` (rows printed by `experiments/extended/exp29_table.py`) |
| Probe completeness: per-node disagreement sets, three-probe set vs. crossing pair (`tab:completeness`) | `results/exp31_probe_completeness.json` (rows printed by `experiments/extended/exp31_table.py`) |
| Probes against testing baselines, including engine-code mutants and single-node faults (`tab:baselines`) | `results/exp30_testing_baselines.json` (rows printed by `experiments/extended/exp30_table.py`) |
| Shipped gate's probe-check cost on the 13 models, crossing pair vs. three-probe set (operational recommendation) | `results/exp32_gate_timing.json` |
| Ranked localization: top-1, top-3 and MRR over 48 single-element faults | `results/exp33_localization_ranking.json` |
| Gradual shift: detection, serving parity and undecided-rate alarm on mixtures of the two splits | `results/exp34_gradual_drift.json` |
| Compiled Treelite (TL2cgen) as a further runtime, on the data-free probes | `results/exp35_treelite_compiled.json` |
| Repeated and stratified replay draws, confidence-tolerance sweep (RQ1) | `results/exp36_replay_sampling.json` |
| Generator ablation: coverage, float64 flips, single-node faults (`tab:baselines`, EASE version) | `results/exp37_generator_coverage.json` |
| Confidence-checking replay and data-free gate over five training seeds | `results/exp38_seed_gates.json` |
| Hummingbird as a runtime of a different family, and its dropped base values | `results/exp39_hummingbird.json` |
| Fault-class ablation, coupled one-element faults (`tab:faultsummary`, EASE version) | `results/exp40_fault_class_ablation.json` |
| The gate (probes and replay) under ONNX Runtime 1.26.0, 1.27.0 and 1.30.0 | `results/exp41_ort_release_gate_<version>.json` |
| Hummingbird on the Jetson's CUDA GPU at float32, TF32 and bf16 matmul precision | `results/exp42_hummingbird_cuda.json` |
| Crossing-pair edge cases on the 13 models: unreached nodes (57) and nodes without a float32 crossing (0 of 611,629) | `results/exp52_reach_and_crossing.json` |
| ONNX Runtime 1.26.0/1.27.0 regression without a dataset (synthetic forest, skl2onnx export) | `results/exp53_ort_regression_minimal.json` |
| Tie-band trade-off: float64 label flips a band would excuse, per model and probe set | `results/exp54_tie_band_tradeoff.json` |
| Gate cost and reach on synthetic forests up to millions of split nodes | `results/exp55_gate_scaling.json` |
| The float64 fault still caught on those forests | `results/exp56_scaling_float64.json` |
| Structure check cost and false alarms | `results/exp57_structure_check.json` |
| Unreached nodes: which no float32 row reaches (27 of 57), float32-order rerouting, `--require-reach` before and after, verdicts on rerouted probes | `results/exp58_unreached_feasibility.json` |
| One-node faults over ten seeds and four fault sizes, equal rows, timing, McNemar/Holm (`tab:seeds10`) | `results/exp59_baselines_seeds_distance.json` |
| Replay at the crossing pair's row count (RQ1, equal rows) | `results/exp60_replay_equal_rows.json` |
| One-node faults drawn without reference to the crossing, seventeen models, McNemar/Holm (`tab:random`) | `results/exp62_random_faults.json` |
| Shared probe rows and sharding | `results/exp63_shared_probe_rows.json` |
| Just-in-time defect prediction on ApacheJIT: replay, converter, traffic-free gate, one-node faults (`tab:jit`) | `results/exp61_defect_prediction.json` (models in `results/exp61_models/`) |
| Leafparity vs the data-free probes on the same converter faults, incl. multi-node faults | `results/exp43_converter_faults_leafparity.json` |
| Fault benchmark: class, provenance, Theorem 1 coverage and outcomes of every fault | `results/exp44_fault_benchmark.json` |
| Temporal evaluation on CSE-CIC-IDS2018, day by day: parity vs detection | `results/exp45_temporal_drift.json` |
| Batch-size sweep on Jetson #2: latency, throughput, CPU, memory and energy per row of each backend (`tab:batchsweep`) | `results_jetson/exp46_board_batch_sweep.json`, `results_jetson/exp46_tegrastats/` |
| Four real converter defects (onnxmltools 1.16.0, skl2onnx 1.20.0) vs the releases that fix them (1.17.0, 1.21.0): replay, data-free probes, Leafparity (`tab:releases`) | `results/exp47_converter_releases.json` |
| Routing, output and label levels of the guarantee on single-node faults (`tab:levels`) | `results/exp48_guarantee_levels.json` |
| Ranked localization of complex faults, probes vs Leafparity (`tab:locrank`) | `results/exp49_localization_ranks.json` |
| Extended probes on equality, categorical and missing-value splits (`tab:splitmodes`) | `results/exp50_split_modes.json` |
| Margins vs probabilities as the comparison (relative tolerance), contiguous 2,000-row replay windows vs uniform draws, share of probes where the logistic output saturates (RQ1 *Sampling and tolerance*, RQ2 *Against testing baselines*, RQ3) | `results/exp51_margin_contiguous_saturation.json` |
| Backend cost (`tab:engines`) | `results_jetson/exp8_summary.json`, `results_jetson/exp8_summary_zeromq_kafkareplay.json`, `results_jetson/exp6_gate_node.json`, `results_jetson/exp6_gate_node_zeromq_kafkareplay.json` |
| Cold start (`tab:coldstart`) | `results_jetson/exp8_summary.json` (ONNX Runtime and per-tree rows, pooled), `results_jetson/exp8_cold_start_j2_head.json` (lockstep row) |
| End-to-end latency (`tab:e2e`) | `results_jetson/exp7_e2e.json`, `results_jetson/exp7_e2e_zeromq_kafkareplay.json` |
| Gate drain over ZeroMQ, 100,000 records (Discussion) | `results_jetson/exp6_gate_node_zeromq_kafkareplay_max.json` |
| Five-run repeats: end-to-end table, gate rows, energy per row (`tab:e2e`, `tab:engines`) | `results_jetson/exp18_repeats/exp18_summary.json` (aggregates), `exp18_e2e.json` (per run), `gate/gate_*_rep*.json`, `energy/exp20_classifier_energy.json` |
| Lockstep throughput (`fig:lockstep`) | `results_jetson/exp1_lockstep_benchmark.json`, `results/exp1_lockstep_benchmark.json` |
| Whole-forest lockstep slower than the per-tree loop at batch 2,000 (lockstep section, Discussion) | `results/exp1b_whole_forest_lockstep.json` |
| Exact early exit (`tab:earlyexit`) | `results_jetson/exp3_exact_early_exit.json` |
| Distribution shift (`tab:drift`) | `results/exp4_drift.json` |
| Drift alarm (`tab:alarm`) | `results/exp9_drift_alarm.json` |

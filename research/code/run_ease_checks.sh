#!/usr/bin/env bash
# Re-run the EASE 2027 paper's checks that need no dataset and compare each regenerated result file
# with the committed one (counts and verdicts exactly; times, versions and hosts are ignored).
#
#   research/code/run_ease_checks.sh            # from the repository root, in the environment of
#                                                # research/code/requirements-lock.txt
#
# Tier 1 needs nothing but the clone. Tier 2 also needs the models that exp5 and exp10 write to
# research/code/results/exp5_models and exp10_models (Step 5 of REPRODUCE.md); it is skipped if they
# are absent. Each result file is restored after its comparison, so the checkout is left as it was.
# Needs no git: it also runs in a downloaded archive. Exits non-zero on any mismatch.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
RES=research/code/results
EXP=research/code/experiments
fail=0
ok()  { echo "PASS  $1"; }
bad() { echo "FAIL  $1"; fail=1; }

check() {  # check NAME SCRIPT RESULT
  local name=$1 script=$2 result=$3 committed
  [ -f "$result" ] || { bad "$name (no committed $result)"; return; }
  committed=$(mktemp)
  cp "$result" "$committed"
  if ! "$PY" "$EXP/$script" > "/tmp/ease_check_$name.log" 2>&1; then
    bad "$name (script failed, see /tmp/ease_check_$name.log)"
  elif "$PY" research/code/tools/compare_results.py "$committed" "$result"; then
    ok "$name"
  else
    bad "$name ($result differs from the committed file)"
  fi
  mv "$committed" "$result"
}

echo "== Tier 1: no dataset, no trained models"
"$PY" -m pytest -q tests research/code/tests > /tmp/ease_check_tests.log 2>&1 && ok "test suites" || bad "test suites (see /tmp/ease_check_tests.log)"
"$PY" scripts/validate_parity.py --rows 2000 --report-json /tmp/ease_parity_report.json > /tmp/ease_check_parity.log 2>&1 \
  && ok "release gate on the shipped forest" || bad "release gate (see /tmp/ease_check_parity.log)"
NUMPY_OUT=/tmp/ease_ids_rf_numpy.npz ./scripts/export_artifacts.sh > /dev/null 2>&1
"$PY" research/code/tools/compare_artifact.py artifacts/ids_rf_numpy.npz /tmp/ease_ids_rf_numpy.npz \
  && ok "NumPy artifact re-export serves the same forest" || bad "NumPy artifact re-export differs"
check exp60 exp60_replay_equal_rows.py "$RES/exp60_replay_equal_rows.json"

echo "== Tier 2: trained models of exp5/exp10, no dataset"
if [ -d "$RES/exp5_models" ] && [ -d "$RES/exp10_models" ]; then
  check exp57 exp57_structure_check.py       "$RES/exp57_structure_check.json"
  check exp52 exp52_reach_and_crossing.py    "$RES/exp52_reach_and_crossing.json"
  check exp58 exp58_unreached_feasibility.py "$RES/exp58_unreached_feasibility.json"
  check exp31 exp31_probe_completeness.py    "$RES/exp31_probe_completeness.json"
  check exp54 exp54_tie_band_tradeoff.py     "$RES/exp54_tie_band_tradeoff.json"
  check exp24 exp24_probe_straddle.py        "$RES/exp24_probe_straddle.json"
else
  echo "SKIP  tier 2: run exp5 and exp10 first (REPRODUCE.md, Step 5)"
fi
exit $fail

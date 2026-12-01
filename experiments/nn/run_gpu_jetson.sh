#!/usr/bin/env bash
# GPU pass for the NN study: copy the model dirs to the Jetson, run run_jetson_gpu.py there,
# copy the new logits back, and summarize on the Mac.
#
# Required environment (nothing is hard-coded, so the script carries no host or account):
#   JETSON      ssh target, e.g. user@host
#   REMOTE_DIR  working directory on the board (created if missing)
#   REMOTE_PY   board Python with tensorrt and onnxruntime-gpu (CUDA EP) importable
# Optional:
#   TRT_MODES   TensorRT precisions for the fault models (default fp32,tf32)
#   SSH_OPTS    extra ssh options, e.g. "-o HostKeyAlias=..."
#   GPU_ARGS    extra run_jetson_gpu.py arguments, e.g. --skip-ort when the board has no CUDA EP
#   STEP        all | push | preflight | start | status | run | pull | analyze   (default all)
#               start launches the board run detached and returns; status prints its log tail
#
# usage: JETSON=... REMOTE_DIR=... REMOTE_PY=... experiments/nn/run_gpu_jetson.sh
set -euo pipefail
: "${JETSON:?set JETSON}" "${REMOTE_DIR:?set REMOTE_DIR}" "${REMOTE_PY:?set REMOTE_PY}"
TRT_MODES="${TRT_MODES:-fp32,tf32}"
STEP="${STEP:-all}"
SSH_OPTS="${SSH_OPTS:-}"
GPU_ARGS="${GPU_ARGS:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LOCAL="$REPO/results/nn"

push() {
  ssh $SSH_OPTS "$JETSON" "mkdir -p '$REMOTE_DIR/code' '$REMOTE_DIR/results'"
  rsync -a -e "ssh $SSH_OPTS" "$HERE/run_jetson.py" "$HERE/run_jetson_gpu.py" "$JETSON:$REMOTE_DIR/code/"
  # model dirs: graphs, inputs and fault graphs only; logits stay on the Mac
  rsync -a -e "ssh $SSH_OPTS" --prune-empty-dirs \
    --include='*/' --include='model.onnx' --include='x_test.npy' --include='x_probe.npy' \
    --include='x_calib.npy' --include='faults/*.onnx' --exclude='*' \
    "$LOCAL/" "$JETSON:$REMOTE_DIR/results/"
}

preflight() {
  ssh $SSH_OPTS "$JETSON" "cd '$REMOTE_DIR/code' && '$REMOTE_PY' -c \"
import tensorrt as trt, numpy; print('tensorrt', trt.__version__, 'numpy', numpy.__version__)
if '--skip-ort' not in '$GPU_ARGS':
    import onnxruntime as ort; p = ort.get_available_providers(); print('onnxruntime', ort.__version__, p)
    assert 'CUDAExecutionProvider' in p, 'this onnxruntime has no CUDA EP (use GPU_ARGS=--skip-ort)'
\""
}

CMD="cd '$REMOTE_DIR/code' && '$REMOTE_PY' run_jetson_gpu.py '$REMOTE_DIR/results' --trt-modes '$TRT_MODES' $GPU_ARGS"

run() {  # blocking; the script skips finished outputs, so re-running resumes
  preflight
  ssh $SSH_OPTS "$JETSON" "$CMD > '$REMOTE_DIR/gpu_run.log' 2>&1; echo EXIT \$? >> '$REMOTE_DIR/gpu_run.log'; tail -5 '$REMOTE_DIR/gpu_run.log'"
}

start() {  # detached: survives a dropped ssh session
  preflight
  ssh $SSH_OPTS "$JETSON" "setsid nohup bash -c \"$CMD; echo EXIT \\\$?\" > '$REMOTE_DIR/gpu_run.log' 2>&1 < /dev/null & echo started"
}

status() {
  ssh $SSH_OPTS "$JETSON" "tail -3 '$REMOTE_DIR/gpu_run.log'; pgrep -f '[r]un_jetson_gpu.py' >/dev/null && echo RUNNING || echo STOPPED"
}

pull() {
  rsync -a -e "ssh $SSH_OPTS" --include='*/' --include='logit_*_jetson_ort_cuda*.npy' --include='faults/logit_*__*.npy' \
    --include='gpu_meta.json' --exclude='*' "$JETSON:$REMOTE_DIR/results/" "$LOCAL/"
  rsync -a -e "ssh $SSH_OPTS" "$JETSON:$REMOTE_DIR/gpu_run.log" "$LOCAL/gpu_run.log"
}

analyze() {
  cd "$HERE" && "$REPO/venv/bin/python" analyze_gpu.py && "$REPO/venv/bin/python" analyze.py >/dev/null
}

case "$STEP" in
  all) push; run; pull; analyze ;;
  push|preflight|start|status|run|pull|analyze) "$STEP" ;;
  *) echo "unknown STEP=$STEP" >&2; exit 2 ;;
esac

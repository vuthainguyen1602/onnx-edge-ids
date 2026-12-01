"""Jetson: is a TensorRT engine build reproducible, and what makes it so?

Arms per model dir (needs model.onnx, x_test.npy, x_calib.npy, ref_test.npy):
  A  baseline      fresh builder, no cache: fp16 x N, tf32 x N, int8 x N_INT8
  B  timing cache  one shared timing cache per (model, precision), fp16/tf32 x M
  D  typed fp16    model_typed_fp16.onnx (scaler FP32, rest FP16) built STRONGLY_TYPED, x M
  C  pin scaler    fp16 with every layer before the first MatMul/Conv forced to FP32
                   (OBEY_PRECISION_CONSTRAINTS), x M
Per build: engine sha256, output sha256, verdict flips vs float64 reference,
non-finite outputs, max relative delta, rerun-identical flag, and the per-layer
precision/tactic list (DETAILED profiling) saved once per distinct engine.

usage: python3 rebuild_study.py <root> [N] [M] [N_INT8]   -> <root>/rebuild_study.jsonl
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt

from run_jetson import BATCH, LOGGER, Calibrator, run


def network(onnx_path, typed=False):
    builder = trt.Builder(LOGGER)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if typed else 0
    net = builder.create_network(flags)
    parser = trt.OnnxParser(net, LOGGER)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError(str(parser.get_error(0)))
    return builder, net


def build(onnx_path, mode, nfeat, calib, cache=None, pin=False, typed=False):
    builder, net = network(onnx_path, typed)
    cfg = builder.create_builder_config()
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if typed:
        mode = "typed"
    if mode not in ("tf32", "typed"):
        cfg.clear_flag(trt.BuilderFlag.TF32)
    if mode == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    prof.set_shape("x", (1, nfeat), (BATCH, nfeat), (BATCH, nfeat))
    cfg.add_optimization_profile(prof)
    if mode == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = Calibrator(calib)
        cfg.set_calibration_profile(prof)
    if cache is not None:
        cfg.set_timing_cache(cache, ignore_mismatch=False)
    pinned = []
    if pin:
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for i in range(net.num_layers):
            layer = net.get_layer(i)
            if layer.type in (trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.CONVOLUTION):
                break
            if layer.type in (trt.LayerType.SHAPE, trt.LayerType.CONSTANT) or any(
                    layer.get_output(o).dtype not in (trt.float32, trt.float16) for o in range(layer.num_outputs)):
                continue
            layer.precision = trt.float32
            for o in range(layer.num_outputs):
                layer.set_output_type(o, trt.float32)
            pinned.append(f"{layer.name}:{layer.type}")
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError(f"build failed {mode}")
    blob = bytes(blob)
    engine = trt.Runtime(LOGGER).deserialize_cuda_engine(blob)
    return engine, blob, pinned


def layer_info(engine):
    insp = engine.create_engine_inspector()
    info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
    out = []
    for layer in info.get("Layers", []):
        if isinstance(layer, dict):
            out.append({k: layer.get(k) for k in ("Name", "LayerType", "TacticName", "Precision")
                        if k in layer} | {"out": [t.get("Format/Datatype") for t in layer.get("Outputs", [])]})
        else:
            out.append({"raw": layer})
    return out


def stats(z, ref):
    fin = np.isfinite(z)
    rel = np.abs(z.astype(np.float64) - ref) / np.maximum(np.abs(ref), 1)
    return {"flips": int(((z > 0) != (ref > 0)).sum()), "nonfinite": int((~fin).sum()),
            "max_rel": float(rel[fin].max()) if fin.any() else None,
            "out_sha": hashlib.sha256(z.tobytes()).hexdigest()[:16]}


def main():
    root = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    m = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    n8 = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    log = root / "rebuild_study.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line); done.add((r["model"], r["arm"], r["mode"], r["rep"]))
    seen_engines = set()
    eng_dir = root / "engine_layers"; eng_dir.mkdir(exist_ok=True)
    print("TensorRT", trt.__version__, flush=True)
    for d in sorted(p for p in root.iterdir() if (p / "model.onnx").exists()):
        x, ref, calib = np.load(d / "x_test.npy"), np.load(d / "ref_test.npy"), np.load(d / "x_calib.npy")
        plan = [("A", "fp16", i) for i in range(n)] + [("A", "tf32", i) for i in range(n)] + \
               [("A", "int8", i) for i in range(n8)] + [("B", "fp16", i) for i in range(m)] + \
               [("B", "tf32", i) for i in range(m)] + [("C", "fp16", i) for i in range(m)] + \
               [("D", "fp16", i) for i in range(m)]
        caches = {}
        for arm, mode, rep in plan:
            if (d.name, arm, mode, rep) in done:
                continue
            cache = None
            if arm == "B":
                if mode not in caches:
                    caches[mode] = trt.Builder(LOGGER).create_builder_config().create_timing_cache(b"")
                cache = caches[mode]
            t = time.perf_counter()
            src = d / ("model_typed_fp16.onnx" if arm == "D" else "model.onnx")
            engine, blob, pinned = build(src, mode, x.shape[1], calib, cache=cache, pin=(arm == "C"),
                                         typed=(arm == "D"))
            esha = hashlib.sha256(blob).hexdigest()[:16]
            z1 = run(engine, x)
            z2 = run(engine, x)
            rec = {"model": d.name, "arm": arm, "mode": mode, "rep": rep, "engine_sha": esha,
                   "rerun_identical": bool(np.array_equal(z1, z2, equal_nan=True)),
                   "build_s": round(time.perf_counter() - t, 1), "pinned": pinned} | stats(z1, ref)
            if esha not in seen_engines:
                seen_engines.add(esha)
                (eng_dir / f"{esha}.json").write_text(json.dumps(layer_info(engine), indent=1))
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(d.name, arm, mode, rep, rec["flips"], rec["nonfinite"], esha, flush=True)


if __name__ == "__main__":
    main()

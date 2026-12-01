"""Run the exported MLP through TensorRT on a Jetson at several precisions; save logits.

usage: python3 run_trt.py <dir> [fp32 tf32 fp16 int8 ...]
Needs only tensorrt + numpy; CUDA memory via ctypes on libcudart.
"""
import ctypes
import sys
import os
import time
from pathlib import Path

import numpy as np
import tensorrt as trt

cudart = ctypes.CDLL("libcudart.so")
H2D, D2H = 1, 2
BATCH = 4096
STEM = os.environ.get("STEM", "test")  # x_<STEM>.npy -> logit_<prefix><name>.npy
PREFIX = "" if STEM == "test" else f"{STEM}_"
LOGGER = trt.Logger(trt.Logger.WARNING)


def check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed: cuda error {rc}")


def dmalloc(nbytes):
    p = ctypes.c_void_p()
    check(cudart.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cudaMalloc")
    return p


def memcpy(dst, src, nbytes, kind):
    check(cudart.cudaMemcpy(dst, src, ctypes.c_size_t(nbytes), kind), "cudaMemcpy")


class Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, x, cache):
        super().__init__()
        self.x, self.i, self.cache = np.ascontiguousarray(x), 0, cache
        self.buf = dmalloc(BATCH * x.shape[1] * 4)

    def get_batch_size(self):
        return BATCH

    def get_batch(self, names):
        if self.i >= len(self.x):
            return None
        b = np.ascontiguousarray(self.x[self.i:self.i + BATCH])
        self.i += BATCH
        if len(b) < BATCH:
            return None
        memcpy(self.buf, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, H2D)
        return [int(self.buf.value)]

    def read_calibration_cache(self):
        return self.cache.read_bytes() if self.cache.exists() else None

    def write_calibration_cache(self, data):
        self.cache.write_bytes(bytes(data))


def build(d, mode, nfeat):
    builder = trt.Builder(LOGGER)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, LOGGER)
    if not parser.parse((d / "mlp_ids.onnx").read_bytes()):
        raise RuntimeError(str(parser.get_error(0)))
    cfg = builder.create_builder_config()
    if mode != "tf32":
        cfg.clear_flag(trt.BuilderFlag.TF32)  # strict FP32 unless TF32 is the point
    if mode == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    if mode == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = Calibrator(np.load(d / "x_calib.npy"), d / "trt_int8.cache")
    prof = builder.create_optimization_profile()
    prof.set_shape("x", (1, nfeat), (BATCH, nfeat), (BATCH, nfeat))
    cfg.add_optimization_profile(prof)
    if mode == "int8":
        cfg.set_calibration_profile(prof)
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError(f"engine build failed for {mode}")
    return trt.Runtime(LOGGER).deserialize_cuda_engine(blob)


def run(engine, x):
    ctx = engine.create_execution_context()
    n, f = x.shape
    din, dout = dmalloc(BATCH * f * 4), dmalloc(BATCH * 4)
    ctx.set_tensor_address("x", int(din.value))
    ctx.set_tensor_address("logit", int(dout.value))
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, BATCH):
        b = np.ascontiguousarray(x[i:i + BATCH])
        ctx.set_input_shape("x", b.shape)
        memcpy(din, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, H2D)
        if not ctx.execute_async_v3(0):
            raise RuntimeError("execute failed")
        check(cudart.cudaDeviceSynchronize(), "sync")
        o = np.empty(len(b), dtype=np.float32)
        memcpy(o.ctypes.data_as(ctypes.c_void_p), dout, o.nbytes, D2H)
        out[i:i + len(b)] = o
    cudart.cudaFree(din); cudart.cudaFree(dout)
    return out


def main():
    d, modes = Path(sys.argv[1]), sys.argv[2:] or ["fp32", "tf32", "fp16", "int8"]
    x = np.load(d / f"x_{STEM}.npy")
    print("TensorRT", trt.__version__)
    for mode in modes:
        t = time.perf_counter()
        eng = build(d, mode, x.shape[1])
        tb = time.perf_counter() - t
        t = time.perf_counter()
        out = run(eng, x)
        print(f"jetson_trt_{mode}: build {tb:.1f}s run {time.perf_counter() - t:.2f}s")
        np.save(d / f"logit_{PREFIX}jetson_trt_{mode}.npy", out)


if __name__ == "__main__":
    main()

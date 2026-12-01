"""Jetson side: for every model dir under <root>, build TensorRT engines at each precision
R times (fresh build each time, no calibration cache) and run test + probe inputs.
Also runs ORT CPU if an onnxruntime interpreter is given.

usage: python3 run_jetson.py <root> [repeats]
Writes <dir>/logit_{test,probe}_jetson_trt_<mode>_r<k>.npy
"""
import ctypes
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt

MODES = ["fp32", "tf32", "fp16", "int8"]
BATCH = 4096
cudart = ctypes.CDLL("libcudart.so")
H2D, D2H = 1, 2
LOGGER = trt.Logger(trt.Logger.ERROR)


def check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what}: cuda error {rc}")


def dmalloc(n):
    p = ctypes.c_void_p()
    check(cudart.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)), "cudaMalloc")
    return p


def memcpy(dst, src, n, kind):
    check(cudart.cudaMemcpy(dst, src, ctypes.c_size_t(n), kind), "cudaMemcpy")


class Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, x):
        super().__init__()
        self.x, self.i = np.ascontiguousarray(x, dtype=np.float32), 0
        self.buf = dmalloc(BATCH * x.shape[1] * 4)

    def get_batch_size(self):
        return BATCH

    def get_batch(self, names):
        if self.i + BATCH > len(self.x):
            return None
        b = np.ascontiguousarray(self.x[self.i:self.i + BATCH]); self.i += BATCH
        memcpy(self.buf, b.ctypes.data_as(ctypes.c_void_p), b.nbytes, H2D)
        return [int(self.buf.value)]

    def read_calibration_cache(self):
        return None

    def write_calibration_cache(self, data):
        pass


def build(onnx_path, mode, nfeat, calib):
    builder = trt.Builder(LOGGER)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, LOGGER)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError(str(parser.get_error(0)))
    cfg = builder.create_builder_config()
    if mode != "tf32":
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
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError(f"build failed: {mode}")
    return trt.Runtime(LOGGER).deserialize_cuda_engine(blob)


def run(engine, x):
    ctx = engine.create_execution_context()
    n, f = x.shape
    din, dout = dmalloc(BATCH * f * 4), dmalloc(BATCH * 4)
    ctx.set_tensor_address("x", int(din.value)); ctx.set_tensor_address("logit", int(dout.value))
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
    root, reps = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print("TensorRT", trt.__version__, flush=True)
    for d in sorted(p for p in root.iterdir() if (p / "model.onnx").exists()):
        xs = {s: np.load(d / f"x_{s}.npy") for s in ("test", "probe")}
        calib = np.load(d / "x_calib.npy")
        for mode in MODES:
            for r in range(reps):
                if all((d / f"logit_{s}_jetson_trt_{mode}_r{r}.npy").exists() for s in xs):
                    continue
                t = time.perf_counter()
                eng = build(d / "model.onnx", mode, xs["test"].shape[1], calib)
                for s, x in xs.items():
                    np.save(d / f"logit_{s}_jetson_trt_{mode}_r{r}.npy", run(eng, x))
                print(f"{d.name} {mode} r{r} {time.perf_counter() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()

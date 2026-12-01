"""Train, export, reference, probes and faults for one (dataset, arch, seed); then run
the Mac runtimes (ORT CPU, CoreML) on test + probes and ORT CPU on every fault model.

usage: build.py <dataset> <arch> <seed>   -> results/nn/<dataset>_<arch>_s<seed>/
"""
import json
import sys
import time

import numpy as np
import onnxruntime as ort

from common import REPO, export, load_dataset, make_faults, make_probes, ref64, train

PROVIDERS = {
    "mac_ort_cpu": ["CPUExecutionProvider"],
    "mac_ort_coreml": [("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndGPU", "ModelFormat": "MLProgram"}),
                       "CPUExecutionProvider"],
}


def ort_run(path, x, providers, batch=4096):
    s = ort.InferenceSession(str(path), providers=providers)
    return np.concatenate([s.run(None, {"x": x[i:i + batch]})[0][:, 0] for i in range(0, len(x), batch)])


def f1(z, y):
    p = z > 0
    tp, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
    return float(2 * tp / (2 * tp + fp + fn))


def main():
    ds, arch, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out = REPO / "results" / "nn" / f"{ds}_{arch}_s{seed}"
    (out / "faults").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    xtr, ytr, xte, yte, feats = load_dataset(ds, seed=seed)
    net = train(arch, xtr, ytr, seed)
    nf = xtr.shape[1]
    export(net, out / "model.onnx", nf)
    ref = ref64(net, xte)
    xp, tgt, pair, pinfo = make_probes(net)
    pref = ref64(net, xp)
    np.save(out / "x_test.npy", xte); np.save(out / "y_test.npy", yte); np.save(out / "ref_test.npy", ref)
    np.save(out / "x_probe.npy", xp); np.save(out / "ref_probe.npy", pref)
    np.savez(out / "probe_meta.npz", target=tgt, pair=pair)
    np.save(out / "x_calib.npy", xtr[:8192])

    for name, prov in PROVIDERS.items():
        np.save(out / f"logit_test_{name}.npy", ort_run(out / "model.onnx", xte, prov))
        np.save(out / f"logit_probe_{name}.npy", ort_run(out / "model.onnx", xp, prov))

    fmeta = {}
    for fname, (fnet, desc, kind) in make_faults(net, xte, feats).items():
        p = out / "faults" / f"{fname}.onnx"
        export(fnet, p, nf)
        np.save(out / "faults" / f"logit_test_{fname}.npy", ort_run(p, xte, PROVIDERS["mac_ort_cpu"]))
        np.save(out / "faults" / f"logit_probe_{fname}.npy", ort_run(p, xp, PROVIDERS["mac_ort_cpu"]))
        fmeta[fname] = {"desc": desc, "kind": kind}

    meta = {"dataset": ds, "arch": arch, "seed": seed, "n_features": nf, "train_rows": int(len(xtr)),
            "test_rows": int(len(xte)), "attack_share_test": float(yte.mean()), "f1_ref": f1(ref, yte),
            "probes": pinfo, "faults": fmeta, "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("dataset", "arch", "seed", "f1_ref", "probes", "seconds")}))


if __name__ == "__main__":
    main()

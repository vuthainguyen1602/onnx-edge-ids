"""Dataset-free reproduction of the ONNX Runtime 1.26.0/1.27.0 label regression.

skl2onnx exports a binary RandomForestClassifier as a TreeEnsembleClassifier with a
single weight column (P(class 1) per leaf, summed over trees) and post_transform NONE.
ONNX Runtime 1.26.0 and 1.27.0 return a negative first probability column for that
graph and label a row as class 1 whenever P(class 1) > 0, not > 0.5. This script
trains a small forest on synthetic data, exports it, and runs the same graph and
inputs under each Python interpreter given (one per ONNX Runtime release), recording
the release, platform and how many labels differ from P(class 1) > 0.5.

    python exp53_ort_regression_minimal.py /path/to/ort1.26.0/bin/python /path/to/ort1.27.0/bin/python
    (each interpreter needs only onnxruntime and numpy; the current interpreter is run as control)

Needs scikit-learn and skl2onnx in the current interpreter (as for exp5).
"""

import json
import os
import platform
import subprocess
import sys
import tempfile

import numpy as np

from edgeids.data import RESULTS

CHILD = r'''
import json, platform, sys, numpy as np, onnxruntime as ort
x = np.load(sys.argv[2])["x"]
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
lab, prob = s.run(None, {s.get_inputs()[0].name: x})
lab = np.asarray(lab).reshape(-1).astype(np.int64); prob = np.asarray(prob)
print(json.dumps({
    "onnxruntime": ort.__version__, "numpy": np.__version__, "python": platform.python_version(),
    "machine": platform.machine(), "system": platform.system(), "rows": int(len(x)),
    "label_class1_rows": int((lab == 1).sum()), "p_gt_half_rows": int((prob[:, 1] > 0.5).sum()),
    "p_gt_zero_rows": int((prob[:, 1] > 0).sum()),
    "labels_differing_from_p_gt_half": int((lab != (prob[:, 1] > 0.5)).sum()),
    "probability_column0_min": float(prob[:, 0].min()),
}))
'''


def main():
    from skl2onnx import to_onnx
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier

    x, y = make_classification(n_samples=4000, n_features=8, weights=[0.85], random_state=0)
    x = x.astype(np.float32)
    rf = RandomForestClassifier(n_estimators=20, max_depth=6, random_state=0).fit(x[:3000], y[:3000])
    onx = to_onnx(rf, x[:1], options={id(rf): {"zipmap": False}})
    node = next(n for n in onx.graph.node if n.op_type == "TreeEnsembleClassifier")
    attrs = {a.name: a for a in node.attribute}
    graph = {"weight_columns": len(set(attrs["class_ids"].ints)),
             "post_transform": attrs["post_transform"].s.decode() if "post_transform" in attrs else "NONE"}
    tmp = tempfile.mkdtemp()
    model, data = os.path.join(tmp, "rf.onnx"), os.path.join(tmp, "x.npz")
    with open(model, "wb") as f:
        f.write(onx.SerializeToString())
    np.savez(data, x=x[3000:])
    runs = []
    for py in sys.argv[1:] + [sys.executable]:
        out = subprocess.run([py, "-c", CHILD, model, data], capture_output=True, text=True)
        if out.returncode:
            runs.append({"python": py, "error": out.stderr.strip().splitlines()[-1]})
        else:
            runs.append(json.loads(out.stdout))
        print(json.dumps(runs[-1]), flush=True)
    import skl2onnx
    import sklearn
    res = {"graph": graph, "scikit_learn": sklearn.__version__, "skl2onnx": skl2onnx.__version__,
           "sklearn_class1_rows": int(rf.predict(x[3000:]).sum()), "host": platform.platform(), "runs": runs}
    with open(os.path.join(RESULTS, "exp53_ort_regression_minimal.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}))


if __name__ == "__main__":
    main()

"""Check that a re-exported NumPy artifact serves the same forest as the committed one.

    python compare_artifact.py COMMITTED.npz REEXPORTED.npz

Every array the two files share must be identical. The committed artifact predates three arrays the
current exporter writes (strict, missing_true, base_values); the engine falls back to all-False,
all-False and zeros when they are absent, so a re-export passes if it holds exactly those values.
Metadata may gain keys but must not change one the committed file has, except source_model, the
path of the ONNX file it was exported from, which differs from machine to machine.
"""

import json
import sys

import numpy as np

DEFAULTS = {"strict": False, "missing_true": False, "base_values": 0.0}


def main():
    a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
    problems = []
    for k in a.files:
        if k == "metadata_json":
            continue
        if k not in b.files or a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k]):
            problems.append(f"array {k} differs")
    for k in set(b.files) - set(a.files) - {"metadata_json"}:
        if k not in DEFAULTS or not np.all(b[k] == DEFAULTS[k]):
            problems.append(f"new array {k} is not the engine's default")
    ma, mb = json.loads(str(a["metadata_json"])), json.loads(str(b["metadata_json"]))
    problems += [f"metadata {k} changed" for k in ma if k != "source_model" and ma[k] != mb.get(k)]
    for p in problems:
        print("  " + p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

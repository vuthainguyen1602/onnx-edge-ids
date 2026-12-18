"""Compare a regenerated result file with the committed one, ignoring machine-dependent fields.

    python compare_results.py COMMITTED.json REGENERATED.json

Counts, flags and verdicts must match exactly; floats must agree to a relative 1e-9. Keys that hold
wall-clock times, throughput, dates, hostnames or library versions are skipped, since they change
with the machine and not with the result. Exits 1 and lists the differing paths otherwise.
"""

import json
import math
import re
import sys

SKIP = re.compile(r"(sec|seconds|time|timing|_s$|_ms$|_ms_|per_s|rows_s|throughput|speed|elapsed|date|stamp|generated|"
                  r"host|platform|machine|cpu|version|python|path|dir)", re.I)


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if SKIP.search(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'committed' if k in a else 'regenerated'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            out.append(f"{path}: {a!r} != {b!r}")
        elif not (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15) or (math.isnan(a) and math.isnan(b))):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")


def main():
    with open(sys.argv[1]) as f:
        committed = json.load(f)
    with open(sys.argv[2]) as f:
        regenerated = json.load(f)
    out = []
    diff(committed, regenerated, "", out)
    for line in out[:40]:
        print("  " + line)
    if len(out) > 40:
        print(f"  ... {len(out) - 40} more")
    sys.exit(1 if out else 0)


if __name__ == "__main__":
    main()

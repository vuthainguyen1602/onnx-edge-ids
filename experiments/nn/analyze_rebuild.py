"""Summarise rebuild_study.jsonl: reproducibility of TensorRT engine builds per arm.

usage: analyze_rebuild.py <rebuild_study.jsonl> [engine_layers dir]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = {"A": "baseline (fresh build)", "B": "shared timing cache", "C": "scaler pinned FP32 (constraints)",
        "D": "typed FP16 ONNX, STRONGLY_TYPED"}


def main():
    recs = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    layers = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    g = defaultdict(list)
    for r in recs:
        g[(r["arm"], r["mode"], r["model"])].append(r)
    lines = [f"# TensorRT rebuild study: {len(recs)} builds, {len({r['model'] for r in recs})} models", "",
             "| arm | precision | models | builds | models with >1 distinct output | models with >1 engine | "
             "builds with non-finite | models with any non-finite build | flips per build (median / max) | rerun identical |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for (arm, mode, model), rs in g.items():
        by[(arm, mode)].append(rs)
    for (arm, mode), groups in sorted(by.items()):
        allr = [r for rs in groups for r in rs]
        multi_out = sum(len({r["out_sha"] for r in rs}) > 1 for rs in groups)
        multi_eng = sum(len({r["engine_sha"] for r in rs}) > 1 for rs in groups)
        nf_builds = sum(r["nonfinite"] > 0 for r in allr)
        nf_models = sum(any(r["nonfinite"] > 0 for r in rs) for rs in groups)
        fl = [r["flips"] for r in allr]
        lines.append(f"| {arm} {ARMS[arm]} | {mode} | {len(groups)} | {len(allr)} | {multi_out} | {multi_eng} | "
                     f"{nf_builds} | {nf_models} | {np.median(fl):.0f} / {max(fl)} | "
                     f"{all(r['rerun_identical'] for r in allr)} |")
    # per-model detail for baseline fp16 / tf32
    lines += ["", "## Baseline per model: distinct outputs across builds (flips:count)", ""]
    for mode in ("fp16", "tf32", "int8"):
        lines.append(f"### {mode}")
        for (arm, md, model), rs in sorted(g.items()):
            if arm == "A" and md == mode:
                c = defaultdict(int)
                for r in rs:
                    c[(r["flips"], r["nonfinite"])] += 1
                if len(c) > 1:
                    lines.append(f"- {model}: " + ", ".join(f"{f} flips/{nf} nonfinite x{k}" for (f, nf), k in sorted(c.items())))
        lines.append("")
    # precision of the first compute kernel in each distinct baseline fp16 engine
    if layers and layers.exists():
        lines += ["## Scaler kernel output type in baseline FP16 engines vs non-finite", "",
                  "| scaler kernel output | builds | builds with non-finite |", "|---|---|---|"]
        cnt = defaultdict(lambda: [0, 0])
        for r in recs:
            if r["arm"] != "A" or r["mode"] != "fp16":
                continue
            p = layers / f"{r['engine_sha']}.json"
            if not p.exists():
                continue
            info = json.loads(p.read_text())
            first = next((l for l in info if l.get("LayerType") not in ("Reformat", "shape_call", None)), {})
            key = f"{first.get('Name', '?')[:40]} -> {','.join(map(str, first.get('out', [])))}"
            key = "Half" if "Half" in key else ("Float" if "Float" in key else key)
            cnt[key][0] += 1
            cnt[key][1] += r["nonfinite"] > 0
        for k, (n, nf) in sorted(cnt.items()):
            lines.append(f"| {k} | {n} | {nf} |")
    out = "\n".join(lines) + "\n"
    Path(sys.argv[1]).with_name("rebuild_summary.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()

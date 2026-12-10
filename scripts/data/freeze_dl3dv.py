"""Apply the coverage filter to the DL3DV candidates and freeze manifests/dl3dv_v1.jsonl.

Coverage is the fraction of target pixels with rendered alpha > alpha_threshold (whole image, the
runbook's first-pass definition), read from each pair's meta.json. Per the proposal, targets below
min_coverage are dropped and each scene's translation is capped there: once a scene has a target
below the threshold, its targets at that translation or larger are dropped too.

Usage:
  python scripts/data/freeze_dl3dv.py --manifest manifests/dl3dv.jsonl \
      --renders outputs/exp1_dl3dv/sharp --out manifests/dl3dv_v1.jsonl

Writes <out>, <out minus .jsonl>_selection.csv (every candidate with its coverage, kept or not and
why) and <out>.stats.json (per-bin counts and coverage). dl3dv_v1 is versioned, never edited.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sharp_repair.data.binning import bin_labels
from sharp_repair.data.pairs import read_manifest, write_manifest
from sharp_repair.utils.io import load_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--renders", required=True, help="folder with <pair_id>/meta.json")
    ap.add_argument("--bins", default="configs/eval/bins.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bins = load_yaml(args.bins)
    min_cov = float(bins["coverage"]["min_coverage"])
    key = f"coverage_alpha_gt_{bins['coverage']['alpha_threshold']}"
    pairs = read_manifest(args.manifest)
    sel_in = Path(str(args.manifest).removesuffix(".jsonl") + "_selection.csv")
    with open(sel_in) as f:
        sel = {(r["scene"], r["tgt_frame"]): r for r in csv.DictReader(f)}

    by_scene = defaultdict(list)
    missing = []
    for p in pairs:
        meta = Path(args.renders) / p.pair_id / "meta.json"
        if not meta.exists():
            missing.append(p.pair_id)
            continue
        by_scene[p.scene].append((p, json.loads(meta.read_text())[key]))
    if missing:
        raise SystemExit(
            f"{len(missing)} pairs have no render yet (e.g. {missing[0]}); run SHARP first"
        )

    kept, rows = [], []
    for scene, items in by_scene.items():
        items.sort(key=lambda x: x[0].translation_m)
        failing = [p.translation_m for p, c in items if c < min_cov]
        cap = min(failing) if failing else None
        for p, c in items:
            if c < min_cov:
                reason = f"coverage {c:.3f} < {min_cov}"
            elif cap is not None and p.translation_m >= cap:
                reason = f"above scene cap {cap:.3f} m"
            else:
                reason = ""
                kept.append(p)
            row = dict(sel[(scene, p.tgt_frame)])
            row.update(
                coverage=round(c, 4),
                kept=not reason,
                drop_reason=reason,
                scene_cap_m=round(cap, 4) if cap is not None else "",
            )
            rows.append(row)

    write_manifest(kept, args.out)
    sel_out = Path(str(args.out).removesuffix(".jsonl") + "_selection.csv")
    with open(sel_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    stats = {
        "min_coverage": min_cov,
        "coverage_key": key,
        "scenes": len(by_scene),
        "scenes_with_pairs": len({p.scene for p in kept}),
        "per_bin": {},
    }
    for b in bin_labels(bins["edges"]):
        rb = [r for r in rows if r["bin"] == b]
        rk = [r for r in rb if r["kept"]]
        stats["per_bin"][b] = {
            "candidates": len(rb),
            "kept": len(rk),
            "scenes_kept": len({r["scene"] for r in rk}),
            "mean_coverage_candidates": round(float(np.mean([r["coverage"] for r in rb])), 4)
            if rb
            else None,
            "mean_coverage_kept": round(float(np.mean([r["coverage"] for r in rk])), 4)
            if rk
            else None,
        }
    Path(f"{args.out}.stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{len(kept)}/{len(rows)} pairs kept -> {args.out}; selection -> {sel_out}")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

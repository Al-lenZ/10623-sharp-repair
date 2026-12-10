"""Render a DL3DV selection CSV (from freeze_dl3dv.py) as a per-scene markdown table.

Usage: python scripts/data/selection_doc.py manifests/dl3dv_v1_selection.csv \
           --out docs/dl3dv_v1_selection.md
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from sharp_repair.data.binning import bin_labels
from sharp_repair.utils.io import load_yaml


def frame_no(name: str) -> str:
    return name.removeprefix("frame_").lstrip("0") or "0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--bins", default="configs/eval/bins.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    labels = bin_labels(load_yaml(args.bins)["edges"])
    rows = list(csv.DictReader(open(args.csv)))
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)

    def cell(rs: list[dict]) -> str:
        if not rs:
            return "—"
        out = []
        for r in sorted(rs, key=lambda r: float(r["translation_m"])):
            t = f"{frame_no(r['tgt_frame'])} ({float(r['translation_m']):.2f} m)"
            out.append(t if r["kept"] == "True" else f"~~{t}~~")
        return ", ".join(out)

    kept = sum(r["kept"] == "True" for r in rows)
    lines = [
        "# DL3DV v1: source and target frames per scene",
        "",
        f"Generated from `{Path(args.csv).name}` by `scripts/data/selection_doc.py`;",
        "do not edit by hand.",
        f"{len(by_scene)} scenes, {kept} kept pairs of {len(rows)} candidates. Frames are",
        "`frame_<number>.png` in `processed/dl3dv/<scene>/gaussian_splat/images_4_undist/`.",
        "",
        "- **Source:** the middle registered frame (index N // 2, by name).",
        "- **Targets:** per bin, the 2 frames with the highest COLMAP co-visibility with the",
        "  source (fraction of the target's sparse points the source also sees), then nearest",
        "  in sequence.",
        "- ~~Struck through~~: rendered but dropped by the coverage filter (alpha > 0.5 on",
        "  < 90% of the target) or above the scene's translation cap. `—`: no frame fell in",
        "  that bin.",
        "- Translation is in metres at SHARP's depth scale (column `scale`, see `docs/data.md`).",
        "",
        "| Scene | Source | Scale | " + " | ".join(f"{b} m" for b in labels) + " |",
        "|---|---|---|" + "---|" * len(labels),
    ]
    for scene in sorted(by_scene):
        rs = by_scene[scene]
        per_bin = [cell([r for r in rs if r["bin"] == b]) for b in labels]
        lines.append(
            f"| `{scene[:10]}` | {frame_no(rs[0]['src_frame'])} | {float(rs[0]['scale']):.3f} | "
            + " | ".join(per_bin)
            + " |"
        )
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"{len(by_scene)} scenes -> {args.out}")


if __name__ == "__main__":
    main()

"""T&T manifest whose baseline distribution matches SHARP's (paper Fig. 6, App. D).

Why: the reprojection-overlap rule admits 22348 candidates with a much wider baseline spread
(mean 1.77 m over the 512 sampled) than the paper's 152 pairs (mean 0.373 m). We could not
recover the paper's exact selection rule (a LiDAR depth-overlap test on Ignatius was not
stricter), so instead we draw from the same candidate pool with per-bin counts read off Fig. 6.

Candidate pool = build_manifest.tnt_pairs (unchanged). Within each histogram bar we sample
uniformly at random (seed 0). Counts are read by eye from the figure (sum 149 vs. the paper's 152).

Usage:
  python scripts/data/build_paperdist_manifest.py --data-root ~/sharp-data/processed/tnt \
      --out manifests/tnt_paperdist.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manifest import tnt_pairs  # noqa: E402

from sharp_repair.data.pairs import write_manifest  # noqa: E402
from sharp_repair.utils.io import load_yaml  # noqa: E402

# Fig. 6, TanksAndTemples panel: 30 bars over 0-1.7 m (width 1.7/30), left to right.
# The last two bars (1.59-1.70 m) are empty.
FIG6_WIDTH = 1.7 / 30
FIG6_COUNTS = [24, 11, 19, 20, 13, 8, 7, 8, 3, 5, 3, 5, 3, 3, 3,
               0, 2, 2, 1, 1, 1, 2, 2, 0, 1, 1, 0, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/data/tnt.yaml")
    ap.add_argument("--bins", default="configs/eval/bins.yaml")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_yaml(args.data)
    edges = load_yaml(args.bins)["edges"]
    pool, _ = tnt_pairs(cfg, Path(args.data_root).expanduser(), edges)
    t = np.array([p.translation_m for p in pool])
    bar = np.floor(t / FIG6_WIDTH).astype(int)

    rng = np.random.default_rng(args.seed)
    chosen, report = [], []
    for i, want in enumerate(FIG6_COUNTS):
        idx = np.flatnonzero(bar == i)
        take = min(want, len(idx))
        if take:
            chosen += rng.choice(idx, take, replace=False).tolist()
        report.append({"bar_m": [round(i * FIG6_WIDTH, 3), round((i + 1) * FIG6_WIDTH, 3)],
                       "paper": want, "pool": int(len(idx)), "taken": int(take)})
    pairs = [pool[i] for i in sorted(chosen)]
    write_manifest(pairs, args.out)

    tt = np.array([p.translation_m for p in pairs])
    per_scene = {}
    for p in pairs:
        per_scene[p.scene] = per_scene.get(p.scene, 0) + 1
    stats = {"pool": len(pool), "pairs": len(pairs), "mean_m": round(float(tt.mean()), 3),
             "std_m": round(float(tt.std()), 3), "per_scene": per_scene, "bars": report,
             "short": [r for r in report if r["taken"] < r["paper"]]}
    Path(f"{args.out}.stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "bars"}, indent=1))


if __name__ == "__main__":
    main()

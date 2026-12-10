"""Step 3 oracle on DL3DV triplets: color optimization with the real V2 pixels as the fill.

For each sampled triplet (one per distinct V2, stratified by bin, fixed seed): fill V2's mask
with V2's real photo, anchor to the V1 photo (midway eq. 2), optimize colors only, and score
V2 / V3 / V1 (PSNR) before optimization and at the --checks steps. V3 is held out. Regions:
the whole disocclusion mask ("msk") and only occlusion inside the source frustum ("occ",
labels == 1). Missing PLYs, masks and frames are downloaded from S3.

The fill is the raw V2 photo; the affine color match of the final oracle is not applied here.

Run from the repo root, after scripts/select_triplets.py:
  python scripts/color_opt_oracle.py --data-root ~/data/dl3dv --name dev
  python scripts/color_opt_oracle.py --lam 1 --steps 500 --checks 25,50,100,500 --name long
  python scripts/color_opt_oracle.py --n 30 --seed 1 \\
      --exclude outputs/exp4_triplets/color_opt_oracle/dev/scores.csv --name heldout
Writes <out>/<name>/{scores.csv, summary.txt, <triplet_id>/panel.jpg}.
"""

import argparse
import csv
import json
import math
import os
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sharp_repair.baseline.render import load_gaussians
from sharp_repair.data.cameras import relative_extrinsics
from sharp_repair.data.pairs import read_manifest
from sharp_repair.optimize.color_opt import ColorView, optimize_colors, render_colors
from sharp_repair.utils import paths

BUCKET = "s3://" + os.environ.get("SHARP_BUCKET", "sharp-repair-559169202307")
EXP = "exp1_dl3dv"
UNDIST = "gaussian_splat/images_4_undist"
ap = argparse.ArgumentParser()
ap.add_argument("--triplets", default="outputs/exp4_triplets/selection/dl3dv_v1_triplets.jsonl")
ap.add_argument("--data-root", default="~/data/dl3dv")
ap.add_argument("--out", default="outputs/exp4_triplets/color_opt_oracle")
ap.add_argument("--name", default="")
ap.add_argument("--n", type=int, default=21)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--exclude", default="", help="scores.csv of an earlier run: skip its scenes")
ap.add_argument("--lam", type=float, default=3.0)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--checks", default="25")
args = ap.parse_args()
TRIPLETS = Path(args.triplets)
DATA = Path(args.data_root).expanduser()
OUT = Path(args.out) / args.name
N, LAM, STEPS, LR, SEED = args.n, args.lam, args.steps, args.lr, args.seed
CHECK = {int(c) for c in args.checks.split(",")} | {STEPS}
dev = "cuda"


def fetch(key, local):
    local = Path(local)
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "cp", "--quiet", f"{BUCKET}/{key}", str(local)], check=True)
    return local


def sample_triplets():
    rows = [json.loads(line) for line in open(TRIPLETS) if line.strip()]
    if args.exclude:
        ids = {r["triplet_id"] for r in csv.DictReader(open(args.exclude))}
        skip = {r["scene"] for r in rows if r["triplet_id"] in ids}
        rows = [r for r in rows if r["scene"] not in skip]
        print(f"excluding {len(skip)} scenes from {args.exclude}; {len(rows)} triplets left")
    one_per_v2 = {}
    for r in rows:
        one_per_v2.setdefault(r["pair_v2"], r)
    by_bin = defaultdict(list)
    for r in one_per_v2.values():
        by_bin[r["bin"]].append(r)
    rng = random.Random(SEED)
    bins = sorted(by_bin)
    out = []
    for i, b in enumerate(bins):
        k = N // len(bins) + (1 if i < N % len(bins) else 0)
        out += rng.sample(sorted(by_bin[b], key=lambda r: r["triplet_id"]), k)
    return out


def load_img(scene, frame):
    key = f"processed/dl3dv/{scene}/{UNDIST}/{frame}.png"
    p = fetch(key, DATA / scene / UNDIST / f"{frame}.png")
    a = np.array(Image.open(p).convert("RGB"))
    return torch.tensor(a, dtype=torch.float32, device=dev).permute(2, 0, 1) / 255.0


def load_masks(pair_id):
    d = paths.pair_dir(EXP, paths.STAGE_MASKS, pair_id)
    m = np.array(Image.open(fetch(f"{d}/{paths.MASK_DISOCC}", d / paths.MASK_DISOCC))) > 127
    lab = np.array(Image.open(fetch(f"{d}/labels.png", d / "labels.png")))
    t = lambda b: torch.tensor(b, dtype=torch.float32, device=dev)  # noqa: E731
    return t(m), t(lab == 1)


def psnr(img, ref, m=None):
    if m is not None and m.sum() == 0:
        return float("nan")
    se = (img.clamp(0, 1) - ref) ** 2
    mse = se.mean() if m is None else (se * m).sum() / (3 * m.sum())
    return float(10 * torch.log10(1 / mse))


def to_u8(img):
    return (img.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()


FIELDS = [
    "triplet_id",
    "bin",
    "step",
    "V2_msk",
    "V2_occ",
    "V3_msk",
    "V3_occ",
    "V3_all",
    "V1_all",
    "V2_occ_px",
    "V3_occ_px",
    "V3_msk_px",
]
SCORED = FIELDS[3:9]


class Triplet:
    """Everything one triplet needs on the GPU: Gaussians, photos, masks and cameras."""

    def __init__(self, tr, man):
        self.tr = tr
        scene, v1 = tr["scene"], tr["v1_frame"]
        p2, p3 = man[tr["pair_v2"]], man[tr["pair_v3"]]
        ply_key = f"outputs/{EXP}/sharp/_sources/{scene}/{v1}.ply"
        self.g, _ = load_gaussians(fetch(ply_key, ply_key), dev)
        self.I1, self.I2, self.I3 = (
            load_img(scene, fr) for fr in (v1, tr["v2_frame"], tr["v3_frame"])
        )
        self.M2, self.O2 = load_masks(p2.pair_id)
        self.M3, self.O3 = load_masks(p3.pair_id)
        self.W, self.H = p2.W, p2.H
        self.cams = {
            "V1": (np.eye(4), p2.matrix("K_src")),
            "V2": (
                relative_extrinsics(p2.matrix("w2c_src"), p2.matrix("w2c_tgt")),
                p2.matrix("K_tgt"),
            ),
            "V3": (
                relative_extrinsics(p3.matrix("w2c_src"), p3.matrix("w2c_tgt")),
                p3.matrix("K_tgt"),
            ),
        }

    @torch.no_grad()
    def render(self, gs):
        return {
            k: render_colors(gs, gs.colors, T, K, self.W, self.H) for k, (T, K) in self.cams.items()
        }

    def score(self, step, r):
        return {
            "triplet_id": self.tr["triplet_id"],
            "bin": self.tr["bin"],
            "step": step,
            "V2_msk": psnr(r["V2"], self.I2, self.M2),
            "V2_occ": psnr(r["V2"], self.I2, self.O2),
            "V3_msk": psnr(r["V3"], self.I3, self.M3),
            "V3_occ": psnr(r["V3"], self.I3, self.O3),
            "V3_all": psnr(r["V3"], self.I3),
            "V1_all": psnr(r["V1"], self.I1),
            "V2_occ_px": int(self.O2.sum()),
            "V3_occ_px": int(self.O3.sum()),
            "V3_msk_px": int(self.M3.sum()),
        }

    def run(self, writer):
        """Optimize, write one CSV row per checkpoint, save the panel."""
        renders = {0: self.render(self.g)}
        writer.writerow(self.score(0, renders[0]))

        def on_step(step, gs):
            if step in CHECK:
                renders[step] = self.render(gs)
                writer.writerow(self.score(step, renders[step]))

        views = [
            ColorView(*self.cams["V2"], target=self.I2, mask=self.M2, name="fill"),
            ColorView(*self.cams["V1"], target=self.I1, weight=LAM, name="anchor"),
        ]
        optimize_colors(
            self.g, views, steps=STEPS, lr=LR, log_every=math.gcd(*CHECK), callback=on_step
        )
        d = OUT / self.tr["triplet_id"]
        d.mkdir(parents=True, exist_ok=True)
        rows = [
            np.concatenate([to_u8(gt), to_u8(renders[0][v]), to_u8(renders[STEPS][v])], 1)
            for v, gt in (("V2", self.I2), ("V3", self.I3))
        ]
        Image.fromarray(np.concatenate(rows, 0)).save(d / "panel.jpg", quality=90)


def summarize(seconds):
    """Per checkpoint: median PSNR change vs step 0, and how many triplets improved."""
    rows = list(csv.DictReader(open(OUT / "scores.csv")))
    base = {r["triplet_id"]: r for r in rows if r["step"] == "0"}
    lines = [
        f"{len(base)} triplets, lambda {LAM:g}, lr {LR:g}, {seconds:.0f} s total. "
        "Change in PSNR (dB) vs before:",
        "",
        f"{'step':>6}" + "".join(f"{c:>18}" for c in SCORED) + "   V1 worst",
    ]
    for s in sorted(CHECK):
        cur = [r for r in rows if r["step"] == str(s)]
        cells = ""
        for c in SCORED:
            d = np.array([float(r[c]) - float(base[r["triplet_id"]][c]) for r in cur])
            d = d[~np.isnan(d)]
            cells += f"{f'{np.median(d):+.2f} ({(d > 0).sum()}/{len(d)} up)':>18}"
        v1 = min(float(r["V1_all"]) - float(base[r["triplet_id"]]["V1_all"]) for r in cur)
        lines.append(f"{s:>6}{cells}{v1:>+11.2f}")
    lines += ["", "cells: median change (triplets that improved / triplets with that region)"]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main():
    man = {p.pair_id: p for p in read_manifest(paths.manifest_path("dl3dv_v1"))}
    triplets = sample_triplets()
    per_bin = {b: sum(r["bin"] == b for r in triplets) for b in {r["bin"] for r in triplets}}
    print(f"{len(triplets)} triplets:", dict(sorted(per_bin.items())))
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    with open(OUT / "scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for n, tr in enumerate(triplets):
            t0 = time.time()
            Triplet(tr, man).run(writer)
            f.flush()
            torch.cuda.empty_cache()
            took = time.time() - t0
            print(f"[{n + 1:2d}/{len(triplets)}] {tr['triplet_id'][-40:]}  {took:.0f}s")
    summarize(time.time() - t_all)


if __name__ == "__main__":
    main()

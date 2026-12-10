"""Condition 3 on pairs: propagate inpainted views into SHARP's Gaussians (colors only) and score
the views that were held out of the optimization.

Per source (scene), its targets are split into folds of `holdout_poses_per_scene` (default 2):
targets sorted by translation, rank r goes to fold r % n_folds, so each fold mixes bins. For each
fold, colors are optimized (optimize/color_opt.py, midway eq. 2) against the inpainted views of
the other targets (at most `supervision_poses_per_scene`, inside their masks) plus the source
photo as anchor, and the fold's targets are rendered and scored. Every target is held out once,
so every pair gets a C3 score from views that never saw it. Sample k of the inpainting is used for
all supervision views of optimization k (scored as the mean over samples, like C2).

Two rows per pair and sample, both condition colopt3d, told apart by `backbone`:
  <inpaint backbone>   (e.g. sd15_dil0) supervised by the inpainted views + anchor
  anchor_only          the same optimization without fill views: what the anchor term alone does
Scored with the rule of scripts/score_regions.py (full, disocc, occl). Compare with SHARP via
  python scripts/make_tables.py --paired outputs/exp1_dl3dv/metrics_sharp.csv \\
      <out>/metrics_colopt3d.csv

Writes in outputs/<exp>/: metrics_colopt3d.csv, folds.csv, run_meta.json,
color_opt/panels/<pair_id>.jpg (first --panels: GT | SHARP | anchor only | C3 sample 0).

Usage:
  python scripts/run_color_opt.py --exp configs/exp/exp4_color_opt.yaml --data-root ~/data/dl3dv
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import score, to_tensor  # noqa: E402
from run_sharp import IMAGE_PATTERNS, image_path  # noqa: E402

from sharp_repair.baseline.render import load_gaussians  # noqa: E402
from sharp_repair.data.cameras import relative_extrinsics  # noqa: E402
from sharp_repair.data.pairs import read_manifest  # noqa: E402
from sharp_repair.eval import aggregate, masked, regions  # noqa: E402
from sharp_repair.optimize.color_opt import ColorView, optimize_colors, render_colors  # noqa: E402
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402

MASK_REGIONS = ("disocc", "occl")


def resize(x: torch.Tensor, hw: tuple[int, int], mode: str) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(hw):
        return x
    kw = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(x, size=hw, mode=mode, **kw)


def to_u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()


def folds_for(pairs: list, holdout: int) -> list[list]:
    """Targets sorted by translation; rank r -> fold r % n_folds."""
    ps = sorted(pairs, key=lambda p: (p.translation_m, p.pair_id))
    n = max(1, math.ceil(len(ps) / holdout))
    return [[p for r, p in enumerate(ps) if r % n == f] for f in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--exp", default="configs/exp/exp4_color_opt.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--data-root", default="~/data/dl3dv")
    ap.add_argument("--sharp-dir", default="outputs/exp1_dl3dv/sharp")
    ap.add_argument("--masks-dir", default="outputs/exp1_dl3dv/masks")
    ap.add_argument("--inpaint-dir", default="outputs/exp2_inpaint_2d/inpaint_sd15_dil0")
    ap.add_argument("--backbone", default="sd15_dil0", help="name of the inpainting backbone")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--out-dir", default=None, help="default outputs/<exp name>")
    ap.add_argument("--metrics", default="configs/eval/metrics.yaml")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N sources")
    ap.add_argument("--panels", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_yaml(args.exp)
    ocfg = cfg["optimize"]
    steps, lr, lam = int(ocfg["steps"]), float(ocfg["lr"]), float(ocfg["anchor_weight"])
    n_sup, n_hold = int(ocfg["supervision_poses_per_scene"]), int(ocfg["holdout_poses_per_scene"])
    mcfg = load_yaml(args.metrics)
    rule = regions.PatchRule.from_config(mcfg)
    thresh = float(mcfg["uncovered_alpha"])
    dev = torch.device(args.device)
    data_root = Path(args.data_root).expanduser()
    sharp_dir, masks_dir = Path(args.sharp_dir), Path(args.masks_dir)
    inpaint_dir = Path(args.inpaint_dir)
    out = Path(args.out_dir or f"outputs/{cfg['name']}")
    (out / "color_opt" / "panels").mkdir(parents=True, exist_ok=True)

    pairs = read_manifest(args.manifest or cfg["manifest"])
    pairs = [p for p in pairs if (inpaint_dir / p.pair_id / "meta.json").exists()]
    by_src: dict[tuple[str, str], list] = defaultdict(list)
    for p in pairs:
        by_src[(p.scene, p.src_frame)].append(p)
    srcs = sorted(by_src)
    if args.scenes:
        srcs = [s for s in srcs if s[0] in set(args.scenes)]
    if args.limit:
        srcs = srcs[: args.limit]
    n_pairs = sum(len(by_src[s]) for s in srcs)
    print(
        f"{n_pairs} pairs, {len(srcs)} sources; {steps} steps, lr {lr}, lambda {lam}, "
        f"holdout {n_hold}, supervision <= {n_sup}, K={args.samples}"
    )

    def gt_img(scene: str, frame: str) -> torch.Tensor:
        return to_tensor(
            read_rgb(image_path(data_root, IMAGE_PATTERNS["dl3dv"], scene, frame)), dev
        )

    def cam(p):
        return relative_extrinsics(p.matrix("w2c_src"), p.matrix("w2c_tgt")), p.matrix("K_tgt")

    rows, fold_rows, n_panels, t0, done = [], [], 0, time.time(), 0
    for si, (scene, src) in enumerate(srcs, 1):
        ps = by_src[(scene, src)]
        g0, _ = load_gaussians(sharp_dir / "_sources" / scene / f"{src}.ply", dev)
        I1, K1 = gt_img(scene, src)[0], ps[0].matrix("K_src")
        W, H = ps[0].W, ps[0].H
        for fi, held in enumerate(folds_for(ps, n_hold)):
            held_ids = {p.pair_id for p in held}
            sup = [p for p in ps if p.pair_id not in held_ids]
            sup = sorted(sup, key=lambda p: (p.translation_m, p.pair_id))[:n_sup]
            fold_rows += [
                dict(scene=scene, src=src, fold=fi, pair_id=p.pair_id, role="held_out")
                for p in held
            ]
            fold_rows += [
                dict(scene=scene, src=src, fold=fi, pair_id=p.pair_id, role="supervision")
                for p in sup
            ]
            sup_views = []
            for p in sup:
                T, K = cam(p)
                m = np.asarray(Image.open(masks_dir / p.pair_id / paths.MASK_DISOCC)) > 127
                sup_views.append((T, K, torch.from_numpy(m).float().to(dev), p.pair_id))

            runs = [("anchor_only", 0)] + [(args.backbone, k) for k in range(args.samples)]
            renders = defaultdict(dict)
            for bb, k in runs:
                views = [ColorView(np.eye(4), K1, target=I1, weight=lam, name="anchor")]
                if bb != "anchor_only":
                    for T, K, M, pid in sup_views:
                        f = read_rgb(inpaint_dir / pid / paths.inpaint_sample(k))
                        tgt = torch.from_numpy(f).float().permute(2, 0, 1).to(dev) / 255
                        views.insert(0, ColorView(T, K, target=tgt, mask=M, name=pid))
                gs, _ = optimize_colors(g0, views, steps=steps, lr=lr, log_every=steps)
                with torch.no_grad():
                    for p in held:
                        T, K = cam(p)
                        gt = gt_img(scene, p.tgt_frame)
                        hw = tuple(gt.shape[-2:])
                        pred = render_colors(gs, gs.colors, T, K, W, H)[None]
                        pred = resize(pred, hw, "bilinear").clamp(0, 1)
                        renders[p.pair_id][bb, k] = pred
                        a = np.load(sharp_dir / p.pair_id / paths.ALPHA).astype(np.float32)
                        alpha = resize(torch.from_numpy(a)[None, None].to(dev), hw, "nearest")
                        lab = np.asarray(Image.open(masks_dir / p.pair_id / "labels.png"))
                        lab = resize(
                            torch.from_numpy(lab)[None, None].float().to(dev), hw, "nearest"
                        )
                        lab = lab[0, 0].round().byte().cpu().numpy()
                        filled = masked.fill_uncovered(pred, gt, alpha, thresh).clamp(0, 1)
                        base = dict(
                            pair_id=p.pair_id,
                            dataset=p.dataset,
                            scene=scene,
                            bin=p.bin,
                            translation_m=p.translation_m,
                            condition="colopt3d",
                            backbone=bb,
                            sample=k,
                            coverage=float((alpha > 0.5).float().mean()),
                        )
                        rows.append(aggregate.MetricRow(**base, region="full", **score(filled, gt)))
                        for r in MASK_REGIONS:
                            m = regions.region_mask(lab, r)
                            if not m.any():
                                continue
                            mt = torch.from_numpy(m)[None, None].to(dev)
                            sc, _, _ = regions.score_region(filled, gt, mt, rule)
                            rows.append(aggregate.MetricRow(**base, region=r, **sc))
                del gs
            for p in held:
                if n_panels >= args.panels:
                    break
                gt = gt_img(scene, p.tgt_frame)[0]
                sharp = torch.from_numpy(read_rgb(sharp_dir / p.pair_id / paths.RENDER))
                tiles = [
                    to_u8(gt),
                    sharp.numpy(),
                    to_u8(renders[p.pair_id]["anchor_only", 0][0]),
                    to_u8(renders[p.pair_id][args.backbone, 0][0]),
                ]
                if all(t.shape == tiles[0].shape for t in tiles):
                    Image.fromarray(np.concatenate(tiles, 1)).save(
                        out / "color_opt" / "panels" / f"{p.pair_id}.jpg", quality=88
                    )
                    n_panels += 1
            done += len(held)
            torch.cuda.empty_cache()
        el = time.time() - t0
        print(
            f"[{si}/{len(srcs)}] {done}/{n_pairs} pairs, {el / 60:.1f} min, "
            f"ETA {el / done * (n_pairs - done) / 60:.0f} min",
            flush=True,
        )
        pd.DataFrame([asdict(r) for r in rows]).to_csv(out / "metrics_colopt3d.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(out / "folds.csv", index=False)

    (out / "run_meta.json").write_text(
        json.dumps(
            dict(
                exp=cfg["name"],
                pairs=n_pairs,
                sources=len(srcs),
                steps=steps,
                lr=lr,
                anchor_weight=lam,
                holdout=n_hold,
                supervision=n_sup,
                samples=args.samples,
                backbone=args.backbone,
                inpaint_dir=str(inpaint_dir),
                wall_s=round(time.time() - t0, 1),
            ),
            indent=1,
        )
    )
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()

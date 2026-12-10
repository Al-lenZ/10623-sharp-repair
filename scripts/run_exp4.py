"""Experiment 4: fill V2's disocclusion mask, optimize colors (Step 3), score the held-out V3.

Conditions differ only in the fill of V2's mask (midway Section 4):
  sharp   reference: SHARP's Gaussians unchanged (no optimization)
  floor   no fill: the same optimization with the anchor term only
  telea   OpenCV Telea inpainting of the SHARP render
  ours    our inpainting of V2 (the exp2 run, --inpaint-dir), one optimization per sample
  oracle  the real V2 photo, affine colour-matched to the render outside the mask
  second_view  SHARP on the V2 photo, scale-aligned, replaces the Gaussians in V2's mask, minus
          added Gaussians in front of V1's observed surface (optimize/second_view.py); then the
          oracle's fill and optimization, so second_view vs oracle differs only in geometry
  second_view_raw  the same swap without that filter
Every condition but sharp runs the same optimization (optimize/color_opt.py, midway eq. 2): V2's
fill inside its mask (none for floor) plus the V1 photo as anchor with weight lambda. The anchor
alone changes colors everywhere (V1 PSNR ~29 -> ~37 dB), so floor, not sharp, is the baseline the
fills are compared with; steps / lr / lambda from the
exp config. Gaussians are optimized once per (V2, condition, sample) and rendered at each V3 of
that V2.

V3 is scored with the rule of scripts/score_regions.py (uncovered pixels from GT; full view, and
LPIPS map / patch metrics in disocc = labels 1+2 and occl = label 1). Also logged: PSNR in V2's
mask (how well the fill was absorbed) and V1 PSNR (the anchor must not get worse).

Writes in --out:
  metrics.csv    one row per triplet x condition x sample x region
  fit.csv        per (V2, condition, sample): V2 mask PSNR before/after, V1 PSNR before/after
  panels/        first --panels V3s: GT | sharp | floor | telea | ours | oracle (sample 0)
  panels_v2/     second_view only, first --panels V2s: V1 render | swapped (filtered), before
                 Step 3 | photo
  run_meta.json

Usage (repo root, on the GPU instance):
  python scripts/run_exp4.py --exp configs/exp/exp4_color_opt.yaml --data-root ~/data/dl3dv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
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
from sharp_repair.data.triplets import best_per_v3, read_triplets  # noqa: E402
from sharp_repair.eval import masked, regions  # noqa: E402
from sharp_repair.masking.attribution import mask_weights, tag_by_mass  # noqa: E402
from sharp_repair.optimize.color_opt import ColorView, optimize_colors, render_colors  # noqa: E402
from sharp_repair.optimize.fills import oracle_fill, telea_fill  # noqa: E402
from sharp_repair.optimize.second_view import (  # noqa: E402
    depth_scale,
    in_front_of_view,
    subset,
    swap_in,
    v2_to_v1_transform,
)
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402

MASK_REGIONS = ("disocc", "occl")


def resize(x: torch.Tensor, hw: tuple[int, int], mode: str) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(hw):
        return x
    kw = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(x, size=hw, mode=mode, **kw)


def f32(img_u8: np.ndarray) -> np.ndarray:
    return img_u8.astype(np.float32) / 255


def chw(img: np.ndarray, dev) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).float().permute(2, 0, 1).to(dev)


def to_u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()


def psnr(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor | None = None) -> float:
    se = (a.clamp(0, 1) - b) ** 2
    if m is not None:
        if m.sum() == 0:
            return float("nan")
        return float(10 * torch.log10(1 / ((se * m).sum() / (3 * m.sum()))))
    return float(10 * torch.log10(1 / se.mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--exp", default="configs/exp/exp4_color_opt.yaml")
    ap.add_argument("--triplets", default="outputs/exp4_triplets/selection/dl3dv_v1_triplets.jsonl")
    ap.add_argument("--per-v3", choices=("all", "best"), default="best")
    ap.add_argument("--data-root", default="~/data/dl3dv")
    ap.add_argument("--sharp-dir", default="outputs/exp1_dl3dv/sharp")
    ap.add_argument("--masks-dir", default="outputs/exp1_dl3dv/masks")
    ap.add_argument("--inpaint-dir", default="outputs/exp2_inpaint_2d/inpaint_sd15_dil0")
    ap.add_argument("--samples", type=int, default=2, help="inpainting samples used for 'ours'")
    ap.add_argument("--conditions", default="sharp,floor,telea,ours,oracle")
    ap.add_argument("--out", default="outputs/exp4_triplets/color_opt")
    ap.add_argument("--metrics", default="configs/eval/metrics.yaml")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N scenes")
    ap.add_argument("--panels", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--ckpt", default=None, help="SHARP checkpoint (second_view; run_sharp default)"
    )
    ap.add_argument("--triplets-cfg", default="configs/eval/triplets.yaml", help="tag_mass")
    args = ap.parse_args()

    cfg = load_yaml(args.exp)
    ocfg = cfg["optimize"]
    steps, lr, lam = int(ocfg["steps"]), float(ocfg["lr"]), float(ocfg["anchor_weight"])
    mcfg = load_yaml(args.metrics)
    rule = regions.PatchRule.from_config(mcfg)
    thresh = float(mcfg["uncovered_alpha"])
    conds = args.conditions.split(",")
    dev = torch.device(args.device)
    data_root = Path(args.data_root).expanduser()
    sharp_dir, masks_dir = Path(args.sharp_dir), Path(args.masks_dir)
    inpaint_dir = Path(args.inpaint_dir)
    out = Path(args.out)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    predictor = None
    sv_conds = [c for c in conds if c.startswith("second_view")]
    if sv_conds:
        from run_sharp import DEFAULT_CKPT, load_predictor
        from sharp.cli.predict import predict_image
        from sharp.utils.gaussians import apply_transform

        from sharp_repair.baseline.render import render as render_np

        predictor = load_predictor(args.ckpt or DEFAULT_CKPT, dev)
        tag_mass = float(load_yaml(args.triplets_cfg)["tag_mass"])
        (out / "panels_v2").mkdir(exist_ok=True)
        n_panels_v2, sv_failures = 0, []

    man = {p.pair_id: p for p in read_manifest(cfg["manifest"])}
    trips = read_triplets(args.triplets)
    if args.per_v3 == "best":
        trips = best_per_v3(trips)
    by_scene: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for t in trips:
        by_scene[t.scene][t.pair_v2].append(t)
    scenes = sorted(by_scene)
    if args.scenes:
        scenes = [s for s in scenes if s in set(args.scenes)]
    if args.limit:
        scenes = scenes[: args.limit]
    n_trip = sum(len(v) for s in scenes for v in by_scene[s].values())
    n_v2 = sum(len(by_scene[s]) for s in scenes)
    print(f"{n_trip} triplets ({args.per_v3}), {n_v2} V2 views, {len(scenes)} scenes; {conds}")
    print(f"optimize: {steps} steps, lr {lr}, lambda {lam}")

    def gt_img(scene: str, frame: str) -> torch.Tensor:
        p = image_path(data_root, IMAGE_PATTERNS["dl3dv"], scene, frame)
        return to_tensor(read_rgb(p), dev)  # (1, 3, H, W)

    def cam(pair):
        return relative_extrinsics(pair.matrix("w2c_src"), pair.matrix("w2c_tgt")), pair.matrix(
            "K_tgt"
        )

    rows, fit_rows, n_panels, t0, done = [], [], 0, time.time(), 0
    for si, scene in enumerate(scenes, 1):
        v2s = by_scene[scene]
        any_t = next(iter(v2s.values()))[0]
        ply = sharp_dir / "_sources" / scene / f"{any_t.v1_frame}.ply"
        g0, _ = load_gaussians(ply, dev)
        p_any = man[any_t.pair_v2]
        I1 = gt_img(scene, any_t.v1_frame)[0]
        K1 = p_any.matrix("K_src")
        W, H = p_any.W, p_any.H

        if predictor is not None:  # V1's own render, for the second_view filter
            _, a1_src, d1_src = render_np(g0, np.eye(4), K1, W, H)

        # V3 data, shared by every V2 of the scene
        v3 = {}
        for ts in v2s.values():
            for t in ts:
                if t.pair_v3 in v3:
                    continue
                p3 = man[t.pair_v3]
                gt = gt_img(scene, t.v3_frame)
                hw = tuple(gt.shape[-2:])
                alpha = np.load(sharp_dir / t.pair_v3 / paths.ALPHA).astype(np.float32)
                alpha = resize(torch.from_numpy(alpha)[None, None].to(dev), hw, "nearest")
                labels = np.asarray(Image.open(masks_dir / t.pair_v3 / "labels.png"))
                lab_t = resize(torch.from_numpy(labels)[None, None].float().to(dev), hw, "nearest")
                labels = lab_t[0, 0].round().byte().cpu().numpy()
                masks_np = {r: regions.region_mask(labels, r) for r in MASK_REGIONS}
                v3[t.pair_v3] = dict(
                    cam=cam(p3),
                    gt=gt,
                    alpha=alpha,
                    masks={
                        r: torch.from_numpy(m)[None, None].to(dev)
                        for r, m in masks_np.items()
                        if m.any()
                    },
                )

        for pair_v2, ts in v2s.items():
            p2 = man[pair_v2]
            T2, K2 = cam(p2)
            render2 = f32(read_rgb(sharp_dir / pair_v2 / paths.RENDER))
            mask2 = np.asarray(Image.open(masks_dir / pair_v2 / paths.MASK_DISOCC)) > 127
            alpha2 = np.load(sharp_dir / pair_v2 / paths.ALPHA) > 0.5
            I2 = gt_img(scene, ts[0].v2_frame)[0]
            M2 = torch.from_numpy(mask2).float().to(dev)

            g_swap, sv_info = {}, {}
            if sv_conds:
                try:
                    photo2 = to_u8(I2)
                    if photo2.shape[:2] != (H, W):
                        raise ValueError(f"GT {photo2.shape[:2]} vs render {(H, W)}")
                    t_sv = time.time()
                    g2 = predict_image(predictor, photo2, float(K2[0, 0]), dev)
                    _, a2, d2 = render_np(g2, np.eye(4), K2, W, H)
                    d1 = np.load(sharp_dir / pair_v2 / paths.DEPTH)
                    a1 = np.load(sharp_dir / pair_v2 / paths.ALPHA).astype(np.float32)
                    sf = depth_scale(d1, a1, d2, a2, exclude=mask2)
                    w1, _ = mask_weights(g0, T2, K2, W, H, mask2)
                    w2, _ = mask_weights(g2, np.eye(4), K2, W, H, mask2)
                    drop1, take2 = tag_by_mass(w1, tag_mass), tag_by_mass(w2, tag_mass)
                    A = torch.as_tensor(v2_to_v1_transform(T2, sf.scale), dtype=torch.float32)
                    g2_v1 = apply_transform(subset(g2, take2), A.to(dev))
                    front = in_front_of_view(
                        g2_v1.mean_vectors[0].cpu().numpy(), K1, a1_src, d1_src
                    )
                    g_swap["second_view_raw"] = swap_in(g0, drop1, g2_v1)
                    keep = torch.from_numpy(~front).to(dev)
                    g_swap["second_view"] = swap_in(g0, drop1, subset(g2_v1, keep))
                    del g2, g2_v1
                    sv_info = dict(
                        sv_scale=round(sf.scale, 5),
                        sv_scale_px=sf.n_px,
                        sv_scale_iqr=round(sf.iqr, 4),
                        sv_dropped=int(drop1.sum()),
                        sv_added=int(take2.sum()),
                        sv_added_in_front_of_v1=int(front.sum()),
                        sv_s=round(time.time() - t_sv, 2),
                    )
                    with torch.no_grad():
                        r_old = render_colors(g0, g0.colors, T2, K2, W, H)
                        for c, g in g_swap.items():
                            r_new = render_colors(g, g.colors, T2, K2, W, H)
                            r_v1 = render_colors(g, g.colors, np.eye(4), K1, W, H)
                            sv_info[f"{c}|v2_psnr_mask_before"] = psnr(r_new, I2, M2)
                            sv_info[f"{c}|v1_psnr_before"] = psnr(r_v1, I1)
                            if c == "second_view":
                                r_panel = r_new
                    if n_panels_v2 < args.panels:
                        tiles = [to_u8(r_old), to_u8(r_panel), photo2]
                        Image.fromarray(np.concatenate(tiles, 1)).save(
                            out / "panels_v2" / f"{pair_v2}.jpg", quality=88
                        )
                        n_panels_v2 += 1
                except Exception as e:  # keep going; the condition is missing for this V2
                    sv_failures.append(dict(pair_v2=pair_v2, error=repr(e)))
                    print(f"!! second_view {pair_v2}: {e!r}", flush=True)
                    g_swap = {}

            fills: list[tuple[str, int, np.ndarray | None, dict]] = []
            for c in conds:
                if c in ("sharp", "floor"):
                    fills.append((c, 0, None, {}))
                elif c == "telea":
                    fills.append((c, 0, telea_fill(render2, mask2), {}))
                elif c == "ours":
                    for k in range(args.samples):
                        f = f32(read_rgb(inpaint_dir / pair_v2 / paths.inpaint_sample(k)))
                        fills.append((c, k, f, {}))
                elif c in sv_conds and c not in g_swap:
                    continue
                elif c == "oracle" or c in sv_conds:
                    photo = to_u8(I2) if I2.shape[-2:] == (H, W) else None
                    if photo is None:
                        raise ValueError(f"{pair_v2}: GT {tuple(I2.shape[-2:])} vs render {(H, W)}")
                    f, info = oracle_fill(f32(photo), render2, mask2, alpha2)
                    fills.append((c, 0, f, info))
                else:
                    raise ValueError(c)

            renders_v3 = defaultdict(dict)
            for cond, k, fill, info in fills:
                fit = {}
                g_start = g_swap.get(cond, g0)
                if cond in g_swap:
                    fit = {k: v for k, v in sv_info.items() if "|" not in k}
                    fit |= {
                        "sv_" + k.split("|")[1]: v
                        for k, v in sv_info.items()
                        if k.startswith(cond + "|")
                    }
                if cond == "sharp":
                    gs = g0
                else:
                    views = [ColorView(np.eye(4), K1, target=I1, weight=lam, name="anchor")]
                    if fill is not None:
                        target = chw(fill, dev)
                        views.insert(0, ColorView(T2, K2, target=target, mask=M2, name="fill"))
                        fit["fill_psnr_in_mask"] = psnr(target, I2, M2)
                    gs, _ = optimize_colors(g_start, views, steps=steps, lr=lr, log_every=steps)
                with torch.no_grad():
                    r2 = render_colors(gs, gs.colors, T2, K2, W, H)
                    r1 = render_colors(gs, gs.colors, np.eye(4), K1, W, H)
                    fit_rows.append(
                        dict(
                            pair_v2=pair_v2,
                            scene=scene,
                            condition=cond,
                            sample=k,
                            v2_psnr_mask=psnr(r2, I2, M2),
                            v1_psnr=psnr(r1, I1),
                            **fit,
                            **{f"oracle_{a}": v for a, v in info.items()},
                        )
                    )
                    for t in ts:
                        d = v3[t.pair_v3]
                        T3, K3 = d["cam"]
                        r3 = render_colors(gs, gs.colors, T3, K3, W, H)[None]
                        r3 = resize(r3, tuple(d["gt"].shape[-2:]), "bilinear").clamp(0, 1)
                        renders_v3[t.pair_v3][(cond, k)] = r3
                        filled = masked.fill_uncovered(r3, d["gt"], d["alpha"], thresh).clamp(0, 1)
                        base = dict(
                            triplet_id=t.triplet_id,
                            scene=scene,
                            bin=t.bin,
                            pair_v2=pair_v2,
                            pair_v3=t.pair_v3,
                            condition=cond,
                            sample=k,
                        )
                        rows.append(dict(base, region="full", **score(filled, d["gt"])))
                        for r, m in d["masks"].items():
                            sc, _, _ = regions.score_region(filled, d["gt"], m, rule)
                            rows.append(dict(base, region=r, **sc))
                del gs
            del g_swap
            for t in ts:
                if n_panels >= args.panels:
                    break
                d, rv = v3[t.pair_v3], renders_v3[t.pair_v3]
                tiles = [to_u8(d["gt"][0])] + [to_u8(rv[key][0]) for key in rv if key[1] == 0]
                Image.fromarray(np.concatenate(tiles, 1)).save(
                    out / "panels" / f"{t.triplet_id}.jpg", quality=88
                )
                n_panels += 1
            done += len(ts)
            torch.cuda.empty_cache()
        el = time.time() - t0
        print(
            f"[{si}/{len(scenes)}] {done}/{n_trip} triplets, {el / 60:.1f} min, "
            f"ETA {el / done * (n_trip - done) / 60:.0f} min",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(fit_rows).to_csv(out / "fit.csv", index=False)

    (out / "run_meta.json").write_text(
        json.dumps(
            dict(
                exp=cfg["name"],
                per_v3=args.per_v3,
                triplets=n_trip,
                v2_views=n_v2,
                scenes=len(scenes),
                conditions=conds,
                samples=args.samples,
                steps=steps,
                lr=lr,
                anchor_weight=lam,
                inpaint_dir=str(inpaint_dir),
                second_view_failures=sv_failures if predictor is not None else None,
                second_view_filter_tol=0.1 if predictor is not None else None,
                wall_s=round(time.time() - t0, 1),
            ),
            indent=1,
        )
    )
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()

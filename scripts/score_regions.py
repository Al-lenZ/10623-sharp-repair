"""Score one condition on the full view and the disoccluded regions (eval/regions.py).

Reads GT from --data-root, alpha.npy from --sharp-dir (uncovered pixels, alpha < uncovered_alpha,
get GT copied in for every condition), labels.png from --masks-dir, and the condition's images
<pred-dir>/<pair_id>/<file>: render.png for sharp/colopt3d, inpaint_<k>.png for inpaint2d.
Writes in --out-dir, with tag = <condition>[_<backbone>]:
  metrics_<tag>.csv    MetricRow per pair x region (full, disocc, occl) x sample
  kid_<tag>.csv        KID of the region patches vs GT patches, per bin (+ all) x region x sample
  diversity_<tag>.csv  with K > 1: per pair x region, mean pairwise LPIPS and pixel variance
  summary_<tag>.md     per-bin means

Usage:
  python scripts/score_regions.py --manifest manifests/dl3dv_v1.jsonl --data-root ~/data/dl3dv \\
      --sharp-dir outputs/exp1_dl3dv/sharp --masks-dir outputs/exp1_dl3dv/masks \\
      --condition inpaint2d --backbone sd15_dil0 --pred-dir outputs/exp2_inpaint_2d/inpaint_sd15_dil0 \\
      --out-dir outputs/exp2_inpaint_2d [--samples 2] [--limit 20]
"""

from __future__ import annotations

import argparse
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
from run_sharp import IMAGE_PATTERNS, choose_pairs, image_path  # noqa: E402

from sharp_repair.eval import aggregate, diversity, masked, regions  # noqa: E402
from sharp_repair.eval.kid import inception_features, kid  # noqa: E402
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402

PRED_FILE = {"sharp": paths.RENDER, "colopt3d": paths.RENDER, "inpaint2d": "inpaint_{k}.png"}
MASK_REGIONS = ("disocc", "occl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--sharp-dir", required=True, help="alpha.npy per pair")
    ap.add_argument("--masks-dir", required=True, help="labels.png per pair")
    ap.add_argument("--condition", required=True, choices=aggregate.CONDITIONS)
    ap.add_argument("--pred-dir", default=None, help="default: --sharp-dir for sharp")
    ap.add_argument("--backbone", default="")
    ap.add_argument("--samples", type=int, default=None, help="K; default 2 if inpaint2d else 1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--metrics", default="configs/eval/metrics.yaml")
    ap.add_argument("--nr-iqa", default=None, help="override metrics.yaml nr_iqa")
    ap.add_argument("--no-kid", action="store_true")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--image-pattern", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_yaml(args.metrics)
    rule = regions.PatchRule.from_config(cfg)
    thresh = float(cfg["uncovered_alpha"])
    nr_name = args.nr_iqa or cfg.get("nr_iqa")
    device = torch.device(args.device)
    nr_fn = None
    if nr_name:
        from sharp_repair.eval.nr_iqa import scorer

        nr_fn = scorer(nr_name, device)
    k_samples = args.samples or (2 if args.condition == "inpaint2d" else 1)
    pred_dir = Path(args.pred_dir or args.sharp_dir)
    sharp_dir, masks_dir = Path(args.sharp_dir), Path(args.masks_dir)
    data_root = Path(args.data_root).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.condition + (f"_{args.backbone}" if args.backbone else "")
    pattern_file = PRED_FILE[args.condition]

    pairs = choose_pairs(read_pairs(args.manifest, pred_dir, pattern_file), args.scenes, args.limit)
    rows, div_rows = [], []
    feats_gt: dict = defaultdict(list)
    feats_pred: dict = defaultdict(list)
    t0 = time.time()
    for i, p in enumerate(pairs, 1):
        pattern = args.image_pattern or IMAGE_PATTERNS[p.dataset]
        gt = to_tensor(read_rgb(image_path(data_root, pattern, p.scene, p.tgt_frame)), device)
        H, W = gt.shape[-2:]
        alpha = torch.from_numpy(np.load(sharp_dir / p.pair_id / paths.ALPHA).astype(np.float32))
        alpha = resize(alpha[None, None].to(device), (H, W), "nearest")
        labels = np.asarray(Image.open(masks_dir / p.pair_id / "labels.png"))
        labels = resize(torch.from_numpy(labels)[None, None].float().to(device), (H, W), "nearest")
        labels = labels[0, 0].round().byte().cpu().numpy()
        coverage = float((alpha > 0.5).float().mean())
        base = dict(
            pair_id=p.pair_id,
            dataset=p.dataset,
            scene=p.scene,
            bin=p.bin,
            translation_m=p.translation_m,
            condition=args.condition,
            backbone=args.backbone,
            coverage=coverage,
        )
        masks = {r: regions.region_mask(labels, r) for r in MASK_REGIONS}
        masks_t = {r: torch.from_numpy(m)[None, None].to(device) for r, m in masks.items()}
        filled_all = []
        for k in range(k_samples):
            f = pred_dir / p.pair_id / pattern_file.format(k=k)
            pred = resize(to_tensor(read_rgb(f), device), (H, W), "bilinear")
            filled = masked.fill_uncovered(pred, gt, alpha, thresh).clamp(0, 1)
            filled_all.append(filled)
            rows.append(aggregate.MetricRow(**base, region="full", sample=k, **score(filled, gt)))
            for r in MASK_REGIONS:
                if not masks[r].any():
                    continue
                sc, pc, pg = regions.score_region(filled, gt, masks_t[r], rule, nr_fn)
                rows.append(aggregate.MetricRow(**base, region=r, sample=k, **sc))
                if not args.no_kid and len(pc):
                    feats_pred[(p.bin, r, k)].append(inception_features(pc))
                    if k == 0:
                        feats_gt[(p.bin, r)].append(inception_features(pg))
        if k_samples > 1:
            stack = torch.cat(filled_all)
            for r in MASK_REGIONS:
                if masks[r].any():
                    div_rows.append(
                        dict(
                            pair_id=p.pair_id,
                            scene=p.scene,
                            bin=p.bin,
                            translation_m=p.translation_m,
                            backbone=args.backbone,
                            region=r,
                            k=k_samples,
                            pairwise_lpips_alex=diversity.mean_pairwise_lpips(
                                stack, masks_t[r]
                            ).item(),
                            pixel_variance=diversity.pixel_variance(stack, masks_t[r]).item(),
                        )
                    )
        if i % 25 == 0 or i == len(pairs):
            per = (time.time() - t0) / i
            eta = per * (len(pairs) - i) / 60
            print(f"[{i}/{len(pairs)}] {per:.2f}s/pair, ETA {eta:.0f} min", flush=True)

    csv = out_dir / f"metrics_{tag}.csv"
    csv.unlink(missing_ok=True)
    aggregate.append_rows(rows, csv)
    if div_rows:
        pd.DataFrame(div_rows).to_csv(out_dir / f"diversity_{tag}.csv", index=False)
    if feats_pred:
        kid_table(feats_pred, feats_gt, cfg, args).to_csv(out_dir / f"kid_{tag}.csv", index=False)
    md = summary(csv, out_dir, tag)
    (out_dir / f"summary_{tag}.md").write_text(md)
    print(md)


def read_pairs(manifest: str, pred_dir: Path, pattern_file: str):
    from sharp_repair.data.pairs import read_manifest

    pairs = read_manifest(manifest)
    have = [p for p in pairs if (pred_dir / p.pair_id / pattern_file.format(k=0)).exists()]
    if len(have) < len(pairs):
        print(f"!! {len(pairs) - len(have)} pairs have no prediction in {pred_dir}; skipped")
    return have


def resize(x: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
    if x.shape[-2:] == size:
        return x
    kw = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(x, size=size, mode=mode, **kw)


def kid_table(feats_pred: dict, feats_gt: dict, cfg: dict, args) -> pd.DataFrame:
    kc = cfg.get("kid", {})
    n, subsets = int(kc.get("subset_size", 1000)), int(kc.get("subsets", 100))
    out = []
    keys = sorted(feats_pred, key=str)
    for b, r, k in keys + [("all", r, k) for r, k in sorted({(r, k) for _, r, k in keys})]:
        if b == "all":
            fake = torch.cat(
                [torch.cat(v) for (_, rr, kk), v in feats_pred.items() if (rr, kk) == (r, k)]
            )
            real = torch.cat([torch.cat(v) for (_, rr), v in feats_gt.items() if rr == r])
        else:
            fake, real = torch.cat(feats_pred[(b, r, k)]), torch.cat(feats_gt[(b, r)])
        m, s, used = kid(fake, real, n, subsets)
        out.append(
            dict(
                condition=args.condition,
                backbone=args.backbone,
                region=r,
                bin=b,
                sample=k,
                n_fake=len(fake),
                n_real=len(real),
                subset_size=used,
                kid=m,
                kid_std=s,
            )
        )
    return pd.DataFrame(out)


def summary(csv: Path, out_dir: Path, tag: str) -> str:
    t = aggregate.per_bin_table([csv])
    cols = [
        "region",
        "bin",
        "pairs",
        "mask_frac",
        "n_patches",
        "lpips_alex",
        "lpips_vgg",
        "dists",
        "psnr",
        "ssim",
        "nr_iqa",
        "lpips_alex_comp",
        "dists_comp",
    ]
    t = t[[c for c in cols if c in t]]
    lines = [f"### {tag}", "", "| " + " | ".join(t.columns) + " |", "|---" * len(t.columns) + "|"]
    for _, r in t.iterrows():
        cells = []
        for c in t.columns:
            v = r[c]
            if isinstance(v, str):
                cells.append(v)
            elif pd.isna(v):
                cells.append("—")
            elif c == "pairs":
                cells.append(str(int(v)))
            else:
                cells.append(f"{v:.2f}" if c in ("psnr", "n_patches") else f"{v:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    kid_csv = out_dir / f"kid_{tag}.csv"
    if kid_csv.exists():
        k = pd.read_csv(kid_csv).groupby(["bin", "region"])["kid"].mean().unstack(1) * 1e3
        lines += [
            "",
            "KID x 1e3 (mean over samples):",
            "",
            "| bin | " + " | ".join(k.columns) + " |",
            "|---" * (len(k.columns) + 1) + "|",
        ]
        lines += [f"| {b} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for b, r in k.iterrows()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

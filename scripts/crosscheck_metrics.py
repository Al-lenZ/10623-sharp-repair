"""Independent metric code (Bo) used to cross-check scripts/evaluate.py on T&T.

For each pair: load GT, Allen's render.png and alpha.npy, score two variants
(all pixels / uncovered pixels filled with GT), then compare with Allen's CSVs.

Usage:
  python scripts/crosscheck_metrics.py --pairs tnt__Barn__000007__000009 tnt__Barn__000014__000018
  python scripts/crosscheck_metrics.py --manifest tnt.jsonl            # all pairs in the manifest
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

HOME = Path.home() / "sharp-data"
METRICS = ["dists", "lpips_alex", "lpips_vgg", "psnr", "ssim"]


# ---------- 1. reading files ----------
def load_image(path):
    """JPG/PNG -> float tensor (1, 3, H, W) in [0, 1]."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)[None]


def find_gt(gt_root, scene, frame):
    """GT lives at <gt_root>/<scene folder>/images/<frame>.jpg; folder name case may differ."""
    for d in gt_root.iterdir():
        if d.is_dir() and d.name.lower() == scene.lower():
            return d / "images" / f"{frame}.jpg"
    raise FileNotFoundError(f"no folder for scene {scene} under {gt_root}")


def parse_pair_id(pair_id):
    dataset, scene, src, tgt = pair_id.split("__")
    return scene, src, tgt


# ---------- 2. metrics ----------
class Scorer:
    def __init__(self, device):
        import lpips
        from DISTS_pytorch import DISTS
        from torchmetrics.functional.image import structural_similarity_index_measure

        self.device = device
        self.lp_alex = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
        self.lp_vgg = lpips.LPIPS(net="vgg", verbose=False).eval().to(device)
        self.dists_net = DISTS().eval().to(device)
        self.ssim_fn = structural_similarity_index_measure

    @torch.no_grad()
    def __call__(self, pred, gt):
        pred, gt = pred.to(self.device), gt.to(self.device)
        mse = torch.mean((pred - gt) ** 2).item()
        return {
            # DISTS_pytorch takes [0, 1] input
            "dists": self.dists_net(pred, gt, batch_average=True).item(),
            # normalize=True: the library maps [0, 1] -> [-1, 1] itself
            "lpips_alex": self.lp_alex(pred, gt, normalize=True).item(),
            "lpips_vgg": self.lp_vgg(pred, gt, normalize=True).item(),
            "psnr": 10 * np.log10(1.0 / max(mse, 1e-12)),
            "ssim": self.ssim_fn(pred, gt, data_range=1.0).item(),
        }


# ---------- 3. one pair ----------
def score_pair(pair_id, scorer, render_root, gt_root, alpha_thresh):
    scene, _, tgt = parse_pair_id(pair_id)
    gt = load_image(find_gt(gt_root, scene, tgt))
    pdir = render_root / pair_id
    pred = load_image(pdir / "render.png")
    alpha = torch.from_numpy(np.load(pdir / "alpha.npy").astype(np.float32))[None, None]

    resized = pred.shape[-2:] != gt.shape[-2:]
    if resized:  # should not happen for T&T; reported so we notice
        pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False)
        alpha = F.interpolate(alpha, size=gt.shape[-2:], mode="nearest")

    filled = torch.where(alpha < alpha_thresh, gt, pred)  # uncovered pixels -> GT
    row_all = {"pair_id": pair_id, "variant": "all", **scorer(pred, gt)}
    row_fill = {"pair_id": pair_id, "variant": "masked", **scorer(filled, gt)}
    cov = float((alpha > 0.5).float().mean())
    for r in (row_all, row_fill):
        r.update(coverage=cov, resized=resized)
    return [row_all, row_fill]


# ---------- 4. compare with Allen ----------
def compare(mine, allen_csv, variant):
    if not allen_csv.exists():
        print(f"(skip {variant}: {allen_csv} not found)")
        return
    allen = pd.read_csv(allen_csv).set_index("pair_id")
    m = mine[mine.variant == variant].set_index("pair_id")
    common = m.index.intersection(allen.index)
    print(f"\n=== {variant}: {len(common)} pairs vs {allen_csv.name} ===")
    for k in METRICS + ["coverage"]:
        a, b = m.loc[common, k].astype(float), allen.loc[common, k].astype(float)
        diff = (a - b).abs()
        corr = np.corrcoef(a, b)[0, 1] if len(common) > 2 else float("nan")
        print(f"{k:11s} mine {a.mean():.4f}  allen {b.mean():.4f}  "
              f"max|diff| {diff.max():.5f}  corr {corr:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*")
    ap.add_argument("--manifest")
    ap.add_argument("--render-root", default=HOME / "outputs/exp1_tnt/sharp", type=Path)
    ap.add_argument("--gt-root", default=HOME / "processed/tnt", type=Path)
    ap.add_argument("--allen-dir", default=HOME / "check", type=Path)
    ap.add_argument("--out", default=HOME / "check/my_metrics.csv", type=Path)
    ap.add_argument("--alpha-thresh", default=0.01, type=float)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.manifest:
        ids = [json.loads(line)["pair_id"] for line in open(args.manifest) if line.strip()]
    else:
        ids = args.pairs
    scorer = Scorer(torch.device(args.device))

    rows = []
    for i, pid in enumerate(ids, 1):
        try:
            rows += score_pair(pid, scorer, args.render_root, args.gt_root, args.alpha_thresh)
        except FileNotFoundError as e:
            print(f"!! {pid}: {e}")
        if i % 20 == 0 or i == len(ids):
            print(f"{i}/{len(ids)} done", flush=True)

    mine = pd.DataFrame(rows)
    mine.to_csv(args.out, index=False)
    print(f"saved {args.out}")
    compare(mine, args.allen_dir / "metrics_allpixels.csv", "all")
    compare(mine, args.allen_dir / "metrics.csv", "masked")


if __name__ == "__main__":
    main()

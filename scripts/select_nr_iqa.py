"""Choose the no-reference quality score (proposal Sec. 2): keep the candidate that best ranks a
real fill above a blurred fill and above a realistic texture pasted from another scene, since
a score that only rewards sharpness would favour any hallucination.

On --pairs validation pairs (seeded, spread over bins), inside each pair's disoccluded region
(labels 1+2, the patches of eval/regions.py) the target GT is filled three ways:
  real   the GT itself
  blur   the GT Gaussian-blurred (sigma --blur-sigma px) inside the region (a smeared fill)
  paste  the GT frame of a pair from another scene, pasted inside the region
Each fill is scored as the mean over the region's patches. Accuracy = share of pairs where
real scores higher. Writes <out>/nr_iqa_selection.{json,md}; the winner has the highest
accuracy on both tests together (ties: higher minimum of the two).

Usage:
  python scripts/select_nr_iqa.py --manifest manifests/dl3dv_v1.jsonl --data-root ~/data/dl3dv \\
      --masks-dir outputs/exp1_dl3dv/masks --out outputs/eval_nr_iqa
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import to_tensor  # noqa: E402
from run_sharp import IMAGE_PATTERNS, image_path  # noqa: E402

from sharp_repair.data.pairs import read_manifest  # noqa: E402
from sharp_repair.eval import masked, regions  # noqa: E402
from sharp_repair.eval.nr_iqa import CANDIDATES, scorer  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    ap.add_argument("--blur-sigma", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metrics", default="configs/eval/metrics.yaml")
    ap.add_argument("--image-pattern", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rule = regions.PatchRule.from_config(load_yaml(args.metrics))
    device = torch.device(args.device)
    data_root, masks_dir, out = (
        Path(args.data_root).expanduser(),
        Path(args.masks_dir),
        Path(args.out),
    )
    out.mkdir(parents=True, exist_ok=True)
    pairs = [
        p for p in read_manifest(args.manifest) if (masks_dir / p.pair_id / "labels.png").exists()
    ]
    rng = random.Random(args.seed)
    by_bin: dict = {}
    for p in pairs:
        by_bin.setdefault(p.bin, []).append(p)
    per_bin = -(-args.pairs // len(by_bin))
    chosen = [
        q
        for b in sorted(by_bin, key=str)
        for q in rng.sample(by_bin[b], min(per_bin, len(by_bin[b])))
    ]
    scenes = sorted({p.scene for p in pairs})
    donors = {
        s: next(q for q in pairs if q.scene == scenes[(i + 1) % len(scenes)])
        for i, s in enumerate(scenes)
    }

    def gt_of(p) -> torch.Tensor:
        pattern = args.image_pattern or IMAGE_PATTERNS[p.dataset]
        return to_tensor(read_rgb(image_path(data_root, pattern, p.scene, p.tgt_frame)), device)

    fns = {c: scorer(c, device) for c in args.candidates}
    records = []
    for p in chosen:
        labels = np.asarray(Image.open(masks_dir / p.pair_id / "labels.png"))
        mask = torch.from_numpy(regions.region_mask(labels, "disocc"))[None, None].to(device)
        origins = regions.patch_origins(mask, rule)
        if not origins:
            continue
        gt = gt_of(p)
        donor = gt_of(donors[p.scene])
        if donor.shape != gt.shape:
            donor = torch.nn.functional.interpolate(donor, size=gt.shape[-2:], mode="bilinear")
        k = int(2 * round(3 * args.blur_sigma) + 1)
        fills = {
            "real": gt,
            "blur": masked.composite(gaussian_blur(gt, [k, k], [args.blur_sigma] * 2), gt, mask),
            "paste": masked.composite(donor, gt, mask),
        }
        rec = {"pair_id": p.pair_id, "bin": p.bin, "n_patches": len(origins)}
        for c, fn in fns.items():
            for name, img in fills.items():
                rec[f"{c}_{name}"] = float(fn(regions.crop(img, origins, rule.size)).mean())
        records.append(rec)
        print(f"{len(records)}/{len(chosen)} {p.pair_id[:40]}", flush=True)

    result = {
        "pairs": len(records),
        "blur_sigma": args.blur_sigma,
        "patch_rule": vars(rule),
        "candidates": {},
    }
    for c in args.candidates:
        real = np.array([r[f"{c}_real"] for r in records])
        blur = np.array([r[f"{c}_blur"] for r in records])
        paste = np.array([r[f"{c}_paste"] for r in records])
        result["candidates"][c] = {
            "acc_vs_blur": float((real > blur).mean()),
            "acc_vs_paste": float((real > paste).mean()),
            "acc_both": float(((real > blur) & (real > paste)).mean()),
            "mean_real": float(real.mean()),
            "mean_blur": float(blur.mean()),
            "mean_paste": float(paste.mean()),
        }
    cand = result["candidates"]
    result["chosen"] = max(
        cand,
        key=lambda c: (cand[c]["acc_both"], min(cand[c]["acc_vs_blur"], cand[c]["acc_vs_paste"])),
    )
    (out / "nr_iqa_selection.json").write_text(json.dumps({**result, "records": records}, indent=1))
    lines = [
        f"NR-IQA selection on {len(records)} DL3DV pairs (disoccluded-region patches; blur sigma "
        f"{args.blur_sigma} px). Accuracy = share of pairs where the real fill scores higher.",
        "",
        "| score | vs blur | vs paste | both | mean real | mean blur | mean paste |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, v in cand.items():
        lines.append(
            f"| {c} | {v['acc_vs_blur']:.2f} | {v['acc_vs_paste']:.2f} | {v['acc_both']:.2f} | "
            f"{v['mean_real']:.3f} | {v['mean_blur']:.3f} | {v['mean_paste']:.3f} |"
        )
    lines += ["", f"Chosen: **{result['chosen']}**"]
    (out / "nr_iqa_selection.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

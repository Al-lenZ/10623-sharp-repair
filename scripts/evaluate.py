"""Score one experiment's SHARP renders against GT and write metrics CSVs plus a summary.

Usage:
  python scripts/evaluate.py --manifest manifests/tnt.jsonl --data-root ~/data/tnt \\
      --out-dir outputs/exp1_tnt [--condition sharp] [--crosscheck 20]

Reads <out-dir>/<condition>/<pair_id>/{render.png, alpha.npy}. Scores at the GT resolution
(renders are resized to it if needed). Writes, with the MetricRow schema:
  <out-dir>/metrics.csv            uncovered pixels (alpha < 0.01) copied from GT (project rule)
  <out-dir>/metrics_allpixels.csv  no fill: every pixel counts (the paper may not exclude any)
plus <out-dir>/summary.md (per scene + overall, both variants) and, with --crosscheck N,
<out-dir>/dists_crosscheck.json (DISTS_pytorch vs piq.DISTS on the first N pairs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sharp import IMAGE_PATTERNS, image_path  # noqa: E402

from sharp_repair.data.pairs import read_manifest  # noqa: E402
from sharp_repair.eval import aggregate, masked, metrics  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402

PAPER_TNT = {"dists": 0.122, "lpips": 0.421}


def to_tensor(img: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(img).to(device).permute(2, 0, 1)[None].float() / 255.0


def score(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float]:
    return {
        "dists": metrics.dists(pred, gt).item(),
        "lpips_alex": metrics.lpips(pred, gt, "alex").item(),
        "lpips_vgg": metrics.lpips(pred, gt, "vgg").item(),
        "psnr": metrics.psnr(pred, gt).item(),
        "ssim": metrics.ssim(pred, gt).item(),
    }


def summary_markdown(csv_path: Path, title: str) -> str:
    t = aggregate.replication_table(csv_path, PAPER_TNT)
    cols = ["pairs", "dists", "lpips_alex", "lpips_vgg", "psnr", "ssim", "coverage"]
    lines = [f"### {title}", "", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, row in t.iterrows():
        cells = []
        for c in cols:
            v = row.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("—")
            elif c == "pairs":
                cells.append(str(int(v)))
            else:
                cells.append(f"{v:.2f}" if c == "psnr" else f"{v:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True, help="e.g. outputs/exp1_tnt")
    ap.add_argument("--condition", default="sharp", help="stage folder holding the renders")
    ap.add_argument("--image-pattern", default=None)
    ap.add_argument("--metrics", default="configs/eval/metrics.yaml")
    ap.add_argument("--crosscheck", type=int, default=20, help="piq.DISTS cross-check on N pairs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(args.metrics)
    thresh = float(cfg["uncovered_alpha"])
    out_dir = Path(args.out_dir)
    pred_root = out_dir / args.condition
    data_root = Path(args.data_root).expanduser()
    pairs = read_manifest(args.manifest)

    rows_fill, rows_all, xcheck, missing = [], [], [], []
    for i, p in enumerate(pairs):
        pdir = pred_root / p.pair_id
        if not (pdir / "meta.json").exists():
            missing.append(p.pair_id)
            continue
        pattern = args.image_pattern or IMAGE_PATTERNS[p.dataset]
        gt = to_tensor(read_rgb(image_path(data_root, pattern, p.scene, p.tgt_frame)), device)
        pred = to_tensor(read_rgb(pdir / "render.png"), device)
        alpha = torch.from_numpy(np.load(pdir / "alpha.npy").astype(np.float32)).to(device)
        alpha = alpha[None, None]
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False)
            alpha = F.interpolate(alpha, size=gt.shape[-2:], mode="nearest")
        coverage = float((alpha > 0.5).float().mean())  # same rule as configs/eval/bins.yaml
        base = dict(
            pair_id=p.pair_id,
            dataset=p.dataset,
            scene=p.scene,
            bin=p.bin,
            translation_m=p.translation_m,
            condition="sharp",
            region="full",
            coverage=coverage,
        )
        filled = masked.fill_uncovered(pred, gt, alpha, thresh)
        rows_fill.append(aggregate.MetricRow(**base, **score(filled, gt)))
        rows_all.append(aggregate.MetricRow(**base, **score(pred.clamp(0, 1), gt)))
        if i < args.crosscheck:
            import piq

            xcheck.append(
                {
                    "pair_id": p.pair_id,
                    "DISTS_pytorch": rows_all[-1].dists,
                    "piq": piq.DISTS(reduction="none")(pred.clamp(0, 1), gt).item(),
                }
            )
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(pairs)} scored", flush=True)

    csv_fill, csv_all = out_dir / "metrics.csv", out_dir / "metrics_allpixels.csv"
    for path, rows in ((csv_fill, rows_fill), (csv_all, rows_all)):
        path.unlink(missing_ok=True)
        aggregate.append_rows(rows, path)
    if xcheck:
        a = np.array([x["DISTS_pytorch"] for x in xcheck])
        b = np.array([x["piq"] for x in xcheck])
        (out_dir / "dists_crosscheck.json").write_text(
            json.dumps(
                {"n": len(a), "mean_abs_diff": float(np.abs(a - b).mean()),
                 "corr": float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None, "pairs": xcheck},
                indent=1,
            )
        )
    md = (
        f"Scored {len(rows_fill)} pairs ({len(missing)} in the manifest had no render).\n\n"
        + summary_markdown(csv_all, "All pixels (no fill)")
        + "\n"
        + summary_markdown(csv_fill, f"Alpha-masked (alpha < {thresh} copied from GT)")
    )
    (out_dir / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

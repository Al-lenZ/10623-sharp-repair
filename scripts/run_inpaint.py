"""Blended latent diffusion inpainting of disoccluded regions (proposal Step 2).

Reads <sharp_dir>/<pair_id>/render.png and <masks_dir>/<pair_id>/mask_disocc.png (paths from
the exp config) and, for each backbone in the config, writes
outputs/<exp>/inpaint_<backbone>/<pair_id>/:
  inpaint_<k>.png  K samples, sRGB uint8 at render resolution; pixels outside mask_disocc are
                   bit-for-bit the render
  mask_gen.png     uint8 0/255: pixels of the generated latent cells (mask_disocc plus pixels
                   with alpha < regenerate_alpha_below, max-pooled to latent cells and dilated);
                   inside it but outside the mask is pasted back from the render
  meta.json        backbone, revision, seeds, timing; written last, marks the pair done
  panel.jpg        render | mask | raw decode (seams) | samples | GT (first --panels pairs)
and _run_summary.json, _pairs.txt next to the pair folders.

Sample k of a pair uses seed pair_seed(pair_id, seed) + k, so runs with different K share
their first samples (up to GPU numerics that vary with the batch size).

Usage:
  python scripts/run_inpaint.py --exp configs/exp/exp2_inpaint_2d.yaml [--data-root ~/data/dl3dv]
      [--limit 20 | --pairs-per-bin 2] [--num-samples 2]
Resumable: a pair whose meta.json exists is skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sharp import IMAGE_PATTERNS, choose_pairs, image_path, make_panel  # noqa: E402

from sharp_repair.data.pairs import Pair, read_manifest  # noqa: E402
from sharp_repair.inpaint.backbones import load_backbone  # noqa: E402
from sharp_repair.inpaint.sampling import pair_seed, sample_k  # noqa: E402
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb, write_rgb  # noqa: E402

MASK_GEN = "mask_gen.png"


def per_bin_subset(pairs: list[Pair], n: int, seed: int) -> list[Pair]:
    """n pairs per translation bin, drawn with a fixed seed; keeps manifest order."""
    rng = random.Random(seed)
    keep = set()
    for b in sorted({p.bin for p in pairs}, key=str):
        ids = [p.pair_id for p in pairs if p.bin == b]
        keep.update(rng.sample(ids, min(n, len(ids))))
    return [p for p in pairs if p.pair_id in keep]


def mask_overlay(render: np.ndarray, mask: np.ndarray, gen: np.ndarray) -> np.ndarray:
    out = render.astype(np.float32) * 0.6
    out[gen & ~mask] = 0.5 * out[gen & ~mask] + 0.5 * np.array((0, 160, 255), np.float32)
    out[mask] = 0.35 * out[mask] + 0.65 * np.array((255, 0, 0), np.float32)
    return out.clip(0, 255).astype(np.uint8)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """(3, H, W) float in [0, 1] -> (H, W, 3) uint8."""
    return (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def run_backbone(args, cfg: dict, bb_cfg: dict, pairs: list[Pair]) -> None:
    out = Path(args.out_root) / cfg["name"] / paths.inpaint_stage(bb_cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "_pairs.txt").write_text("".join(p.pair_id + "\n" for p in pairs))
    sharp_dir, masks_dir = Path(cfg["sharp_dir"]), Path(cfg["masks_dir"])
    k = int(args.num_samples or cfg.get("num_samples", 1))
    seed = int(cfg.get("seed", 0))
    data_root = Path(args.data_root).expanduser() if args.data_root else None

    todo = [p for p in pairs if not (out / p.pair_id / "meta.json").exists()]
    print(f"{bb_cfg['name']}: {len(pairs)} pairs, {len(pairs) - len(todo)} done, K={k} -> {out}")
    stats = {"pairs_total": len(pairs), "pairs_done": 0, "failures": [], "pair_s": []}
    if not todo:
        return
    t_load = time.time()
    backbone = load_backbone(bb_cfg, args.device)
    stats["load_s"] = round(time.time() - t_load, 1)
    if backbone.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n_panels = len(list(out.glob("*/panel.jpg")))
    t_start = time.time()
    for i, p in enumerate(todo, 1):
        pdir = out / p.pair_id
        try:
            render = read_rgb(sharp_dir / p.pair_id / paths.RENDER)
            mask = np.asarray(Image.open(masks_dir / p.pair_id / paths.MASK_DISOCC)) > 127
            if mask.shape != render.shape[:2]:
                raise ValueError(f"mask {mask.shape} vs render {render.shape[:2]}")
            image = torch.from_numpy(render.copy()).permute(2, 0, 1).float() / 255
            alpha = np.load(sharp_dir / p.pair_id / paths.ALPHA).astype(np.float32)
            unreliable = alpha < float(bb_cfg.get("regenerate_alpha_below", 0.0))
            base = pair_seed(p.pair_id, seed)
            t0 = time.time()
            res = sample_k(
                backbone,
                image,
                torch.from_numpy(mask),
                k=k,
                seed=base,
                regenerate=torch.from_numpy(unreliable),
            )
            if backbone.device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0

            pdir.mkdir(parents=True, exist_ok=True)
            samples = []
            for j in range(k):
                s = np.where(mask[..., None], to_uint8(res.images[j]), render)  # exact outside
                write_rgb(s, pdir / paths.inpaint_sample(j))
                samples.append(s)
            gen = res.gen_mask.cpu().numpy()
            Image.fromarray(gen.astype(np.uint8) * 255).save(pdir / MASK_GEN)
            if n_panels < args.panels:
                tiles = [
                    ("render", render),
                    (f"mask {mask.mean():.1%} (+dilated)", mask_overlay(render, mask, gen)),
                    ("raw decode", to_uint8(res.raw[0])),
                ] + [(f"inpaint_{j}", s) for j, s in enumerate(samples[:3])]
                if data_root:
                    pattern = args.image_pattern or IMAGE_PATTERNS[p.dataset]
                    tiles.append(
                        ("GT", read_rgb(image_path(data_root, pattern, p.scene, p.tgt_frame)))
                    )
                make_panel(tiles, pdir / "panel.jpg")
                n_panels += 1
            meta = {
                "pair_id": p.pair_id,
                "bin": p.bin,
                "translation_m": p.translation_m,
                "backbone": bb_cfg["name"],
                "model_id": bb_cfg["model_id"],
                "revision": bb_cfg.get("revision"),
                "num_inference_steps": backbone.config.get("num_inference_steps"),
                "guidance_scale": backbone.config.get("guidance_scale"),
                "prompt": backbone.config.get("prompt", ""),
                "latent_dilate": backbone.config.get("latent_dilate"),
                "regenerate_alpha_below": bb_cfg.get("regenerate_alpha_below"),
                "regenerate_frac": float(unreliable.mean()),
                "num_samples": k,
                "seeds": [base + j for j in range(k)],
                "mask_frac": float(mask.mean()),
                "gen_frac": float(gen.mean()),
                "sample_s": round(dt / k, 3),
                "H": render.shape[0],
                "W": render.shape[1],
                "render": str(sharp_dir / p.pair_id / paths.RENDER),
                "mask": str(masks_dir / p.pair_id / paths.MASK_DISOCC),
            }
            (pdir / "meta.json").write_text(json.dumps(meta, indent=1))
            stats["pairs_done"] += 1
            stats["pair_s"].append(round(dt, 2))
        except Exception as e:  # keep going; failures are listed in the summary
            stats["failures"].append({"pair_id": p.pair_id, "error": repr(e)})
            print(f"!! {p.pair_id}: {e!r}", flush=True)
            continue
        if i % 10 == 0 or i == len(todo):
            per = (time.time() - t_start) / i
            eta = per * (len(todo) - i) / 60
            print(f"[{i}/{len(todo)}] {per:.1f}s/pair, ETA {eta:.0f} min", flush=True)

    stats.update(
        wall_s=round(time.time() - t_start, 1),
        mean_pair_s=float(np.mean(stats["pair_s"])) if stats["pair_s"] else None,
        num_samples=k,
        backbone=bb_cfg,
        exp=cfg["name"],
    )
    if backbone.device.type == "cuda":
        stats["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "_run_summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k_: v for k_, v in stats.items() if k_ not in ("pair_s", "backbone")}))
    if stats["failures"]:
        print(f"!! {len(stats['failures'])} pairs failed; see {out / '_run_summary.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument(
        "--backbone", default=None, help="one configs/inpaint/*.yaml instead of the exp's"
    )
    ap.add_argument("--num-samples", type=int, default=None, help="override K")
    ap.add_argument("--pairs-per-bin", type=int, default=None, help="override the exp's subset")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-root", default=None, help="GT images, for panels only")
    ap.add_argument("--image-pattern", default=None)
    ap.add_argument("--panels", type=int, default=30)
    ap.add_argument("--out-root", default=str(paths.OUTPUTS_ROOT))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_yaml(args.exp)
    pairs = read_manifest(args.manifest or cfg["manifest"])
    masks_dir = Path(cfg["masks_dir"])
    no_mask = {p.pair_id for p in pairs if not (masks_dir / p.pair_id / paths.MASK_DISOCC).exists()}
    if no_mask:
        print(f"!! {len(no_mask)} pairs have no mask in {masks_dir}; skipped")
        pairs = [p for p in pairs if p.pair_id not in no_mask]
    per_bin = args.pairs_per_bin or cfg.get("pairs_per_bin")
    if per_bin:
        pairs = per_bin_subset(pairs, int(per_bin), int(cfg.get("seed", 0)))
    pairs = choose_pairs(pairs, args.scenes, args.limit)
    for bb_path in [args.backbone] if args.backbone else cfg["backbones"]:
        run_backbone(args, cfg, load_yaml(bb_path), pairs)


if __name__ == "__main__":
    main()

"""Compute disocclusion masks (proposal Step 1) for every pair that has a SHARP render.

Reads <sharp-dir>/<pair_id>/{alpha.npy, depth.npy, meta.json} and the source Gaussians that
meta.json points to (<sharp-dir>/_sources/<scene>/<frame>.ply). The source depth is SHARP's own
render at the identity pose. Writes <out>/<pair_id>/:
  mask_disocc.png  uint8 0/255: covered by a Gaussian (alpha >= alpha_min), never observed in
                   the source
  labels.png       uint8: 0 observed, 1 disoccluded, 2 disoccluded outside the source frustum,
                   3 uncovered (alpha < alpha_min)
  mask_meta.json   parameters, fractions and validation numbers; written last, marks the pair done
  panel.jpg        source | GT target | render | warped source | mask overlay (first --panels pairs)
and <out>/summary.md (per bin) plus <out>/_run_summary.json.

Validation recorded per pair (renders and GT in sRGB, 0-1):
  err_disocc / err_observed  mean |render - GT| inside the mask / on observed covered pixels
  warp_err_observed          mean |warped source - GT| on observed pixels (pose/warp sanity)
  src_self_disocc_frac       the source checked against itself (identity pose); should be ~0
  rerender_depth_rel_err     with --verify N: PLY re-render vs the stored depth.npy

Usage:
  python scripts/run_masks.py --manifest manifests/dl3dv_v1.jsonl --data-root ~/data/dl3dv \\
      --sharp-dir outputs/exp1_dl3dv/sharp --out outputs/exp1_dl3dv/masks [--limit 20]
Resumable: a pair whose mask_meta.json exists is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sharp import IMAGE_PATTERNS, choose_pairs, image_path, make_panel  # noqa: E402

from sharp_repair.baseline import render as R  # noqa: E402
from sharp_repair.data import cameras  # noqa: E402
from sharp_repair.data.pairs import Pair, read_manifest  # noqa: E402
from sharp_repair.masking import forward_splat as fs  # noqa: E402
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402

PARAMS = ("alpha_min", "depth_tol", "depth_window", "edge_tol", "max_supersample")
LABEL_COLORS = {
    fs.DISOCC_IN_FRUSTUM: (255, 0, 0),
    fs.DISOCC_OUT_OF_FRUSTUM: (255, 160, 0),
    fs.UNCOVERED: (0, 90, 255),
}


def overlay(render: np.ndarray, labels: np.ndarray) -> np.ndarray:
    out = render.astype(np.float32) * 0.6
    for lab, rgb in LABEL_COLORS.items():
        sel = labels == lab
        out[sel] = 0.35 * out[sel] + 0.65 * np.array(rgb, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def mean_abs(a: np.ndarray, b: np.ndarray, sel: np.ndarray) -> float | None:
    if not sel.any():
        return None
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)) / 255.0
    return float(diff[sel].mean())


def summarize(out: Path, pairs: list[Pair]) -> str:
    import pandas as pd

    rows = []
    for p in pairs:
        f = out / p.pair_id / "mask_meta.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    if not rows:
        return "No masks.\n"
    df = pd.DataFrame(rows)
    df["ratio"] = df["err_disocc"] / df["err_observed"]
    g = df.groupby("bin", dropna=False)
    t = pd.DataFrame(
        {
            "pairs": g.size(),
            "disocc %": g["disocc_frac"].mean() * 100,
            "in frustum %": g["disocc_in_frustum_frac"].mean() * 100,
            "out of frustum %": g["disocc_out_of_frustum_frac"].mean() * 100,
            "empty masks": g["disocc_frac"].apply(lambda s: int((s == 0).sum())),
            "err disocc": g["err_disocc"].mean(),
            "err observed": g["err_observed"].mean(),
            "median ratio": g["ratio"].median(),
            "warp err observed": g["warp_err_observed"].mean(),
            "supersample": g["supersample"].mean(),
        }
    )
    lines = [
        f"{len(df)} pairs. err = mean |render - GT| (sRGB, 0-1); ratio = err disocc / err "
        "observed per pair. Fractions are of the whole target image.",
        "",
        "| bin | " + " | ".join(t.columns) + " |",
        "|---" * (len(t.columns) + 1) + "|",
    ]
    for b, r in t.iterrows():
        cells = [
            f"{int(v)}" if c in ("pairs", "empty masks") else f"{v:.2f}" if "%" in c else f"{v:.3f}"
            for c, v in r.items()
        ]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    self_frac = df["src_self_disocc_frac"].max()
    lines += ["", f"Source vs itself (identity pose): max disoccluded fraction {self_frac:.2e}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", required=True, help="for GT images (validation and panels)")
    ap.add_argument("--sharp-dir", required=True, help="e.g. outputs/exp1_dl3dv/sharp")
    ap.add_argument("--out", required=True, help="e.g. outputs/exp1_dl3dv/masks")
    ap.add_argument("--config", default="configs/eval/masks.yaml")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--panels", type=int, default=30)
    ap.add_argument("--verify", type=int, default=5, help="re-render N targets from the PLY")
    ap.add_argument("--image-pattern", default=None)
    ap.add_argument("--device", default="cuda", help="gsplat rendering needs CUDA")
    for k in PARAMS + ("min_area",):
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=None, help="override")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    for k in PARAMS + ("min_area",):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    params = {k: cfg[k] for k in PARAMS}
    params["depth_window"] = int(params["depth_window"])
    params["max_supersample"] = int(params["max_supersample"])
    min_area = int(cfg.get("min_area", 0))

    device = torch.device(args.device)
    sharp_dir, out = Path(args.sharp_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root).expanduser()
    all_pairs = read_manifest(args.manifest)
    pairs = choose_pairs(all_pairs, args.scenes, args.limit)
    groups: OrderedDict[tuple[str, str], list[Pair]] = OrderedDict()
    for p in pairs:
        groups.setdefault((p.scene, p.src_frame), []).append(p)

    renderer = None
    n_panels = len(list(out.glob("*/panel.jpg")))
    n_verified = 0
    stats = {"pairs_total": len(pairs), "pairs_done": 0, "pairs_skipped": 0, "failures": []}
    t_start = time.time()
    for gi, ((scene, src_frame), group) in enumerate(groups.items(), 1):
        todo = [p for p in group if not (out / p.pair_id / "mask_meta.json").exists()]
        stats["pairs_skipped"] += len(group) - len(todo)
        if not todo:
            continue
        t_group = time.time()
        try:
            missing = [
                p.pair_id for p in todo if not (sharp_dir / p.pair_id / "meta.json").exists()
            ]
            if missing:
                raise FileNotFoundError(f"no SHARP render for {missing}")
            meta0 = json.loads((sharp_dir / todo[0].pair_id / "meta.json").read_text())
            gaussians, color_space = R.load_gaussians(sharp_dir / meta0["gaussians_ply"], device)
            if renderer is None:
                from sharp.utils.gsplat import GSplatRenderer

                renderer = GSplatRenderer(color_space=color_space)
            p0 = todo[0]
            K_src = p0.matrix("K_src")
            _, src_alpha, src_depth = R.render_source(gaussians, p0, renderer)
            pattern = args.image_pattern or IMAGE_PATTERNS[p0.dataset]
            src_rgb = read_rgb(image_path(data_root, pattern, scene, src_frame))
            self_check = fs.compute_disocclusion(
                src_depth, K_src, K_src, np.eye(4), src_alpha, src_depth, device=device, **params
            )
            self_frac = float(self_check.mask.mean())

            for p in todo:
                sdir, pdir = sharp_dir / p.pair_id, out / p.pair_id
                pdir.mkdir(parents=True, exist_ok=True)
                alpha = np.load(sdir / paths.ALPHA).astype(np.float32)
                depth = np.load(sdir / paths.DEPTH).astype(np.float32)
                T = cameras.relative_extrinsics(p.matrix("w2c_src"), p.matrix("w2c_tgt"))
                t0 = time.perf_counter()
                res = fs.compute_disocclusion(
                    src_depth,
                    K_src,
                    p.matrix("K_tgt"),
                    T,
                    alpha,
                    depth,
                    src_rgb=src_rgb,
                    device=device,
                    **params,
                )
                mask_s = time.perf_counter() - t0
                if min_area > 1:
                    res.mask = fs.remove_small_components(res.mask, min_area)
                labels = res.labels()
                Image.fromarray(res.mask.astype(np.uint8) * 255).save(pdir / paths.MASK_DISOCC)
                Image.fromarray(labels).save(pdir / "labels.png")

                render = read_rgb(sdir / paths.RENDER)
                gt = read_rgb(image_path(data_root, pattern, scene, p.tgt_frame))
                obs = res.observed & res.covered
                meta = {
                    "pair_id": p.pair_id,
                    "bin": p.bin,
                    "translation_m": p.translation_m,
                    **res.stats(),
                    "err_disocc": mean_abs(render, gt, res.mask),
                    "err_observed": mean_abs(render, gt, obs),
                    "warp_err_observed": mean_abs(res.warped, gt, obs),
                    "src_self_disocc_frac": self_frac,
                    "mask_s": round(mask_s, 3),
                    "params": {**params, "min_area": min_area},
                    "sharp_dir": str(sharp_dir),
                }
                if n_verified < args.verify:
                    _, a2, d2 = R.render_at_target(gaussians, p, renderer=renderer)
                    ok = alpha > 0.5
                    meta["rerender_depth_rel_err"] = float(
                        np.median(np.abs(d2[ok] - depth[ok]) / depth[ok])
                    )
                    meta["rerender_alpha_max_err"] = float(np.abs(a2 - alpha).max())
                    n_verified += 1
                if n_panels < args.panels:
                    make_panel(
                        [
                            ("source", src_rgb),
                            ("GT target", gt),
                            ("render", render),
                            ("warped source", res.warped),
                            (f"mask {res.mask.mean():.1%}", overlay(render, labels)),
                        ],
                        pdir / "panel.jpg",
                    )
                    n_panels += 1
                (pdir / "mask_meta.json").write_text(json.dumps(meta, indent=1))
                stats["pairs_done"] += 1
        except Exception as e:  # keep going; failures are listed in the summary
            stats["failures"].append({"scene": scene, "src_frame": src_frame, "error": repr(e)})
            print(f"!! {scene}/{src_frame}: {e!r}", flush=True)
            continue
        finally:
            gaussians = None
        done = stats["pairs_done"] + stats["pairs_skipped"]
        print(
            f"[{gi}/{len(groups)}] {scene}/{src_frame}: {len(todo)} targets in "
            f"{time.time() - t_group:.1f}s, self {self_frac:.1e} | {done}/{len(pairs)} pairs",
            flush=True,
        )

    stats.update(
        wall_s=round(time.time() - t_start, 1),
        manifest=str(args.manifest),
        params={**params, "min_area": min_area},
    )
    (out / "_run_summary.json").write_text(json.dumps(stats, indent=2))
    md = summarize(out, pairs)
    (out / "summary.md").write_text(md)
    print(md)
    if stats["failures"]:
        print(f"!! {len(stats['failures'])} source frames failed; see {out / '_run_summary.json'}")


if __name__ == "__main__":
    main()

"""Run vanilla SHARP on each pair's source frame and render at the target pose.

Vanilla = released checkpoint sharp_2572gikvuh.pt and ml-sharp @ aed6527, no retraining. Two
differences from the `sharp predict` CLI: the focal length comes from the dataset's K (not EXIF),
and we render at the dataset's target pose instead of the demo trajectory.

  smoke  one image with a known focal length -> panel.jpg, smoke_report.json [, gaussians.ply]
  pairs  every pair in a manifest -> <out>/<pair_id>/{render.png, alpha.npy, depth.npy,
         meta.json [, panel.jpg]}
  scale  DL3DV: per-scene metric scale from SHARP's depth at the source frame -> CSV

Usage:
  python scripts/run_sharp.py smoke --image img.jpg --f-px 580 --out outputs/smoke/tnt --save-ply
  python scripts/run_sharp.py pairs --manifest manifests/tnt.jsonl --data-root ~/data/tnt \\
      --out outputs/exp1_tnt/sharp [--scenes Ignatius Truck] [--limit 5] [--panels 20]
  python scripts/run_sharp.py scale --data-root ~/data/dl3dv --out manifests/dl3dv_scales.csv

`pairs` predicts once per unique source frame and saves those Gaussians once, under
<out>/_sources/<scene>/<frame>.ply (~67 MB each); each pair's meta.json records the path.
Re-load them with GSplatRenderer(color_space=metadata.color_space) — load_ply returns linearRGB.
Resumable: a pair whose meta.json exists is skipped, so re-run the same command after a crash.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sharp.cli.predict import predict_image
from sharp.models import PredictorParams, create_predictor
from sharp.utils.gaussians import Gaussians3D, save_ply
from sharp.utils.gsplat import GSplatRenderer

from sharp_repair.data import cameras
from sharp_repair.data.pairs import Pair, read_manifest
from sharp_repair.utils.io import read_rgb, write_rgb

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = os.environ.get("SHARP_CKPT", str(REPO / "checkpoints" / "sharp_2572gikvuh.pt"))
# Where a frame's image lives under --data-root, per dataset.
IMAGE_PATTERNS = {
    "tnt": "{scene_lower}/images/{frame}.jpg",
    "dl3dv": "{scene}/gaussian_splat/images_4_undist/{frame}.png",  # see data/dl3dv.py
}
PP_TOL_PX = 4.0  # predict_image fixes the principal point at (W/2, H/2)
PANEL_H = 360


def ml_sharp_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO / "third_party" / "ml-sharp"), "rev-parse", "--short=7", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def load_predictor(ckpt: str, device: torch.device) -> torch.nn.Module:
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(torch.load(ckpt, weights_only=True))
    return predictor.eval().to(device)


def timed(fn, *args, **kwargs):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


@torch.no_grad()
def render(
    renderer: GSplatRenderer, gaussians: Gaussians3D, T: np.ndarray, K: np.ndarray, W: int, H: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render at viewmat T (source camera -> target camera); returns sRGB uint8, alpha, depth."""
    dev = gaussians.mean_vectors.device
    out = renderer(
        gaussians,
        extrinsics=torch.as_tensor(T, dtype=torch.float32, device=dev)[None],
        intrinsics=torch.as_tensor(cameras.k_to_4x4(K), dtype=torch.float32, device=dev)[None],
        image_width=W,
        image_height=H,
    )
    # The renderer doesn't clamp; out-of-gamut values would wrap in uint8.
    color = (out.color[0].clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8)
    return color.cpu().numpy(), out.alpha[0, 0].cpu().numpy(), out.depth[0, 0].cpu().numpy()


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / max(mse, 1e-12)))


def make_panel(tiles: list[tuple[str, np.ndarray]], path: Path) -> None:
    """Side-by-side panel; float tiles in [0, 1] (alpha) are shown as grayscale."""
    ims = []
    for label, arr in tiles:
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(arr).convert("RGB")
        im = im.resize((round(im.width * PANEL_H / im.height), PANEL_H), Image.BILINEAR)
        ImageDraw.Draw(im).rectangle([0, 0, 8 + 7 * len(label), 16], fill=(0, 0, 0))
        ImageDraw.Draw(im).text((4, 2), label, fill=(255, 255, 255))
        ims.append(im)
    panel = Image.new("RGB", (sum(i.width for i in ims), PANEL_H))
    x = 0
    for im in ims:
        panel.paste(im, (x, 0))
        x += im.width
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path, quality=90)


def shift_right(d: float) -> np.ndarray:
    """viewmat for a camera moved d meters to its right (+x) from the source camera."""
    T = np.eye(4)
    T[0, 3] = -d
    return T


# ---------------------------------------------------------------------------------------------
def cmd_smoke(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image = read_rgb(args.image)
    H, W = image.shape[:2]
    K = np.array([[args.f_px, 0, W / 2], [0, args.f_px, H / 2], [0, 0, 1]])

    t = time.perf_counter()
    predictor = load_predictor(args.ckpt, device)
    load_s = time.perf_counter() - t
    torch.cuda.reset_peak_memory_stats()
    _, predict_cold = timed(predict_image, predictor, image, args.f_px, device)
    gaussians, predict_warm = timed(predict_image, predictor, image, args.f_px, device)

    renderer = GSplatRenderer(color_space="linearRGB")
    (ident, alpha, depth), first_render = timed(render, renderer, gaussians, np.eye(4), K, W, H)
    shifted, render_times = {}, []
    for d in (0.1, 0.3):
        (shifted[d], _, _), rt = timed(render, renderer, gaussians, shift_right(d), K, W, H)
        render_times.append(rt)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    make_panel(
        [("input", image), ("identity", ident), ("alpha", alpha)]
        + [(f"+{d} m right", shifted[d]) for d in (0.1, 0.3)],
        out / "panel.jpg",
    )
    if args.save_ply:
        save_ply(gaussians, args.f_px, (H, W), out / "gaussians.ply")
    report = {
        "image": str(args.image),
        "H": H,
        "W": W,
        "f_px": args.f_px,
        "gpu": torch.cuda.get_device_name(),
        "ml_sharp_commit": ml_sharp_commit(),
        "checkpoint_load_s": round(load_s, 2),
        "predict_s_cold": round(predict_cold, 3),
        "predict_s_warm": round(predict_warm, 3),
        "first_render_s": round(first_render, 3),  # includes gsplat JIT load
        "render_s": round(float(np.median(render_times)), 4),
        "peak_gpu_mem_gb": round(peak_gb, 2),
        "n_gaussians": int(gaussians.mean_vectors.shape[1]),
        "identity_psnr_vs_input": round(psnr_u8(ident, image), 2),
        "identity_coverage_alpha_gt_0.5": round(float((alpha > 0.5).mean()), 4),
        "median_depth_m": round(float(np.median(depth[alpha > 0.5])), 3),
    }
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------------------------
def image_path(data_root: Path, pattern: str, scene: str, frame: str) -> Path:
    return data_root / pattern.format(scene=scene, scene_lower=scene.lower(), frame=frame)


def choose_pairs(pairs: list[Pair], scenes: list[str] | None, limit: int | None) -> list[Pair]:
    if scenes:
        wanted = {s.lower() for s in scenes}
        pairs = [p for p in pairs if p.scene.lower() in wanted]
        missing = wanted - {p.scene.lower() for p in pairs}
        if missing:
            print(f"!! no pairs for scenes {sorted(missing)}")
    if limit:
        # Spread the limit over scenes so a scene-specific problem shows up.
        by_scene: OrderedDict[str, list[Pair]] = OrderedDict()
        for p in pairs:
            by_scene.setdefault(p.scene, []).append(p)
        picked, i = [], 0
        while len(picked) < min(limit, len(pairs)):
            for lst in by_scene.values():
                if i < len(lst) and len(picked) < limit:
                    picked.append(lst[i])
            i += 1
        pairs = picked
    return pairs


def cmd_pairs(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root).expanduser()
    pairs = choose_pairs(read_manifest(args.manifest), args.scenes, args.limit)
    if not pairs:
        raise SystemExit("No pairs selected")

    groups: OrderedDict[tuple[str, str], list[Pair]] = OrderedDict()
    for p in pairs:
        groups.setdefault((p.scene, p.src_frame), []).append(p)

    predictor = load_predictor(args.ckpt, device)
    renderer = GSplatRenderer(color_space="linearRGB")
    commit = ml_sharp_commit()
    warnings_path = out / "_intrinsics_warnings.txt"
    summary_path = out / "_run_summary.json"
    n_panels = len(list(out.glob("*/panel.jpg")))
    stats = {"pairs_total": len(pairs), "pairs_done": 0, "pairs_skipped": 0, "failures": []}
    predict_times, render_times = [], []
    t_start = time.time()

    for gi, ((scene, src_frame), group) in enumerate(groups.items(), 1):
        todo = [p for p in group if not (out / p.pair_id / "meta.json").exists()]
        stats["pairs_skipped"] += len(group) - len(todo)
        if not todo:
            continue
        try:
            pattern = args.image_pattern or IMAGE_PATTERNS[group[0].dataset]
            src_path = image_path(data_root, pattern, scene, src_frame)
            src = read_rgb(src_path)
            H_src, W_src = src.shape[:2]
            if (H_src, W_src) != (todo[0].H, todo[0].W):
                # K in the manifest is for H x W; a different image size would silently zoom.
                raise ValueError(
                    f"{src_path} is {W_src}x{H_src}, manifest says {todo[0].W}x{todo[0].H}"
                )
            K_src = todo[0].matrix("K_src")
            try:
                cameras.check_sharp_intrinsics(K_src, W_src, H_src, max_pp_offset_px=PP_TOL_PX)
            except ValueError as e:
                if args.strict:
                    raise
                with open(warnings_path, "a") as f:
                    f.write(f"{scene}/{src_frame}: {e}\n")
            f_px = float(K_src[0, 0])

            gaussians, pred_s = timed(predict_image, predictor, src, f_px, device)
            predict_times.append(pred_s)
            ply_rel = Path("_sources") / scene / f"{src_frame}.ply"
            if not args.no_ply and not (out / ply_rel).exists():
                (out / ply_rel).parent.mkdir(parents=True, exist_ok=True)
                save_ply(gaussians, f_px, (H_src, W_src), out / ply_rel)

            for p in todo:
                pdir = out / p.pair_id
                pdir.mkdir(parents=True, exist_ok=True)
                T = cameras.relative_extrinsics(p.matrix("w2c_src"), p.matrix("w2c_tgt"))
                K_tgt = p.matrix("K_tgt")
                (color, alpha, depth), rs = timed(render, renderer, gaussians, T, K_tgt, p.W, p.H)
                render_times.append(rs)
                write_rgb(color, pdir / "render.png")
                np.save(pdir / "alpha.npy", alpha.astype(np.float16))
                np.save(pdir / "depth.npy", depth.astype(np.float32))
                tgt_path = image_path(data_root, pattern, scene, p.tgt_frame)
                if n_panels < args.panels:
                    gt = read_rgb(tgt_path)
                    make_panel(
                        [("source", src), ("GT target", gt), ("render", color), ("alpha", alpha)],
                        pdir / "panel.jpg",
                    )
                    n_panels += 1
                meta = {
                    "pair_id": p.pair_id,
                    "src_image": str(src_path),
                    "tgt_image": str(tgt_path),
                    "f_px": f_px,
                    "K_tgt": K_tgt.tolist(),
                    "T_src_to_tgt": T.tolist(),
                    "translation_m": p.translation_m,
                    "translation_m_from_T": float(np.linalg.norm(cameras.camera_center(T))),
                    "bin": p.bin,
                    "H": p.H,
                    "W": p.W,
                    "coverage_alpha_gt_0.5": float((alpha > 0.5).mean()),
                    "uncovered_alpha_lt_0.01": float((alpha < 0.01).mean()),
                    "mean_alpha": float(alpha.mean()),
                    "gaussians_ply": None if args.no_ply else str(ply_rel),
                    "n_gaussians": int(gaussians.mean_vectors.shape[1]),
                    "predict_s": round(pred_s, 3),
                    "render_s": round(rs, 4),
                    "checkpoint": Path(args.ckpt).name,
                    "ml_sharp_commit": commit,
                }
                # meta.json is written last: its presence marks the pair as done.
                (pdir / "meta.json").write_text(json.dumps(meta, indent=1))
                stats["pairs_done"] += 1
        except Exception as e:  # keep going; failures are listed in the summary
            if args.strict:
                raise
            stats["failures"].append({"scene": scene, "src_frame": src_frame, "error": repr(e)})
            print(f"!! {scene}/{src_frame}: {e!r}")
            continue
        finally:
            gaussians = None

        done = stats["pairs_done"] + stats["pairs_skipped"]
        elapsed = time.time() - t_start
        rate = stats["pairs_done"] / elapsed if elapsed > 0 else 0
        eta = (len(pairs) - done) / rate / 60 if rate > 0 else float("nan")
        print(
            f"[{gi}/{len(groups)}] {scene}/{src_frame}: predict {pred_s:.2f}s, "
            f"{len(todo)} targets, render {np.mean(render_times[-len(todo) :]):.3f}s/pair | "
            f"{done}/{len(pairs)} pairs, eta {eta:.1f} min",
            flush=True,
        )

    stats.update(
        sources=len(groups),
        predict_s_mean=round(float(np.mean(predict_times)), 3) if predict_times else None,
        render_s_mean=round(float(np.mean(render_times)), 4) if render_times else None,
        wall_s=round(time.time() - t_start, 1),
        gpu=torch.cuda.get_device_name(),
        peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        manifest=str(args.manifest),
        ml_sharp_commit=commit,
    )
    summary_path.write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "failures"}, indent=2))
    if stats["failures"]:
        print(f"!! {len(stats['failures'])} source frames failed; see {summary_path}")


def cmd_scale(args: argparse.Namespace) -> None:
    """DL3DV metric scale: s = median(SHARP depth / COLMAP depth) at each scene's source frame."""
    import csv

    from sharp_repair.data import dl3dv, scale_align

    device = torch.device("cuda")
    data_root = Path(args.data_root).expanduser()
    scenes = args.scenes or dl3dv.list_scenes(data_root)
    out = Path(args.out)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {r["scene"] for r in csv.DictReader(f)}
    fields = [
        "scene",
        "src_frame",
        "n_frames",
        "n_missing",
        "W",
        "H",
        "f_px",
        "pp_offset_px",
        "n_points",
        "scale",
        "sharp_median_depth",
        "colmap_median_depth",
        "predict_s",
        "error",
    ]
    new = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    predictor = load_predictor(args.ckpt, device)
    renderer = GSplatRenderer(color_space="linearRGB")
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for i, scene in enumerate(scenes, 1):
            if scene in done:
                continue
            row = {"scene": scene}
            try:
                sc = dl3dv.load_scene_full(data_root, scene)
                fr = dl3dv.source_frame(sc)
                dl3dv.undistort_frames(data_root, scene, [fr.name])
                ob = sc.obs[fr.name]
                K = fr.K
                row.update(
                    src_frame=fr.name,
                    n_frames=len(sc.frames),
                    n_missing=len(sc.missing),
                    W=fr.W,
                    H=fr.H,
                    f_px=round(float(K[0, 0]), 3),
                    pp_offset_px=round(
                        float(max(abs(K[0, 2] - fr.W / 2), abs(K[1, 2] - fr.H / 2))), 2
                    ),
                )
                img = read_rgb(fr.image_path)
                gaussians, pred_s = timed(predict_image, predictor, img, float(K[0, 0]), device)
                _, alpha, depth = render(renderer, gaussians, np.eye(4), K, fr.W, fr.H)
                depth = np.where(alpha > 0.5, depth, 0.0)  # only trust well-covered pixels
                s = scale_align.median_depth_ratio(depth, ob.uv, ob.depth, args.min_points)
                u = np.clip(np.round(ob.uv[:, 0]).astype(int), 0, fr.W - 1)
                v = np.clip(np.round(ob.uv[:, 1]).astype(int), 0, fr.H - 1)
                ok = (ob.depth > 0) & (depth[v, u] > 0)
                row.update(
                    n_points=int(ok.sum()),
                    scale=round(s, 6),
                    predict_s=round(pred_s, 3),
                    sharp_median_depth=round(float(np.median(depth[v[ok], u[ok]])), 4),
                    colmap_median_depth=round(float(np.median(ob.depth[ok])), 4),
                )
            except Exception as e:  # keep going; the row records why
                row["error"] = repr(e)
            finally:
                gaussians = None
            w.writerow(row)
            f.flush()
            print(
                f"[{i}/{len(scenes)}] {scene[:10]} {row.get('src_frame')} scale={row.get('scale')} "
                f"n={row.get('n_points')} {row.get('error') or ''}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("smoke", help="one image with a known focal length")
    s.add_argument("--image", required=True)
    s.add_argument("--f-px", type=float, required=True, help="focal length in pixels at this size")
    s.add_argument("--out", required=True)
    s.add_argument("--save-ply", action="store_true")
    s.add_argument("--ckpt", default=DEFAULT_CKPT)
    s.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("pairs", help="every pair in a manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True, help="e.g. outputs/exp1_tnt/sharp")
    p.add_argument("--scenes", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--panels", type=int, default=20, help="write panel.jpg for the first N pairs")
    p.add_argument("--image-pattern", default=None, help=f"default per dataset: {IMAGE_PATTERNS}")
    p.add_argument("--strict", action="store_true", help="abort on intrinsics warnings or errors")
    p.add_argument("--no-ply", action="store_true", help="don't save per-source Gaussians")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.set_defaults(fn=cmd_pairs)

    c = sub.add_parser("scale", help="DL3DV: metric scale per scene from SHARP depth at the source")
    c.add_argument("--data-root", required=True)
    c.add_argument("--out", required=True, help="e.g. manifests/dl3dv_scales.csv (resumable)")
    c.add_argument("--scenes", nargs="*", default=None)
    c.add_argument("--min-points", type=int, default=50)
    c.add_argument("--ckpt", default=DEFAULT_CKPT)
    c.set_defaults(fn=cmd_scale)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

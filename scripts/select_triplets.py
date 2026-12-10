"""Select triplets (V1, V2, V3) for the three-view protocol from a pair manifest.

V2 and V3 are both targets of the scene's source V1 (rules in data/triplets.py, attribution in
masking/attribution.py). Per source frame: load its Gaussians once; for each V2 with a large
enough mask, tag the Gaussians carrying ``tag_mass`` of the rendered alpha in V2's mask; for each
V3 far enough from V2, render the tagged Gaussians' share of each pixel at V3 and measure how
much of V3's mask they cover.

Reads <sharp-dir>/<pair_id>/meta.json (for the source PLY) and
<masks-dir>/<pair_id>/mask_disocc.png.
Writes:
  <triplets>                      kept triplets, one JSON line each (data.triplets.Triplet)
  <out>/candidates.csv            every ordered (V2, V3) candidate with its numbers and the
                                  reason it was rejected (empty when kept)
  <out>/summary.md                counts per bin and per rejection reason
  <out>/_run_summary.json         parameters, attribution checks, failures
  <out>/panels/<triplet_id>.jpg   V2 GT | V2 mask | V3 GT | V3 mask (red) + tagged share (green)
                                  (--panels kept triplets, drawn at random; needs --data-root)
  <out>/_scenes/<scene>__<frame>.json  per-source results; makes the run resumable

Usage:
  python scripts/select_triplets.py --manifest manifests/dl3dv_v1.jsonl \\
      --sharp-dir outputs/exp1_dl3dv/sharp --masks-dir outputs/exp1_dl3dv/masks \\
      --out outputs/exp4_triplets/selection --triplets manifests/dl3dv_v1_triplets.jsonl \\
      [--data-root ~/data/dl3dv] [--per-v3 all|best] [--scenes ...] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sharp import IMAGE_PATTERNS, image_path, make_panel  # noqa: E402

from sharp_repair.baseline import render as R  # noqa: E402
from sharp_repair.data import cameras  # noqa: E402
from sharp_repair.data import triplets as tri  # noqa: E402
from sharp_repair.data.pairs import Pair, read_manifest  # noqa: E402
from sharp_repair.masking import attribution as attr  # noqa: E402
from sharp_repair.masking import forward_splat as fs  # noqa: E402
from sharp_repair.utils import paths  # noqa: E402
from sharp_repair.utils.io import load_yaml, read_rgb  # noqa: E402


def read_mask(masks_dir: Path, pair_id: str) -> np.ndarray:
    return np.asarray(Image.open(masks_dir / pair_id / paths.MASK_DISOCC)) > 127


def read_in_frustum(masks_dir: Path, pair_id: str) -> np.ndarray:
    """Mask pixels inside the source frustum (labels.png == DISOCC_IN_FRUSTUM): occlusion proper."""
    return np.asarray(Image.open(masks_dir / pair_id / "labels.png")) == fs.DISOCC_IN_FRUSTUM


def overlay(gt: np.ndarray, mask: np.ndarray, share: np.ndarray | None = None) -> np.ndarray:
    """Dim GT; mask in red; tagged share (where given) in green."""
    out = gt.astype(np.float32) * 0.5
    out[mask] = 0.4 * out[mask] + 0.6 * np.array([255, 0, 0], np.float32)
    if share is not None:
        g = np.clip(share, 0, 1)[..., None] * np.array([0, 255, 0], np.float32)
        out = np.maximum(out, 0.7 * g)
    return out.clip(0, 255).astype(np.uint8)


def process_source(
    group: list[Pair],
    sharp_dir: Path,
    masks_dir: Path,
    criteria: tri.TripletCriteria,
    device: torch.device,
) -> dict:
    """All candidate rows and V2 attribution checks for one source frame."""
    masks = {p.pair_id: read_mask(masks_dir, p.pair_id) for p in group}
    frac = {k: float(m.mean()) for k, m in masks.items()}
    # Share of each mask that is occlusion inside the source frustum, not beyond its border.
    in_fr = {p.pair_id: read_in_frustum(masks_dir, p.pair_id) for p in group}
    in_share = {k: float(in_fr[k].sum() / max(masks[k].sum(), 1)) for k in masks}
    cands = tri.candidate_views(group)
    rows, need = [], []
    for p2, p3, d in cands:
        reason = tri.rejection(d, frac[p2.pair_id], frac[p3.pair_id], 1.0, criteria)
        row = {
            "scene": p2.scene,
            "v1_frame": p2.src_frame,
            "pair_v2": p2.pair_id,
            "pair_v3": p3.pair_id,
            "bin_v2": p2.bin,
            "bin_v3": p3.bin,
            "translation_v1v2": p2.translation_m,
            "translation_v1v3": p3.translation_m,
            "dist_v2v3": d,
            "v2_mask_frac": frac[p2.pair_id],
            "v3_mask_frac": frac[p3.pair_id],
            "v2_mask_in_frustum": in_share[p2.pair_id],
            "v3_mask_in_frustum": in_share[p3.pair_id],
            "v3_tag_cover": None,
            "v3_tag_cover_in_frustum": None,
            "v3_share_mean": None,
            "v3_tag_in_mask": None,
            "reject": reason or "",
        }
        rows.append(row)
        if reason is None:
            need.append((row, p2, p3))

    v2_checks = {}
    if need:
        meta = json.loads((sharp_dir / group[0].pair_id / "meta.json").read_text())
        gaussians, _ = R.load_gaussians(sharp_dir / meta["gaussians_ply"], device)
        renderer = attr._renderer()
        tagged = {}
        try:
            for row, p2, p3 in need:
                if p2.pair_id not in tagged:
                    T2 = cameras.relative_extrinsics(p2.matrix("w2c_src"), p2.matrix("w2c_tgt"))
                    w, m_alpha = attr.mask_weights(
                        gaussians, T2, p2.matrix("K_tgt"), p2.W, p2.H, masks[p2.pair_id], renderer
                    )
                    tag = attr.tag_by_mass(w, criteria.tag_mass)
                    tagged[p2.pair_id] = tag
                    v2_checks[p2.pair_id] = {
                        "weight_sum": float(w.sum()),
                        "masked_alpha": m_alpha,
                        "n_weighted": int((w > 0).sum()),
                        "n_tagged": int(tag.sum()),
                    }
                T3 = cameras.relative_extrinsics(p3.matrix("w2c_src"), p3.matrix("w2c_tgt"))
                share, alpha = attr.render_share(
                    gaussians, tagged[p2.pair_id], T3, p3.matrix("K_tgt"), p3.W, p3.H, renderer
                )
                m3 = masks[p3.pair_id]
                row["v3_tag_cover"] = attr.tag_cover(share, m3, criteria.share_min)
                row["v3_tag_cover_in_frustum"] = (
                    attr.tag_cover(share, in_fr[p3.pair_id], criteria.share_min)
                    if in_fr[p3.pair_id].any()
                    else None
                )
                row["v3_share_mean"] = float(share[m3].mean())
                row["v3_tag_in_mask"] = attr.tag_in_mask(share, alpha, m3)
                row["reject"] = (
                    tri.rejection(
                        row["dist_v2v3"],
                        row["v2_mask_frac"],
                        row["v3_mask_frac"],
                        row["v3_tag_cover"],
                        criteria,
                    )
                    or ""
                )
        finally:
            gaussians = None
    return {"rows": rows, "v2_checks": v2_checks}


def panel_for(
    t: tri.Triplet, pairs: dict[str, Pair], sharp_dir, masks_dir, data_root, device, criteria, path
):
    p2, p3 = pairs[t.pair_v2], pairs[t.pair_v3]
    pattern = IMAGE_PATTERNS[p2.dataset]
    gt2 = read_rgb(image_path(data_root, pattern, t.scene, t.v2_frame))
    gt3 = read_rgb(image_path(data_root, pattern, t.scene, t.v3_frame))
    m2, m3 = read_mask(masks_dir, p2.pair_id), read_mask(masks_dir, p3.pair_id)
    meta = json.loads((sharp_dir / p2.pair_id / "meta.json").read_text())
    gaussians, _ = R.load_gaussians(sharp_dir / meta["gaussians_ply"], device)
    T2 = cameras.relative_extrinsics(p2.matrix("w2c_src"), p2.matrix("w2c_tgt"))
    T3 = cameras.relative_extrinsics(p3.matrix("w2c_src"), p3.matrix("w2c_tgt"))
    w, _ = attr.mask_weights(gaussians, T2, p2.matrix("K_tgt"), p2.W, p2.H, m2)
    share, _ = attr.render_share(
        gaussians, attr.tag_by_mass(w, criteria.tag_mass), T3, p3.matrix("K_tgt"), p3.W, p3.H
    )
    make_panel(
        [
            (f"V2 {t.v2_frame}", gt2),
            (f"V2 mask {t.v2_mask_frac:.1%}", overlay(gt2, m2)),
            (f"V3 {t.v3_frame}, {t.dist_v2v3:.2f} m from V2", gt3),
            (f"V3 mask, tagged cover {t.v3_tag_cover:.0%}", overlay(gt3, m3, share)),
        ],
        path,
    )


def summarize(df, kept: list[tri.Triplet], per_v3: str) -> str:
    import pandas as pd

    lines = [
        f"{len(df)} ordered (V2, V3) candidates over {df['scene'].nunique()} scenes; "
        f"{int((df['reject'] == '').sum())} pass the criteria; {len(kept)} triplets kept "
        f"(per_v3 = {per_v3}) over {len({t.scene for t in kept})} scenes.",
        "",
        "Rejections (first failing rule):",
        "",
    ]
    for reason, n in df["reject"].replace("", "kept").value_counts().items():
        lines.append(f"- {reason}: {n}")
    ids = {(t.pair_v2, t.pair_v3) for t in kept}
    k = df[[(a, b) in ids for a, b in zip(df["pair_v2"], df["pair_v3"], strict=True)]]
    k = k.rename(columns={"bin_v3": "bin"})
    if len(k):
        g = k.groupby("bin", dropna=False)
        t = pd.DataFrame(
            {
                "triplets": g.size(),
                "scenes": g["scene"].nunique(),
                "distinct V2": g["pair_v2"].nunique(),
                "V1-V3 (m)": g["translation_v1v3"].mean(),
                "V2-V3 (m)": g["dist_v2v3"].mean(),
                "V2 mask %": g["v2_mask_frac"].mean() * 100,
                "V3 mask %": g["v3_mask_frac"].mean() * 100,
                "tag cover": g["v3_tag_cover"].mean(),
                "V3 mask in frustum": g["v3_mask_in_frustum"].mean(),
                "tag cover in frustum": g["v3_tag_cover_in_frustum"].mean(),
            }
        )
        lines += [
            "",
            "Kept triplets by V1->V3 bin. 'In frustum' is the part of V3's mask inside the "
            "source frustum (labels.png == 1), i.e. occlusion rather than beyond the source's "
            "border:",
            "",
        ]
        lines += ["| bin | " + " | ".join(t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
        for b, r in t.iterrows():
            cells = [
                f"{int(v)}" if c in ("triplets", "scenes", "distinct V2") else f"{v:.2f}"
                for c, v in r.items()
            ]
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
        per_scene = k.groupby("scene").size()
        lines += [
            "",
            f"Triplets per scene: median {per_scene.median():.0f}, max {per_scene.max()}.",
        ]
    tested = df[df["v3_tag_cover"].notna()]
    if len(tested):
        lines += [
            "",
            f"Tag cover over the {len(tested)} candidates tested: quartiles "
            + ", ".join(f"{q:.2f}" for q in tested["v3_tag_cover"].quantile([0.25, 0.5, 0.75]))
            + f"; tagged alpha inside V3's mask: median {tested['v3_tag_in_mask'].median():.2f}.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sharp-dir", required=True, help="e.g. outputs/exp1_dl3dv/sharp")
    ap.add_argument("--masks-dir", required=True, help="e.g. outputs/exp1_dl3dv/masks")
    ap.add_argument("--out", required=True, help="e.g. outputs/exp4_triplets/selection")
    ap.add_argument("--triplets", required=True, help="e.g. manifests/dl3dv_v1_triplets.jsonl")
    ap.add_argument("--config", default="configs/eval/triplets.yaml")
    ap.add_argument("--per-v3", choices=("all", "best"), default=None, help="override config")
    ap.add_argument("--data-root", default=None, help="GT images, for panels only")
    ap.add_argument("--panels", type=int, default=20)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N source frames")
    ap.add_argument("--device", default="cuda", help="gsplat rendering needs CUDA")
    args = ap.parse_args()

    import pandas as pd

    cfg = load_yaml(args.config)
    criteria = tri.TripletCriteria.from_config(cfg)
    per_v3 = args.per_v3 or cfg.get("per_v3", "all")
    device = torch.device(args.device)
    sharp_dir, masks_dir, out = Path(args.sharp_dir), Path(args.masks_dir), Path(args.out)
    (out / "_scenes").mkdir(parents=True, exist_ok=True)

    pairs = read_manifest(args.manifest)
    if args.scenes:
        pairs = [p for p in pairs if p.scene in set(args.scenes)]
    groups: OrderedDict[tuple[str, str], list[Pair]] = OrderedDict()
    for p in pairs:
        groups.setdefault((p.scene, p.src_frame), []).append(p)
    if args.limit:
        groups = OrderedDict(list(groups.items())[: args.limit])

    failures, t_start = [], time.time()
    for gi, ((scene, src_frame), group) in enumerate(groups.items(), 1):
        f = out / "_scenes" / f"{scene}__{src_frame}.json"
        if f.exists():
            continue
        t0 = time.time()
        try:
            res = process_source(group, sharp_dir, masks_dir, criteria, device)
        except Exception as e:  # keep going; failures are listed in the summary
            failures.append({"scene": scene, "src_frame": src_frame, "error": repr(e)})
            print(f"!! {scene}/{src_frame}: {e!r}", flush=True)
            continue
        f.write_text(json.dumps(res))
        n_keep = sum(r["reject"] == "" for r in res["rows"])
        print(
            f"[{gi}/{len(groups)}] {scene[:10]}/{src_frame}: {len(res['rows'])} candidates, "
            f"{len(res['v2_checks'])} V2 attributed, {n_keep} pass, {time.time() - t0:.1f}s",
            flush=True,
        )

    rows, checks = [], {}
    for scene, src_frame in groups:
        f = out / "_scenes" / f"{scene}__{src_frame}.json"
        if f.exists():
            res = json.loads(f.read_text())
            rows += res["rows"]
            checks.update(res["v2_checks"])
    if not rows:
        raise SystemExit("No candidates")
    df = pd.DataFrame(rows)
    df.to_csv(out / "candidates.csv", index=False)

    by_id = {p.pair_id: p for p in pairs}
    kept = [
        tri.make_triplet(
            by_id[r.pair_v2],
            by_id[r.pair_v3],
            r.dist_v2v3,
            r.v2_mask_frac,
            r.v3_mask_frac,
            r.v3_tag_cover,
        )
        for r in df[df["reject"] == ""].itertuples()
    ]
    if per_v3 == "best":
        kept = tri.best_per_v3(kept)
    tri.write_triplets(kept, args.triplets)

    rel = [
        abs(c["weight_sum"] - c["masked_alpha"]) / max(c["masked_alpha"], 1e-9)
        for c in checks.values()
    ]
    stats = {
        "criteria": asdict(criteria),
        "per_v3": per_v3,
        "manifest": str(args.manifest),
        "sources": len(groups),
        "candidates": len(df),
        "kept": len(kept),
        "v2_attributed": len(checks),
        "attribution_rel_err_max": max(rel) if rel else None,
        "n_tagged_median": float(np.median([c["n_tagged"] for c in checks.values()]))
        if checks
        else None,
        "wall_s": round(time.time() - t_start, 1),
        "failures": failures,
    }
    (out / "_run_summary.json").write_text(json.dumps(stats, indent=2))
    md = summarize(df, kept, per_v3)
    md += (
        f"\nAttribution check: |sum of Gaussian weights - masked alpha| / masked alpha, max over "
        f"{len(checks)} V2 views: {stats['attribution_rel_err_max']:.1e}.\n"
        if rel
        else ""
    )
    (out / "summary.md").write_text(md)
    print(md)

    if args.data_root and kept:
        data_root = Path(args.data_root).expanduser()
        rng = np.random.default_rng(0)
        for i in rng.permutation(len(kept))[: args.panels]:
            t = kept[i]
            panel_for(
                t,
                by_id,
                sharp_dir,
                masks_dir,
                data_root,
                device,
                criteria,
                out / "panels" / f"{t.triplet_id}.jpg",
            )
    if failures:
        print(f"!! {len(failures)} source frames failed; see {out / '_run_summary.json'}")


if __name__ == "__main__":
    main()

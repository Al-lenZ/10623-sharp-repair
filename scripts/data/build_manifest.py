"""Build manifests/<dataset>.jsonl from a data config.

Usage: python scripts/data/build_manifest.py --data configs/data/tnt.yaml \
           --data-root ~/data/tnt --out manifests/tnt.jsonl
       python scripts/data/build_manifest.py --data configs/data/dl3dv.yaml \
           --data-root ~/data/dl3dv --scales manifests/dl3dv_scales.csv --out manifests/dl3dv.jsonl

Also writes <out>.stats.json with per-scene frame counts, metric scale and pair counts, and for
DL3DV <out minus .jsonl>_selection.csv: every scene's source frame and chosen targets.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sharp_repair.data import cameras, dl3dv, tnt
from sharp_repair.data.binning import assign_bin, bin_labels
from sharp_repair.data.pairs import Pair, make_pair_id, select_pairs, write_manifest
from sharp_repair.utils.io import load_yaml


def tnt_pairs(data_cfg: dict, data_root: Path, edges: list[float]) -> tuple[list[Pair], list[dict]]:
    pairs, stats = [], []
    for scene in data_cfg["scenes"]:
        try:
            sc = tnt.load_scene_full(data_root, scene, data_cfg.get("images_dir", "images"))
        except FileNotFoundError as e:
            print(f"!! skipping {scene}: {e}")
            stats.append({"scene": scene, "skipped": str(e)})
            continue
        by_name = {f.name: f for f in sc.frames}
        cand = select_pairs(sc.frames, data_cfg["pairs"])
        for src, tgt in cand:
            a, b = by_name[src], by_name[tgt]
            t_m = cameras.translation_distance(a.w2c, b.w2c)
            pairs.append(
                Pair(
                    pair_id=make_pair_id("tnt", scene, src, tgt),
                    dataset="tnt",
                    scene=scene,
                    src_frame=src,
                    tgt_frame=tgt,
                    K_src=a.K.tolist(),
                    K_tgt=b.K.tolist(),
                    w2c_src=a.w2c.tolist(),
                    w2c_tgt=b.w2c.tolist(),
                    scale=sc.scale,
                    translation_m=t_m,
                    bin=assign_bin(t_m, edges),
                    H=b.H,
                    W=b.W,
                )
            )
        stats.append(
            {
                "scene": scene,
                "frames": len(sc.frames),
                "official_poses": sc.n_official,
                "scale": round(sc.scale, 5),
                "align_rmse_m": round(sc.align_rmse_m, 5),
                "dropped_frames": sc.dropped,
                "candidate_pairs": len(cand),
                "W": sc.frames[0].W,
                "H": sc.frames[0].H,
            }
        )
    return pairs, stats


def dl3dv_pairs(
    data_cfg: dict, data_root: Path, edges: list[float], scales_csv: Path
) -> tuple[list[Pair], list[dict], list[dict]]:
    """One source per scene (the middle frame); per bin, the targets_per_bin frames with the
    highest co-visibility with the source. Translations use the scene's SHARP-depth scale."""
    with open(scales_csv) as f:
        scales = {r["scene"]: r for r in csv.DictReader(f)}
    k = int(data_cfg["pairs"]["targets_per_bin"])
    labels = bin_labels(edges)
    pairs, stats, selection = [], [], []
    for scene in dl3dv.list_scenes(data_root):
        row = scales.get(scene)
        if not row or row.get("error") or not row.get("scale"):
            reason = (row or {}).get("error") or "no scale row"
            print(f"!! skipping {scene[:10]}: {reason}")
            stats.append({"scene": scene, "skipped": reason})
            continue
        s = float(row["scale"])
        sc = dl3dv.load_scene_full(data_root, scene)
        src = dl3dv.source_frame(sc)
        if src.name != row["src_frame"]:
            raise ValueError(f"{scene}: source {src.name} != {row['src_frame']} in {scales_csv}")
        idx = {f.name: i for i, f in enumerate(sc.frames)}
        cands: dict[str, list[tuple[float, int, float, object]]] = {b: [] for b in labels}
        for f in sc.frames:
            if f.name == src.name:
                continue
            t_m = s * cameras.translation_distance(src.w2c, f.w2c)
            b = assign_bin(t_m, edges)
            if b is None:
                continue
            cov = dl3dv.covisibility(sc, src.name, f.name)
            # Rank: highest co-visibility, then nearest in the sequence.
            cands[b].append((-cov, abs(idx[f.name] - idx[src.name]), t_m, f))
        w2c_src = src.w2c.copy()
        w2c_src[:3, 3] *= s
        per_bin = {}
        for b in labels:
            chosen = sorted(cands[b], key=lambda c: (c[0], c[1]))[:k]
            per_bin[b] = {"candidates": len(cands[b]), "chosen": len(chosen)}
            for rank, (neg_cov, _, t_m, f) in enumerate(chosen, 1):
                w2c_tgt = f.w2c.copy()
                w2c_tgt[:3, 3] *= s  # COLMAP units -> meters (SHARP's depth scale)
                pairs.append(
                    Pair(
                        pair_id=make_pair_id("dl3dv", scene, src.name, f.name),
                        dataset="dl3dv",
                        scene=scene,
                        src_frame=src.name,
                        tgt_frame=f.name,
                        K_src=src.K.tolist(),
                        K_tgt=f.K.tolist(),
                        w2c_src=w2c_src.tolist(),
                        w2c_tgt=w2c_tgt.tolist(),
                        scale=s,
                        translation_m=t_m,
                        bin=b,
                        H=f.H,
                        W=f.W,
                    )
                )
                selection.append(
                    {
                        "scene": scene,
                        "src_frame": src.name,
                        "bin": b,
                        "rank": rank,
                        "tgt_frame": f.name,
                        "frame_offset": idx[f.name] - idx[src.name],
                        "translation_m": round(t_m, 4),
                        "covisibility": round(-neg_cov, 4),
                        "scale": s,
                    }
                )
        # images_4 is distorted; write undistorted copies of every frame a pair uses.
        dl3dv.undistort_frames(
            data_root,
            scene,
            [src.name] + [r["tgt_frame"] for r in selection if r["scene"] == scene],
        )
        stats.append(
            {
                "scene": scene,
                "frames": len(sc.frames),
                "missing": len(sc.missing),
                "src_frame": src.name,
                "scale": s,
                "W": src.W,
                "H": src.H,
                "per_bin": per_bin,
            }
        )
    return pairs, stats, selection


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--bins", default="configs/eval/bins.yaml")
    ap.add_argument("--data-root", default=None, help="defaults to raw_root in the data config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scales", default=None, help="DL3DV: CSV from run_sharp.py scale")
    args = ap.parse_args()

    data_cfg = load_yaml(args.data)
    edges = load_yaml(args.bins)["edges"]
    data_root = Path(args.data_root or data_cfg["raw_root"]).expanduser()
    if data_cfg["name"] == "dl3dv":
        if not args.scales:
            raise SystemExit("--scales is required for DL3DV (run run_sharp.py scale first)")
        pairs, stats, selection = dl3dv_pairs(data_cfg, data_root, edges, Path(args.scales))
        write_manifest(pairs, args.out)
        sel_path = Path(str(args.out).removesuffix(".jsonl") + "_selection.csv")
        with open(sel_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(selection[0]))
            w.writeheader()
            w.writerows(selection)
        Path(f"{args.out}.stats.json").write_text(json.dumps(stats, indent=2))
        n_scenes = sum("skipped" not in s for s in stats)
        print(f"{len(pairs)} pairs over {n_scenes} scenes -> {args.out}; selection -> {sel_path}")
        return
    if data_cfg["name"] != "tnt":
        raise NotImplementedError(f"build_manifest for {data_cfg['name']}")
    pairs, stats = tnt_pairs(data_cfg, data_root, edges)

    # Cap at min(max_pairs, #pairs) over the whole dataset (SHARP App. D), uniformly at random.
    max_pairs = data_cfg["pairs"]["max_pairs"]
    if len(pairs) > max_pairs:
        keep = np.random.default_rng(args.seed).choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[i] for i in sorted(keep)]
    write_manifest(pairs, args.out)

    for s in stats:
        if "skipped" in s:
            continue
        mine = [p for p in pairs if p.scene == s["scene"]]
        s["pairs"] = len(mine)
        s["translation_m_median"] = round(float(np.median([p.translation_m for p in mine])), 3)
        labels = [p.bin or "none" for p in mine]
        s["pairs_per_bin"] = {b: labels.count(b) for b in sorted(set(labels))}
    Path(f"{args.out}.stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{len(pairs)} pairs -> {args.out}")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

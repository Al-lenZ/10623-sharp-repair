"""Metric rows -> tables. This is the only code that turns rows into tables.

Rows: one per pair x condition x region (x sample, for generative conditions).
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

CONDITIONS = ("sharp", "inpaint2d", "colopt3d")
REGIONS = ("full", "disocc", "occl")  # see eval/regions.py


@dataclass
class MetricRow:
    pair_id: str
    dataset: str
    scene: str
    bin: str | None
    translation_m: float
    condition: str  # one of CONDITIONS
    region: str  # one of REGIONS
    sample: int = 0  # k for generative samples; 0 for deterministic conditions
    backbone: str = ""  # inpainting backbone name; "" for sharp
    coverage: float | None = None
    lpips_alex: float | None = None
    lpips_vgg: float | None = None
    dists: float | None = None
    psnr: float | None = None
    ssim: float | None = None
    # Masked regions only (eval/regions.py): lpips_* are the spatial map averaged in the region,
    # dists/ssim/nr_iqa are means over patches, *_comp score the whole-image composite.
    mask_frac: float | None = None
    n_patches: int | None = None
    lpips_alex_comp: float | None = None
    lpips_vgg_comp: float | None = None
    dists_comp: float | None = None
    nr_iqa: float | None = None

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"Unknown condition {self.condition!r}")
        if self.region not in REGIONS:
            raise ValueError(f"Unknown region {self.region!r}")


COLUMNS = [f.name for f in fields(MetricRow)]
METRIC_COLUMNS = [
    "coverage",
    "dists",
    "lpips_alex",
    "lpips_vgg",
    "psnr",
    "ssim",
    "mask_frac",
    "n_patches",
    "lpips_alex_comp",
    "lpips_vgg_comp",
    "dists_comp",
    "nr_iqa",
]
HIGHER_IS_BETTER = {"psnr", "ssim", "nr_iqa"}


def append_rows(rows: list[MetricRow], path: str | Path) -> None:
    """Append rows to a metrics CSV, writing the header if the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerows(asdict(r) for r in rows)


def per_bin_table(csv_paths: list[str | Path]):
    """Mean metrics grouped by (dataset, condition, backbone, region, bin), plus pair counts."""
    import pandas as pd

    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    df["bin"] = df["bin"].fillna("none")
    df["backbone"] = df["backbone"].fillna("")
    keys = ["dataset", "condition", "backbone", "region", "bin"]
    cols = [c for c in METRIC_COLUMNS if c in df]
    out = df.groupby(keys)[cols].mean()
    out.insert(0, "pairs", df.groupby(keys)["pair_id"].nunique())
    return out.reset_index()


def replication_table(csv_path: str | Path, paper: dict):
    """Per-scene and overall T&T numbers next to the paper's (DISTS 0.122, LPIPS 0.421)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[(df["condition"] == "sharp") & (df["region"] == "full")]
    per_scene = df.groupby("scene")[METRIC_COLUMNS].mean()
    per_scene.insert(0, "pairs", df.groupby("scene")["pair_id"].nunique())
    overall = df[METRIC_COLUMNS].mean().to_frame("Overall").T
    overall.insert(0, "pairs", df["pair_id"].nunique())
    paper_row = pd.DataFrame(
        {"pairs": [None], "dists": [paper.get("dists")], "lpips_alex": [paper.get("lpips")]},
        index=["Paper"],
    )
    return pd.concat([paper_row, overall, per_scene])


def cluster_bootstrap_ci(
    values, clusters, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """(mean, lo, hi): the pair-weighted mean and a percentile CI from resampling clusters
    (scenes) with replacement, since pairs of one scene are not independent."""
    import numpy as np
    import pandas as pd

    v = pd.Series(np.asarray(values, float), index=np.asarray(clusters))
    if v.empty:
        return float("nan"), float("nan"), float("nan")
    g = v.groupby(level=0)
    sums, counts = g.sum().to_numpy(), g.size().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    a = (1 - level) / 2
    return float(v.mean()), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def per_pair(df, metric: str):
    """One value per (condition, backbone, region, pair): the mean over samples."""
    keys = ["condition", "backbone", "region", "pair_id", "scene", "bin"]
    return df.groupby(keys, dropna=False)[metric].mean().reset_index()


def paired_table(
    df,
    metric: str,
    region: str,
    base: str = "sharp",
    n_boot: int = 2000,
    seed: int = 0,
    base_backbone: str | None = None,
):
    """Per bin (and "all"): each condition minus ``base`` on the same pairs, the mean difference
    with a scene-bootstrap 95% CI, and the win rate (share of pairs where the condition is
    better; ties, e.g. empty masks, count as not better). With ``base_backbone``, the reference
    is that backbone of ``base`` (e.g. an inpainting baseline) and the others are compared to it."""
    import pandas as pd

    pp = per_pair(df[df["region"] == region], metric).dropna(subset=[metric])
    is_ref = pp["condition"] == base
    if base_backbone is not None:
        is_ref &= pp["backbone"] == base_backbone
    ref = pp[is_ref].set_index("pair_id")[metric]
    sign = 1 if metric in HIGHER_IS_BETTER else -1
    rows = []
    for (cond, bb), g in pp[~is_ref].groupby(["condition", "backbone"]):
        g = g.set_index("pair_id")
        common = g.index.intersection(ref.index)
        g = g.loc[common]
        diff = g[metric] - ref.loc[common]
        for b in [*sorted(g["bin"].dropna().unique()), "all"]:
            sel = diff.index if b == "all" else g.index[g["bin"] == b]
            d = diff.loc[sel]
            mean, lo, hi = cluster_bootstrap_ci(d, g.loc[sel, "scene"], n_boot, seed)
            rows.append(
                dict(
                    condition=cond,
                    backbone=bb,
                    region=region,
                    metric=metric,
                    bin=b,
                    pairs=len(d),
                    scenes=g.loc[sel, "scene"].nunique(),
                    base=ref.loc[sel].mean(),
                    value=g.loc[sel, metric].mean(),
                    diff=mean,
                    ci_lo=lo,
                    ci_hi=hi,
                    win_rate=float((sign * d > 0).mean()),
                )
            )
    return pd.DataFrame(rows)


def best_of_k_table(df, metric: str, region: str):
    """For conditions with several samples: per bin, the mean over pairs of the mean and of the
    best sample (lowest, or highest for higher-is-better metrics), with the sample count."""
    import pandas as pd

    d = df[(df["region"] == region)].dropna(subset=[metric])
    keys = ["condition", "backbone", "pair_id", "bin"]
    g = d.groupby(keys)[metric]
    best = g.max() if metric in HIGHER_IS_BETTER else g.min()
    t = pd.DataFrame({"mean_of_k": g.mean(), "best_of_k": best, "k": g.size()}).reset_index()
    t = t[t["k"] > 1]
    out = []
    for (cond, bb), gg in t.groupby(["condition", "backbone"]):
        for b in [*sorted(gg["bin"].dropna().unique()), "all"]:
            sel = gg if b == "all" else gg[gg["bin"] == b]
            out.append(
                dict(
                    condition=cond,
                    backbone=bb,
                    region=region,
                    metric=metric,
                    bin=b,
                    pairs=len(sel),
                    k=int(sel["k"].max()),
                    mean_of_k=sel["mean_of_k"].mean(),
                    best_of_k=sel["best_of_k"].mean(),
                )
            )
    return pd.DataFrame(out)

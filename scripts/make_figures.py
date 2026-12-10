"""Metric vs. translation plots (one panel per metric; per-pair dots, per-bin means).

Usage: python scripts/make_figures.py outputs/exp1_dl3dv/metrics.csv \
           --out outputs/exp1_dl3dv/figures
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from sharp_repair.utils.io import load_yaml  # noqa: E402

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DOT, MEAN = "#86b6ef", "#1c5cab"  # one hue: light step for pairs, dark step for bin means
PANELS = [("lpips_alex", "LPIPS (AlexNet)"), ("dists", "DISTS")]


def metric_vs_translation(df: pd.DataFrame, edges: list[float], title: str, path: Path) -> None:
    df = df[(df.translation_m >= edges[0]) & (df.translation_m < edges[-1])]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 3.8), facecolor=SURFACE)
    centers = [(lo + hi) / 2 for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    for ax, (col, label) in zip(axes, PANELS, strict=True):
        ax.set_facecolor(SURFACE)
        ax.scatter(df["translation_m"], df[col], s=10, color=DOT, alpha=0.6, linewidths=0)
        means = [
            df[(df.translation_m >= lo) & (df.translation_m < hi)][col].mean()
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
        ax.plot(
            centers,
            means,
            color=MEAN,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=3,
        )
        for x, m in zip(centers, means, strict=True):
            ax.annotate(
                f"{m:.3f}",
                (x, m),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                color=INK,
                fontsize=9,
            )
        for e in edges[1:-1]:
            ax.axvline(e, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)), alpha=0.6)
        ax.set_title(label, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Camera translation (m)", color=INK_2, fontsize=9)
        ax.set_xlim(edges[0], edges[-1])
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(
        0.01, 0.005, "Dots: pairs. Line: bin means (lower is better).", color=INK_2, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--bins", default="configs/eval/bins.yaml")
    ap.add_argument("--title", default="SHARP (Condition 1) vs camera translation")
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    df = df[(df["condition"] == "sharp") & (df["region"] == "full")]
    edges = load_yaml(args.bins)["edges"]
    out = Path(args.out) / "metric_vs_translation.png"
    metric_vs_translation(df, edges, args.title, out)
    print(out)


if __name__ == "__main__":
    main()

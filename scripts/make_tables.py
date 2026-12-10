"""Turn metrics CSVs into per-bin tables (via eval.aggregate), as markdown: one table per CSV.

Each CSV is one scoring rule (metrics.csv = alpha-masked, metrics_allpixels.csv = all pixels), and
their rows share keys, so they are never pooled into one table.

Usage: python scripts/make_tables.py outputs/exp1_dl3dv/metrics.csv [more.csv ...] [--out table.md]

With --paired, the CSVs are pooled instead (they must come from the same scoring rule, e.g. the
metrics_<condition>.csv files of scripts/score_regions.py) and each condition is compared with
SHARP on the same pairs: mean difference, scene-bootstrap 95% CI and win rate per bin, plus
mean-of-K vs best-of-K for conditions with several samples.
"""

import argparse
from pathlib import Path

import pandas as pd

from sharp_repair.eval import aggregate

COLS = ["pairs", "coverage", "dists", "lpips_alex", "lpips_vgg", "psnr", "ssim"]


def per_bin_markdown(csv_paths: list[str]) -> str:
    t = aggregate.per_bin_table(csv_paths)
    head = ["dataset", "condition", "backbone", "region", "bin"]
    lines = ["| " + " | ".join(head + COLS) + " |", "|---" * (len(head) + len(COLS)) + "|"]
    for _, r in t.iterrows():
        cells = [str(r[h]) for h in head]
        for c in COLS:
            v = r[c]
            if pd.isna(v):
                cells.append("—")
            else:
                cells.append(
                    str(int(v)) if c == "pairs" else f"{v:.2f}" if c == "psnr" else f"{v:.3f}"
                )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def paired_markdown(
    csv_paths: list[str], metrics: list[str], regions: list[str], base_backbone: str | None = None
) -> str:
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    df["backbone"] = df["backbone"].fillna("")
    out = []
    for region in regions:
        for metric in metrics:
            if metric not in df or df.loc[df["region"] == region, metric].isna().all():
                continue
            if base_backbone is not None:
                d = df[df["condition"] != "sharp"]
                t = aggregate.paired_table(
                    d, metric, region, "inpaint2d", base_backbone=base_backbone
                )
                ref = f"inpaint2d ({base_backbone})"
            else:
                t, ref = aggregate.paired_table(df, metric, region), "SHARP"
            if t.empty:
                continue
            arrow = "higher" if metric in aggregate.HIGHER_IS_BETTER else "lower"
            out += [
                f"#### {metric}, region {region} ({arrow} is better): condition − {ref}",
                "",
                "| condition | bin | pairs | scenes | ref | value | diff [95% CI] | win rate |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for _, r in t.iterrows():
                name = r["condition"] + (f" ({r['backbone']})" if r["backbone"] else "")
                out.append(
                    f"| {name} | {r['bin']} | {r['pairs']} | {r['scenes']} | {r['base']:.3f} | "
                    f"{r['value']:.3f} | {r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | "
                    f"{r['win_rate']:.2f} |"
                )
            b = aggregate.best_of_k_table(df, metric, region)
            if not b.empty:
                out += [
                    "",
                    "| condition | bin | pairs | K | mean of K | best of K |",
                    "|---" * 6 + "|",
                ]
                for _, r in b.iterrows():
                    name = r["condition"] + (f" ({r['backbone']})" if r["backbone"] else "")
                    out.append(
                        f"| {name} | {r['bin']} | {r['pairs']} | {r['k']} | {r['mean_of_k']:.3f} | "
                        f"{r['best_of_k']:.3f} |"
                    )
            out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default=None, help="write the markdown here as well as to stdout")
    ap.add_argument("--paired", action="store_true", help="pool CSVs; condition − SHARP tables")
    ap.add_argument("--metrics", default="lpips_alex,dists,lpips_vgg,psnr,nr_iqa")
    ap.add_argument("--regions", default="disocc,occl,full")
    ap.add_argument("--base-backbone", default=None, help="compare to this inpaint2d backbone")
    args = ap.parse_args()
    if args.paired:
        md = paired_markdown(
            args.csv, args.metrics.split(","), args.regions.split(","), args.base_backbone
        )
    else:
        md = "\n".join(f"### {Path(c).name}\n\n" + per_bin_markdown([c]) for c in args.csv)
    print(md)
    if args.out:
        Path(args.out).write_text(md)


if __name__ == "__main__":
    main()

"""Tables for Experiment 4 (scripts/run_exp4.py output): each fill vs the floor at held-out V3,
and the share of the oracle's gain each fill achieves (gap closed).

Per triplet, a condition's value is the mean over its samples. Differences are condition − floor on
the same triplets with a 95% CI from resampling scenes, and the win rate. Gap closed is
(floor − cond) / (floor − oracle) on means, with the CI from the same scene resampling (it is
unstable when the oracle barely beats the floor, so read it with the oracle row).

Usage: python scripts/exp4_tables.py outputs/exp4_triplets/color_opt [--out tables.md]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BINS = ["0.00-0.25", "0.25-0.50", "0.50-1.00", "all"]
HIGHER = {"psnr", "ssim"}


def per_triplet(df: pd.DataFrame, region: str, metric: str) -> pd.DataFrame:
    d = df[df.region == region]
    t = d.groupby(["triplet_id", "scene", "bin", "condition"])[metric].mean().unstack("condition")
    return t.reset_index()


def boot(t: pd.DataFrame, fn, n_boot=2000, seed=0):
    scenes = t.scene.unique()
    groups = {s: g for s, g in t.groupby("scene")}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(scenes, len(scenes))
        vals.append(fn(pd.concat([groups[s] for s in pick])))
    return float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))


def tables(
    df: pd.DataFrame, metrics=("lpips_alex", "dists", "psnr"), regions=("disocc", "occl", "full")
):
    rows = []
    conds = [
        c
        for c in ("sharp", "telea", "ours", "oracle", "second_view", "second_view_raw")
        if c in set(df.condition)
    ]
    for region in regions:
        for metric in metrics:
            t = per_triplet(df, region, metric).dropna(subset=["floor"])
            sign = 1 if metric in HIGHER else -1
            for b in BINS:
                tb = t if b == "all" else t[t.bin == b]
                if tb.empty:
                    continue
                for c in conds:
                    d = (tb[c] - tb["floor"]).dropna()
                    lo, hi = boot(tb.dropna(subset=[c]), lambda x, c=c: (x[c] - x["floor"]).mean())
                    row = dict(
                        region=region,
                        metric=metric,
                        bin=b,
                        condition=c,
                        triplets=len(d),
                        scenes=tb.scene.nunique(),
                        floor=tb["floor"].mean(),
                        value=tb[c].mean(),
                        diff=d.mean(),
                        ci_lo=lo,
                        ci_hi=hi,
                        win_rate=float((sign * d > 0).mean()),
                    )
                    if c in ("telea", "ours", "second_view", "second_view_raw") and "oracle" in tb:
                        # second_view can exceed 100%: it also corrects geometry

                        def gap(x, c=c):
                            den = x["floor"].mean() - x["oracle"].mean()
                            return (x["floor"].mean() - x[c].mean()) / den if den else np.nan

                        tc = tb.dropna(subset=[c])
                        row["gap_closed"] = gap(tc)
                        row["gap_lo"], row["gap_hi"] = boot(tc, gap)
                    rows.append(row)
    return pd.DataFrame(rows)


def geometry_table(
    df: pd.DataFrame, metrics=("lpips_alex", "dists", "psnr"), regions=("disocc", "occl", "full")
) -> pd.DataFrame:
    """second view − oracle on the same triplets: both get the real V2 pixels and the same
    optimization, so the difference is what replacing the geometry adds (midway Sec. 4)."""
    rows = []
    svs = [c for c in ("second_view", "second_view_raw") if c in set(df.condition)]
    if "oracle" not in set(df.condition):
        return pd.DataFrame(rows)
    for sv in svs:
        for region in regions:
            for metric in metrics:
                t = per_triplet(df, region, metric).dropna(subset=[sv, "oracle"])
                sign = 1 if metric in HIGHER else -1
                for b in BINS:
                    tb = t if b == "all" else t[t.bin == b]
                    if tb.empty:
                        continue
                    d = tb[sv] - tb["oracle"]
                    lo, hi = boot(tb, lambda x, sv=sv: (x[sv] - x["oracle"]).mean())
                    rows.append(
                        dict(
                            condition=sv,
                            region=region,
                            metric=metric,
                            bin=b,
                            triplets=len(d),
                            oracle=tb["oracle"].mean(),
                            value=tb[sv].mean(),
                            diff=d.mean(),
                            ci_lo=lo,
                            ci_hi=hi,
                            win_rate=float((sign * d > 0).mean()),
                        )
                    )
    return pd.DataFrame(rows)


def geometry_markdown(g: pd.DataFrame) -> str:
    if g.empty:
        return ""
    out = ["#### Geometry: second view − oracle at V3 (same pixels in V2's mask, new geometry)", ""]
    out += [
        "| condition | region | metric | bin | triplets | oracle | value | diff [95% CI] | win |"
    ]
    out += ["|---|---|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        out.append(
            f"| {r.condition} | {r.region} | {r.metric} | {r.bin} | {r.triplets} | "
            f"{r.oracle:.3f} | {r.value:.3f} | {r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
            f"{r.win_rate:.2f} |"
        )
    return "\n".join(out) + "\n"


def markdown(t: pd.DataFrame) -> str:
    out = []
    for (region, metric), g in t.groupby(["region", "metric"], sort=False):
        better = "higher" if metric in HIGHER else "lower"
        out += [
            f"#### {metric}, region {region} at V3 ({better} is better): condition − floor",
            "",
            "| condition | bin | triplets | floor | value | diff [95% CI] | win rate "
            "| gap closed [95% CI] |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, r in g.iterrows():
            gc = ""
            if not pd.isna(r.get("gap_closed", np.nan)):
                gc = f"{r.gap_closed:.0%} [{r.gap_lo:.0%}, {r.gap_hi:.0%}]"
            out.append(
                f"| {r.condition} | {r.bin} | {r.triplets} | {r.floor:.3f} | {r.value:.3f} | "
                f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.win_rate:.2f} | {gc} |"
            )
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = Path(args.run_dir)
    t = tables(pd.read_csv(d / "metrics.csv"))
    df = pd.read_csv(d / "metrics.csv")
    geo = geometry_table(df)
    md = markdown(t) + "\n" + geometry_markdown(geo)
    fit = pd.read_csv(d / "fit.csv")
    fs = fit.groupby("condition")[["v2_psnr_mask", "v1_psnr"]].mean().round(2)
    md += "\n#### Fit (mean over V2 views, dB)\n\n"
    md += "| condition | V2 PSNR in mask | V1 PSNR |\n|---|---|---|\n"
    md += "".join(f"| {c} | {r.v2_psnr_mask:.2f} | {r.v1_psnr:.2f} |\n" for c, r in fs.iterrows())
    if "sv_scale" in fit:
        cols = ["sv_scale", "sv_scale_iqr", "sv_dropped", "sv_added", "sv_added_in_front_of_v1"]
        cols += ["sv_v2_psnr_mask_before", "sv_v1_psnr_before", "v2_psnr_mask", "v1_psnr"]
        md += "\n#### Second view swap, per V2 view: median [p10, p90] (PSNR in dB)\n\n"
        md += "| condition | " + " | ".join(cols) + " |\n" + "|---" * (len(cols) + 1) + "|\n"
        for c, sv in fit[fit.condition.str.startswith("second_view")].groupby("condition"):
            q = sv[[k for k in cols if k in sv]].quantile([0.5, 0.1, 0.9])
            cells = [
                f"{q.loc[0.5, k]:.4g} [{q.loc[0.1, k]:.3g}, {q.loc[0.9, k]:.3g}]" if k in q else ""
                for k in cols
            ]
            md += f"| {c} | " + " | ".join(cells) + " |\n"
    print(md)
    out = Path(args.out or d / "tables.md")
    out.write_text(md)
    t.to_csv(out.with_suffix(".csv"), index=False)
    if not geo.empty:
        geo.to_csv(out.with_name(out.stem + "_geometry.csv"), index=False)
    (out.with_suffix(".json")).write_text(
        json.dumps(
            {
                f"{r.region}|{r.metric}|{r.bin}|{r.condition}": [
                    r["diff"],
                    r.ci_lo,
                    r.ci_hi,
                    r.win_rate,
                    r.get("gap_closed", None),
                    r.get("gap_lo", None),
                    r.get("gap_hi", None),
                    r.floor,
                    r.value,
                ]
                for _, r in t.iterrows()
            },
            default=lambda x: None if pd.isna(x) else float(x),
        )
    )


if __name__ == "__main__":
    main()

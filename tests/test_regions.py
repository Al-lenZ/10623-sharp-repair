"""Masked-region scoring, diversity, KID and the paired statistics, on cases with known answers."""

import numpy as np
import pandas as pd
import pytest
import torch

from sharp_repair.eval import aggregate, diversity, masked, regions
from sharp_repair.eval.kid import kid

H, W = 192, 256
RULE = regions.PatchRule(size=128, stride=64, min_frac=0.1)


def image(seed: int) -> torch.Tensor:
    return torch.rand(1, 3, H, W, generator=torch.Generator().manual_seed(seed))


def smooth() -> torch.Tensor:
    """Gradients: a structured GT, so noise in a region is a large perceptual error."""
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    return torch.stack([xx, yy, 0.5 * (xx + yy)])[None]


def right_strip(width: int) -> torch.Tensor:
    m = torch.zeros(1, 1, H, W, dtype=torch.bool)
    m[..., W - width :] = True
    return m


def test_patch_grid_reaches_the_borders():
    assert regions._starts(540, 128, 64) == [0, 64, 128, 192, 256, 320, 384, 412]
    assert regions._starts(960, 128, 64)[-1] == 832  # 960 - 128 is on the grid already
    # A 13-px strip at the right border fills 13/128 >= 10% of the border-flush patches only.
    origins = regions.patch_origins(right_strip(13), RULE)
    assert origins and all(x == W - 128 for _, x in origins)
    assert {y for y, _ in origins} == {0, 64}
    assert regions.patch_origins(right_strip(12), RULE) == []


def test_region_masks_from_labels():
    labels = np.array([[0, 1, 2, 3]])
    assert regions.region_mask(labels, "disocc").tolist() == [[False, True, True, False]]
    assert regions.region_mask(labels, "occl").tolist() == [[False, True, False, False]]


def test_masked_psnr_known_value():
    gt = torch.full((1, 3, 8, 8), 0.5)
    pred = gt.clone()
    mask = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    mask[..., :2, :] = True
    pred[:, :, :2] += 0.1  # error 0.1 inside the mask only
    pred[:, :, 6:] = 0.0  # large error outside, ignored
    assert masked.masked_psnr(pred, gt, mask).item() == pytest.approx(20.0, abs=1e-3)


@pytest.mark.parametrize("width", [40])
def test_errors_outside_the_region_do_not_count(width):
    gt = image(0)
    mask = right_strip(width)
    pred = torch.where(mask, gt, image(1))  # wrong everywhere except the region
    sc, pc, pg = regions.score_region(pred, gt, mask, RULE)
    assert sc["lpips_alex"] == pytest.approx(0, abs=1e-6)
    assert sc["lpips_alex_comp"] == pytest.approx(0, abs=1e-6)
    assert sc["dists"] == pytest.approx(0, abs=1e-4)
    assert sc["psnr"] > 100
    assert sc["n_patches"] == len(pc) == len(pg) == 2
    assert torch.equal(pc, pg)


def test_errors_inside_the_region_count_and_are_not_diluted():
    gt = smooth()
    small, large = right_strip(16), right_strip(96)
    noisy = image(1)
    s_small, *_ = regions.score_region(torch.where(small, noisy, gt), gt, small, RULE)
    s_large, *_ = regions.score_region(torch.where(large, noisy, gt), gt, large, RULE)
    assert s_small["lpips_alex"] > 0.5 and s_large["lpips_alex"] > 0.5
    # The whole-image composite scales with the region's area; the in-region score does not.
    assert s_large["lpips_alex_comp"] > 3 * s_small["lpips_alex_comp"]
    assert s_large["lpips_alex"] < 2 * s_small["lpips_alex"]


def test_diversity_known_answers():
    gt = image(0)
    mask = right_strip(64)
    same = torch.cat([gt, gt, gt])
    assert diversity.mean_pairwise_lpips(same, mask).item() == pytest.approx(0, abs=1e-6)
    assert diversity.pixel_variance(same, mask).item() == pytest.approx(0, abs=1e-12)
    two = torch.cat([torch.zeros(1, 3, H, W), torch.ones(1, 3, H, W)])
    assert diversity.pixel_variance(two, mask).item() == pytest.approx(0.25)
    differ = torch.cat([smooth(), torch.where(mask, image(1), smooth())])
    assert diversity.mean_pairwise_lpips(differ, mask).item() > 0.5


def test_kid_same_vs_shifted_distribution():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(600, 64, generator=g), torch.randn(600, 64, generator=g)
    same, _, n = kid(a, b, subset_size=500, subsets=20)
    shifted, _, _ = kid(a + 1.0, b, subset_size=500, subsets=20)
    assert n == 500
    assert abs(same) < 0.05 * shifted
    assert shifted > 0


def test_cluster_bootstrap_ci():
    mean, lo, hi = aggregate.cluster_bootstrap_ci([1.0] * 6, list("aabbcc"))
    assert mean == lo == hi == 1.0
    vals = np.r_[np.zeros(20), np.ones(20)]
    clusters = np.r_[["a"] * 20, ["b"] * 20]
    mean, lo, hi = aggregate.cluster_bootstrap_ci(vals, clusters, n_boot=500)
    assert mean == 0.5 and lo == 0.0 and hi == 1.0  # two clusters: the CI spans both
    iid_mean, iid_lo, iid_hi = aggregate.cluster_bootstrap_ci(vals, np.arange(40), n_boot=500)
    assert iid_hi - iid_lo < 0.5


def _rows(cond, backbone, values, sample=0, metric="lpips_alex"):
    return [
        dict(
            pair_id=f"p{i}",
            scene=f"s{i // 2}",
            bin="0.00-0.25",
            condition=cond,
            backbone=backbone,
            region="disocc",
            sample=sample,
            **{metric: v},
        )
        for i, v in enumerate(values)
    ]


def test_paired_table_signs_and_win_rate():
    df = pd.DataFrame(
        _rows("sharp", "", [0.5, 0.5, 0.5, 0.5]) + _rows("inpaint2d", "sd15", [0.4, 0.4, 0.4, 0.6])
    )
    t = aggregate.paired_table(df, "lpips_alex", "disocc", n_boot=200)
    row = t[t["bin"] == "all"].iloc[0]
    assert row["diff"] == pytest.approx(-0.05) and row["win_rate"] == 0.75 and row["pairs"] == 4
    assert row["scenes"] == 2
    df = pd.DataFrame(
        _rows("sharp", "", [20, 20], metric="psnr")
        + _rows("inpaint2d", "sd15", [21, 19], metric="psnr")
    )
    row = aggregate.paired_table(df, "psnr", "disocc", n_boot=200).iloc[-1]
    assert row["win_rate"] == 0.5  # higher is better for PSNR


def test_paired_table_averages_samples_and_best_of_k():
    df = pd.DataFrame(
        _rows("sharp", "", [0.5, 0.5])
        + _rows("inpaint2d", "sd15", [0.3, 0.7], sample=0)
        + _rows("inpaint2d", "sd15", [0.5, 0.5], sample=1)
    )
    row = aggregate.paired_table(df, "lpips_alex", "disocc", n_boot=100).iloc[-1]
    assert row["value"] == pytest.approx(0.5)  # mean over samples per pair, then over pairs
    b = aggregate.best_of_k_table(df, "lpips_alex", "disocc").iloc[-1]
    assert (
        b["k"] == 2
        and b["mean_of_k"] == pytest.approx(0.5)
        and b["best_of_k"] == pytest.approx(0.4)
    )


def test_paired_table_against_an_inpainting_baseline():
    df = pd.DataFrame(
        _rows("sharp", "", [0.5, 0.5])
        + _rows("inpaint2d", "sd15", [0.6, 0.6])
        + _rows("inpaint2d", "sd15_ctx", [0.4, 0.7])
    )
    t = aggregate.paired_table(
        df, "lpips_alex", "disocc", "inpaint2d", n_boot=100, base_backbone="sd15"
    )
    rows = t[t["bin"] == "all"].set_index("backbone")
    assert set(rows.index) == {"sd15_ctx", ""}  # every non-reference row, SHARP included
    assert rows.loc["sd15_ctx", "diff"] == pytest.approx(-0.05)
    assert rows.loc["sd15_ctx", "win_rate"] == 0.5
    assert rows.loc["", "diff"] == pytest.approx(-0.1)  # SHARP vs the baseline

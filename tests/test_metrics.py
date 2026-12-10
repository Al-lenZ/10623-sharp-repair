"""Metric sanity checks from the plan (SHARP paper Table 2 pattern)."""

import pytest
import torch

from sharp_repair.eval import masked, metrics


def _image(seed=0, size=128):
    g = torch.Generator().manual_seed(seed)
    # Smooth-ish image so a 1% shift is a small perceptual change.
    low = torch.rand(1, 3, size // 8, size // 8, generator=g)
    return torch.nn.functional.interpolate(low, size=(size, size), mode="bilinear")


@pytest.mark.parametrize("fn", [metrics.dists, lambda a, b: metrics.lpips(a, b, "alex")])
def test_identical_images_score_zero(fn):
    x = _image()
    assert fn(x, x).item() == pytest.approx(0.0, abs=1e-4)


def test_one_percent_shift_hurts_psnr_more_than_dists():
    x = _image()
    shifted = torch.roll(x, shifts=max(1, x.shape[-1] // 100), dims=-1)
    assert metrics.psnr(shifted, x).item() < 30
    assert metrics.dists(shifted, x).item() < 0.1


def test_noise_gives_high_lpips():
    x = _image()
    noise = torch.rand_like(x)
    assert metrics.lpips(noise, x, "alex").item() > 0.5


def test_composite_uses_gt_outside_mask():
    pred, gt = torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8)
    mask = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    mask[..., :4, :] = True
    out = masked.composite(pred, gt, mask)
    assert out[..., :4, :].eq(0).all() and out[..., 4:, :].eq(1).all()


def test_fill_uncovered_copies_gt():
    pred, gt = torch.zeros(1, 3, 4, 4), torch.ones(1, 3, 4, 4)
    alpha = torch.zeros(1, 1, 4, 4)
    assert masked.fill_uncovered(pred, gt, alpha).eq(1).all()

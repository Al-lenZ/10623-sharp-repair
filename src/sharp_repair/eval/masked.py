"""Region-restricted metrics. All three conditions must use the same rule."""

from __future__ import annotations

import torch


def fill_uncovered(pred: torch.Tensor, gt: torch.Tensor, alpha: torch.Tensor, thresh: float = 0.01):
    """Copy GT into pred where alpha < thresh, so uncovered pixels contribute zero."""
    return torch.where(alpha < thresh, gt, pred)


def composite(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Prediction inside the mask, GT outside; then score with any full-image metric."""
    return torch.where(mask, pred, gt)


@torch.no_grad()
def masked_psnr(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """PSNR over the masked pixels only (all channels). mask: (B, 1, H, W) bool."""
    m = mask.expand_as(pred).to(pred.dtype)
    mse = (((pred - gt) ** 2) * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-12))


@torch.no_grad()
def spatial_lpips_in_mask(
    pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, net: str = "alex"
) -> torch.Tensor:
    """Spatial LPIPS map averaged inside the mask (cross-check)."""
    from sharp_repair.eval.metrics import _lpips_model

    lp_map = _lpips_model(net, pred.device, spatial=True)(pred * 2 - 1, gt * 2 - 1)
    m = mask.to(lp_map.dtype)
    return (lp_map * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1)

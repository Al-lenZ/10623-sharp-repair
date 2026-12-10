"""Full-image metrics. Images are float tensors in [0, 1], shape (B, 3, H, W), at GT resolution.

Every function returns one score per image, shape (B,).
"""

from __future__ import annotations

from functools import cache

import torch

# Metric networks are built once per (net, device) and kept in eval mode.


@cache
def _lpips_model(net: str, device: torch.device, spatial: bool = False) -> torch.nn.Module:
    import lpips as lpips_pkg

    return lpips_pkg.LPIPS(net=net, spatial=spatial, verbose=False).eval().to(device)


@cache
def _dists_model(device: torch.device) -> torch.nn.Module:
    from DISTS_pytorch import DISTS

    return DISTS().eval().to(device)


@torch.no_grad()
def lpips(pred: torch.Tensor, gt: torch.Tensor, net: str = "alex") -> torch.Tensor:
    """LPIPS (lpips package; inputs rescaled to [-1, 1]). net in {"alex", "vgg"}."""
    return _lpips_model(net, pred.device)(pred * 2 - 1, gt * 2 - 1).flatten()


@torch.no_grad()
def dists(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """DISTS (official DISTS_pytorch), at the input resolution (no 256-px resize)."""
    return _dists_model(pred.device)(pred, gt, batch_average=False).flatten()


@torch.no_grad()
def psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    mse = ((pred - gt) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-12))


@torch.no_grad()
def ssim(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    from torchmetrics.functional.image import structural_similarity_index_measure

    return structural_similarity_index_measure(pred, gt, data_range=1.0, reduction="none")

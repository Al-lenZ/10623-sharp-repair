"""KID (Binkowski et al., 2018) between predicted and GT patches of the disoccluded regions.

Features are Inception-v3 pool features (torchmetrics' FID/KID network, inputs resized to
299 internally). KID is the unbiased polynomial-kernel MMD^2, averaged over random subsets.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import torch


@cache
def _inception(device: torch.device):
    from torchmetrics.image.fid import NoTrainInceptionV3

    return NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).eval().to(device)


@torch.no_grad()
def inception_features(patches: torch.Tensor, batch: int = 128) -> torch.Tensor:
    """patches: (N, 3, h, w) float in [0, 1] -> (N, 2048) float32 on CPU."""
    if len(patches) == 0:
        return torch.zeros(0, 2048)
    net = _inception(patches.device)
    out = []
    for i in range(0, len(patches), batch):
        x = (patches[i : i + batch].clamp(0, 1) * 255).round().to(torch.uint8)
        out.append(net(x).reshape(len(x), -1).float().cpu())
    return torch.cat(out)


def kid(
    fake: torch.Tensor,
    real: torch.Tensor,
    subset_size: int = 1000,
    subsets: int = 100,
    seed: int = 0,
) -> tuple[float, float, int]:
    """(mean, std, subset size used) of KID over random subsets of both feature sets."""
    from torchmetrics.image.kid import poly_mmd

    n = min(subset_size, len(fake), len(real))
    if n < 2:
        return float("nan"), float("nan"), n
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(subsets):
        f = fake[torch.from_numpy(rng.choice(len(fake), n, replace=False))].double()
        r = real[torch.from_numpy(rng.choice(len(real), n, replace=False))].double()
        vals.append(float(poly_mmd(f, r)))
    return float(np.mean(vals)), float(np.std(vals)), n

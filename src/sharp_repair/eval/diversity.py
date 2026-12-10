"""Sample diversity among K completions of the same mask.

The completions agree outside the mask (all equal the render there), so both measures are
restricted to the mask, with the same pixel rule as the masked LPIPS (eval/regions.py).
"""

from __future__ import annotations

import itertools

import torch

from sharp_repair.eval import masked, metrics


def _as_mask(mask: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return mask.reshape(1, 1, *like.shape[-2:]).to(like.device, torch.bool)


@torch.no_grad()
def mean_pairwise_lpips(
    samples: torch.Tensor, mask: torch.Tensor | None = None, net: str = "alex"
) -> torch.Tensor:
    """samples: (K, 3, H, W). Mean LPIPS over all K*(K-1)/2 pairs.

    With a mask, each pair is scored by its spatial LPIPS map averaged inside the mask.
    """
    k = len(samples)
    if k < 2:
        raise ValueError("need at least two samples")
    vals = []
    for i, j in itertools.combinations(range(k), 2):
        a, b = samples[i : i + 1], samples[j : j + 1]
        if mask is None:
            vals.append(metrics.lpips(a, b, net))
        else:
            vals.append(masked.spatial_lpips_in_mask(a, b, _as_mask(mask, a), net))
    return torch.cat(vals).mean()


@torch.no_grad()
def pixel_variance(samples: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-pixel variance across samples (mean over channels), averaged inside the mask."""
    var = samples.var(0, unbiased=False).mean(0)  # (H, W)
    m = mask.reshape(var.shape).to(var.device, torch.bool)
    return var[m].mean() if m.any() else var.new_tensor(float("nan"))

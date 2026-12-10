"""Disoccluded regions and how they are scored (docs/conventions.md, "Masked metrics").

Regions come from the mask stage's ``labels.png`` (0 observed, 1 disoccluded, 2 disoccluded
outside the source frustum, 3 uncovered):

- ``disocc``: labels 1 and 2, i.e. ``mask_disocc.png``.
- ``occl``: label 1 only, occlusion inside the source frustum (no border strips).

Every mask touches both image borders, so a bounding-box crop is the whole image and a
whole-image score of the composite is diluted by the mask's area. Instead:

- LPIPS: the spatial LPIPS map of the composite (prediction inside the region, GT outside),
  averaged over the region's pixels.
- DISTS, SSIM, KID and the no-reference score: on ``size``-px patches of the composite, on a grid
  with ``stride`` plus patches flush with the right and bottom borders, keeping those whose
  region fraction is at least ``min_frac``.
- PSNR: over the region's pixels.
The whole-image composite LPIPS/DISTS are kept as secondary ``*_comp`` columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sharp_repair.eval import masked, metrics

REGION_LABELS = {"disocc": (1, 2), "occl": (1,)}


@dataclass(frozen=True)
class PatchRule:
    size: int = 128
    stride: int = 64
    min_frac: float = 0.1

    @classmethod
    def from_config(cls, cfg: dict) -> PatchRule:
        p = cfg.get("patches", {})
        return cls(int(p.get("size", 128)), int(p.get("stride", 64)), float(p.get("min_frac", 0.1)))


def region_mask(labels: np.ndarray, region: str) -> np.ndarray:
    """(H, W) bool mask of a region from a labels image."""
    return np.isin(labels, REGION_LABELS[region])


def _starts(n: int, size: int, stride: int) -> list[int]:
    s = list(range(0, n - size + 1, stride))
    if s and s[-1] != n - size:
        s.append(n - size)  # flush with the border, so edge strips are reachable
    return s


def patch_origins(mask: torch.Tensor, rule: PatchRule) -> list[tuple[int, int]]:
    """Top-left corners of the patches whose masked fraction is at least ``rule.min_frac``."""
    H, W = mask.shape[-2:]
    m = mask.reshape(H, W).float()
    out = []
    for y in _starts(H, rule.size, rule.stride):
        for x in _starts(W, rule.size, rule.stride):
            if m[y : y + rule.size, x : x + rule.size].mean() >= rule.min_frac:
                out.append((y, x))
    return out


def crop(x: torch.Tensor, origins: list[tuple[int, int]], size: int) -> torch.Tensor:
    """(1, C, H, W) -> (N, C, size, size), one crop per origin."""
    return torch.cat([x[..., y : y + size, x0 : x0 + size] for y, x0 in origins])


@torch.no_grad()
def score_region(
    pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, rule: PatchRule, nr_fn=None
) -> tuple[dict[str, float | None], torch.Tensor, torch.Tensor]:
    """Score one region. pred/gt: (1, 3, H, W) in [0, 1] (uncovered pixels already filled);
    mask: (1, 1, H, W) bool, non-empty.

    Returns (scores, composite patches, GT patches); the patches feed KID.
    """
    comp = masked.composite(pred, gt, mask)
    origins = patch_origins(mask, rule)
    out: dict[str, float | None] = {
        "mask_frac": float(mask.float().mean()),
        "n_patches": len(origins),
        "lpips_alex": masked.spatial_lpips_in_mask(comp, gt, mask, "alex").item(),
        "lpips_vgg": masked.spatial_lpips_in_mask(comp, gt, mask, "vgg").item(),
        "psnr": masked.masked_psnr(comp, gt, mask).item(),
        "lpips_alex_comp": metrics.lpips(comp, gt, "alex").item(),
        "lpips_vgg_comp": metrics.lpips(comp, gt, "vgg").item(),
        "dists_comp": metrics.dists(comp, gt).item(),
        "dists": None,
        "ssim": None,
        "nr_iqa": None,
    }
    if not origins:
        empty = pred.new_zeros((0, 3, rule.size, rule.size))
        return out, empty, empty
    pc, pg = crop(comp, origins, rule.size), crop(gt, origins, rule.size)
    out["dists"] = float(torch.cat([metrics.dists(a, b) for a, b in _batches(pc, pg)]).mean())
    out["ssim"] = float(metrics.ssim(pc, pg).mean())
    if nr_fn is not None:
        out["nr_iqa"] = float(torch.cat([nr_fn(a) for a, _ in _batches(pc, pc)]).mean())
    return out, pc, pg


def _batches(a: torch.Tensor, b: torch.Tensor, n: int = 64):
    for i in range(0, len(a), n):
        yield a[i : i + n], b[i : i + n]

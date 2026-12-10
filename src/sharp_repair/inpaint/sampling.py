"""Repeated sampling of the same mask for diversity measurement."""

from __future__ import annotations

import hashlib

import torch

from sharp_repair.inpaint.blended_ldm import InpaintResult, blended_inpaint


def pair_seed(pair_id: str, seed: int = 0) -> int:
    """Base seed for one pair, so pairs do not share noise; stable across runs and machines."""
    return int(hashlib.sha256(f"{pair_id}:{seed}".encode()).hexdigest()[:8], 16)


def sample_k(
    backbone, image, mask, k: int, seed: int = 0, batch_size: int | None = None, **kwargs
) -> InpaintResult:
    """Return k completions using seeds seed, seed+1, ..., seed+k-1.

    Sample j's noise depends only on seed+j, not on k or the batch size, so the first samples
    of a K=8 run match a K=2 run with the same seed: exactly on CPU, and up to GPU numerics
    that vary with the batch size (Exp 3 vs Exp 2: mean 0.02/255, max 6/255 per pixel).
    """
    bs = int(batch_size or backbone.config.get("batch_size", k))
    gens = [torch.Generator(device=backbone.device).manual_seed(seed + j) for j in range(k)]
    parts = [
        blended_inpaint(backbone, image, mask, gens[i : i + bs], **kwargs) for i in range(0, k, bs)
    ]
    return InpaintResult(
        images=torch.cat([p.images for p in parts]),
        raw=torch.cat([p.raw for p in parts]),
        gen_mask=parts[0].gen_mask,
    )

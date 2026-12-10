"""Fills of V2's disocclusion mask for Experiment 4 (the target of the shared color optimization).

All fills are sRGB float (H, W, 3) in [0, 1] and equal the render outside the mask; only the
mask is used as supervision, so outside values do not matter, but keeping them makes panels
comparable.

- ``telea_fill``: OpenCV's fast-marching inpainting of the render (the classical baseline).
- ``oracle_fill``: the real V2 photo, colour-matched to the render first. SHARP's colours differ
  from the photo by a global shift (exposure, white balance), which color-only repair from one
  source cannot learn; the per-channel affine match removes it, so the oracle is the ceiling for
  the content, not for the global colour.
"""

from __future__ import annotations

import numpy as np


def affine_color_match(
    src: np.ndarray, ref: np.ndarray, fit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel least squares ref ~ a * src + b over pixels where ``fit`` is True.

    src, ref: (H, W, 3) float. Returns (a, b), each (3,). Falls back to identity with < 2 pixels
    or a constant channel."""
    a, b = np.ones(3), np.zeros(3)
    if fit.sum() < 2:
        return a, b
    for c in range(3):
        x, y = src[..., c][fit].astype(np.float64), ref[..., c][fit].astype(np.float64)
        vx = x.var()
        if vx < 1e-12:
            continue
        a[c] = ((x - x.mean()) * (y - y.mean())).mean() / vx
        b[c] = y.mean() - a[c] * x.mean()
    return a, b


def oracle_fill(
    photo: np.ndarray, render: np.ndarray, mask: np.ndarray, covered: np.ndarray
) -> tuple[np.ndarray, dict]:
    """The photo inside ``mask``, affine-matched to the render on covered pixels outside it.

    photo, render: (H, W, 3) float in [0, 1]; mask, covered: (H, W) bool.
    Returns (fill, info) with the fitted gains and offsets."""
    fit = covered & ~mask
    a, b = affine_color_match(photo, render, fit)
    matched = np.clip(photo * a + b, 0.0, 1.0)
    fill = np.where(mask[..., None], matched, render)
    return fill, {
        "gain": a.round(4).tolist(),
        "offset": b.round(4).tolist(),
        "fit_px": int(fit.sum()),
    }


def telea_fill(render: np.ndarray, mask: np.ndarray, radius: int = 5) -> np.ndarray:
    """OpenCV Telea inpainting of ``mask`` in the render. render: (H, W, 3) float in [0, 1]."""
    import cv2

    u8 = (np.clip(render, 0, 1) * 255).round().astype(np.uint8)
    out = cv2.inpaint(u8, mask.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    out = out.astype(np.float32) / 255
    return np.where(mask[..., None], out, render)

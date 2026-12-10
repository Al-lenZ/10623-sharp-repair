"""Exp 4 "second view" condition: SHARP on V2's photo replaces the Gaussians in V2's mask.

V1's Gaussians are in V1's camera frame at SHARP's depth scale for V1 (the manifest poses are
metric at that scale). SHARP on V2 gives Gaussians in V2's camera frame at its own depth scale, so:

1. Scale: ``s = median(d1 / d2)`` over pixels both renders cover well (alpha > 0.5) and that are
   outside V2's disocclusion mask, where d1 is V1's Gaussians rendered at V2 (the pair's
   ``depth.npy``) and d2 is V2's Gaussians rendered at V2 itself. The new surface then meets the
   old one where they overlap.
2. Pose: with the viewmat ``T = [R | t]`` from V1's camera to V2's (``x2 = R x1 + t``), a V2-SHARP
   point ``y`` maps to ``x1 = R^T (s y - t)``: the affine map ``[s R^T | -R^T t]``.
3. Swap: drop the V1 Gaussians that carry ``tag_mass`` of the rendered alpha in V2's mask (the tags
   triplet selection uses) and add the V2 Gaussians that carry ``tag_mass`` of V2's own render in
   the same mask.
4. Filter (``second_view``; ``second_view_raw`` skips it): drop added Gaussians whose centre lies
   in V1's frustum, where V1's render is covered (alpha > 0.5), more than ``tol`` nearer than V1's
   rendered depth. Those would cover content V1 observed: on smoke V2s the unfiltered swap cost
   2-4 dB of V1 PSNR, of which removing V1's tagged Gaussians was < 0.3 dB.

The result then gets the oracle's Step 3 (real V2 pixels in the mask plus the V1 anchor), so
second view vs oracle differs only in geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ScaleFit:
    scale: float
    n_px: int  # pixels used
    iqr: float  # interquartile range of the per-pixel ratios / scale (spread, relative)


def depth_scale(
    depth_ref: np.ndarray,
    alpha_ref: np.ndarray,
    depth_new: np.ndarray,
    alpha_new: np.ndarray,
    exclude: np.ndarray,
    alpha_min: float = 0.5,
    min_px: int = 500,
) -> ScaleFit:
    """Median of ``depth_ref / depth_new`` over pixels covered in both (alpha > alpha_min), with
    positive finite depth, and not in ``exclude`` (V2's mask). Raises if fewer than ``min_px``."""
    ok = (
        (np.asarray(alpha_ref) > alpha_min)
        & (np.asarray(alpha_new) > alpha_min)
        & ~np.asarray(exclude, dtype=bool)
        & np.isfinite(depth_ref)
        & np.isfinite(depth_new)
        & (depth_ref > 0)
        & (depth_new > 0)
    )
    n = int(ok.sum())
    if n < min_px:
        raise ValueError(f"only {n} pixels for the depth scale (< {min_px})")
    r = np.asarray(depth_ref, dtype=np.float64)[ok] / np.asarray(depth_new, dtype=np.float64)[ok]
    s = float(np.median(r))
    q1, q3 = np.percentile(r, [25, 75])
    return ScaleFit(scale=s, n_px=n, iqr=float((q3 - q1) / s))


def v2_to_v1_transform(T_v1_to_v2: np.ndarray, scale: float) -> np.ndarray:
    """3x4 affine map from V2-SHARP coordinates to V1's frame: ``[s R^T | -R^T t]``."""
    T = np.asarray(T_v1_to_v2, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    return np.concatenate([scale * R.T, (-R.T @ t)[:, None]], 1)


def in_front_of_view(
    points: np.ndarray,
    K: np.ndarray,
    alpha: np.ndarray,
    depth: np.ndarray,
    alpha_min: float = 0.5,
    tol: float = 0.1,
) -> np.ndarray:
    """bool (N,): points (camera frame of this view) that project inside the image onto a covered
    pixel (alpha > alpha_min) and lie more than ``tol`` (relative) nearer than its depth."""
    x = np.asarray(points, dtype=np.float64)
    H, W = alpha.shape
    z = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = x @ np.asarray(K, dtype=np.float64).T
        u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    inside = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(np.nan_to_num(u), 0, W - 1).astype(int)
    vi = np.clip(np.nan_to_num(v), 0, H - 1).astype(int)
    return inside & (alpha[vi, ui] > alpha_min) & (z < (1 - tol) * depth[vi, ui])


def subset(gaussians, keep: torch.Tensor):
    """Gaussians (batch 1) restricted to ``keep`` (N,) bool."""
    return type(gaussians)(*(f[:, keep] for f in gaussians))


def concat(a, b):
    """Gaussians a followed by b (batch 1)."""
    return type(a)(*(torch.cat([fa, fb.to(fa)], 1) for fa, fb in zip(a, b, strict=True)))


def swap_in(g1, drop1: torch.Tensor, g2_in_v1):
    """V1's Gaussians without ``drop1``, plus the (already transformed) V2 Gaussians."""
    return concat(subset(g1, ~drop1), g2_in_v1)

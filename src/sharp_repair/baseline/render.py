"""Render SHARP Gaussians at a target pose.

Use ``GSplatRenderer(color_space="linearRGB")`` so the output comes back as sRGB.
Target extrinsics: ``T = w2c_tgt @ inv(w2c_src)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sharp_repair.data import cameras


def load_gaussians(path: str | Path, device: str | torch.device = "cuda"):
    """Load a SHARP PLY saved by run_sharp.py; returns (Gaussians3D on device, color_space).

    ``load_ply`` converts sRGB colours to linear, so the color space is linearRGB in practice.
    """
    from sharp.utils.gaussians import load_ply

    gaussians, meta = load_ply(Path(path))
    return gaussians.to(torch.device(device)), meta.color_space


@torch.no_grad()
def render(
    gaussians, T: np.ndarray, K: np.ndarray, W: int, H: int, renderer=None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render at viewmat T (source camera -> render camera): sRGB uint8, alpha, z-depth."""
    if renderer is None:
        from sharp.utils.gsplat import GSplatRenderer

        renderer = GSplatRenderer(color_space="linearRGB")
    dev = gaussians.mean_vectors.device
    out = renderer(
        gaussians,
        extrinsics=torch.as_tensor(T, dtype=torch.float32, device=dev)[None],
        intrinsics=torch.as_tensor(cameras.k_to_4x4(K), dtype=torch.float32, device=dev)[None],
        image_width=W,
        image_height=H,
    )
    # The renderer doesn't clamp; out-of-gamut values would wrap in uint8.
    color = (out.color[0].clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8)
    return color.cpu().numpy(), out.alpha[0, 0].cpu().numpy(), out.depth[0, 0].cpu().numpy()


def render_at_target(gaussians, pair, device: str = "cuda", renderer=None):
    """Return (color, alpha, depth) rendered at the pair's target camera.

    Note the order: alpha before depth, as in ``render`` and run_sharp.py.
    """
    T = cameras.relative_extrinsics(pair.matrix("w2c_src"), pair.matrix("w2c_tgt"))
    return render(gaussians, T, pair.matrix("K_tgt"), pair.W, pair.H, renderer)


def render_source(gaussians, pair, renderer=None):
    """(color, alpha, depth) at the source camera itself (identity pose)."""
    return render(gaussians, np.eye(4), pair.matrix("K_src"), pair.W, pair.H, renderer)

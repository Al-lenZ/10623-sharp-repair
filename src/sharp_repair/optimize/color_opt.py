"""Optimize only Gaussian colors against inpainted views.

Positions, scales, rotations, opacities and the number of Gaussians stay fixed.

Loss (midway eq. 2). Every term is a ``ColorView``:

    sum_v  w_v * mean over p in M_v of |R_v(c)(p) - I_v(p)|

The fill terms are the target views with their disocclusion masks and inpainted images. The
anchor term is one more view: the source camera (identity pose), the source photo, no mask,
weight lambda.

Colors are linear RGB, as ``load_ply`` returns them. ``GSplatRenderer(color_space="linearRGB")``
converts its output to sRGB, so targets are sRGB images in [0, 1] and are compared directly.
After each Adam step the colors are clamped to [0, 1].

Defaults come from the oracle runs on DL3DV triplets (real V2 pixels as the fill, scored at the
held-out V3): 25 steps with lambda = 3 for the anchor. Longer runs overfit V2 and make V3 worse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sharp_repair.data import cameras


@dataclass
class ColorView:
    """One loss term: render at (T, K), compare with ``target`` inside ``mask``."""

    T: np.ndarray  # 4x4 viewmat, source camera -> this view (identity for the source view)
    K: np.ndarray  # 3x3 intrinsics, pixels
    target: torch.Tensor  # (3, H, W) sRGB in [0, 1], on the Gaussians' device
    mask: torch.Tensor | None = None  # (H, W) float {0, 1}; None means the whole image
    weight: float = 1.0
    name: str = ""


def _renderer():
    from sharp.utils.gsplat import GSplatRenderer

    return GSplatRenderer(color_space="linearRGB")


def render_colors(gaussians, colors: torch.Tensor, T, K, W: int, H: int, renderer=None):
    """Render with ``colors`` swapped in. Differentiable; returns (3, H, W) sRGB, unclamped."""
    renderer = renderer or _renderer()
    dev = gaussians.mean_vectors.device
    out = renderer(
        gaussians._replace(colors=colors),
        extrinsics=torch.as_tensor(T, dtype=torch.float32, device=dev)[None],
        intrinsics=torch.as_tensor(cameras.k_to_4x4(K), dtype=torch.float32, device=dev)[None],
        image_width=W,
        image_height=H,
    )
    return out.color[0]


def view_loss(img: torch.Tensor, view: ColorView) -> torch.Tensor:
    """Mean L1 over the view's mask (or the whole image)."""
    err = (img - view.target).abs()
    if view.mask is None:
        return err.mean()
    return (err * view.mask).sum() / (3 * view.mask.sum().clamp(min=1))


def optimize_colors(
    gaussians,
    views: list[ColorView],
    steps: int = 25,
    lr: float = 0.01,
    log_every: int = 25,
    callback=None,
):
    """Return (Gaussians with updated colors, loss log); all other parameters unchanged.

    The log is a list of (step, total loss, [per-view loss]) every ``log_every`` steps.
    ``callback(step, gaussians)``, if given, is called at the same steps after the update, with
    the current colors (detached); use it to watch held-out views during optimization.
    """
    renderer = _renderer()
    colors = gaussians.colors.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([colors], lr=lr)
    log = []
    with torch.enable_grad():
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            terms = []
            for v in views:
                H, W = v.target.shape[-2:]
                img = render_colors(gaussians, colors, v.T, v.K, W, H, renderer)
                terms.append(v.weight * view_loss(img, v))
            loss = torch.stack(terms).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                colors.clamp_(0.0, 1.0)
            if (step + 1) % log_every == 0 or step == steps - 1:
                log.append((step + 1, loss.item(), [t.item() for t in terms]))
                if callback is not None:
                    callback(step + 1, gaussians._replace(colors=colors.detach()))
    return gaussians._replace(colors=colors.detach()), log

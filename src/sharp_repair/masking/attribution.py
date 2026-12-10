"""Which Gaussians render a mask, and where those Gaussians show up in another view.

Used for triplet selection (``data/triplets.py``). Rendering is linear in the colours:
``C(p) = sum_i w_i(p) c_i`` with ``w_i(p) = T_i(p) alpha_i(p)`` (transmittance times opacity
after the 2D falloff). So

- the gradient of ``sum_p M(p) C(p)`` with respect to ``c_i`` is ``sum_p M(p) w_i(p)``: how much
  of the mask's rendered alpha Gaussian ``i`` carries, for all Gaussians in one backward pass;
- rendering per-Gaussian scalars ``v_i`` as colours gives ``sum_i w_i(p) v_i``; divided by the
  alpha, that is the share of pixel ``p`` carried by Gaussians with ``v_i = 1``.

Both use ``GSplatRenderer(color_space="sRGB")`` (no colour conversion) and a black background, so
the colour channels are exactly these sums. Needs CUDA (gsplat).
"""

from __future__ import annotations

import numpy as np
import torch

from sharp_repair.data import cameras


def _renderer():
    from sharp.utils.gsplat import GSplatRenderer

    return GSplatRenderer(color_space="sRGB", background_color="black")


def _render(
    gaussians, colors: torch.Tensor, T: np.ndarray, K: np.ndarray, W: int, H: int, renderer
):
    dev = gaussians.mean_vectors.device
    return renderer(
        gaussians._replace(colors=colors),
        extrinsics=torch.as_tensor(T, dtype=torch.float32, device=dev)[None],
        intrinsics=torch.as_tensor(cameras.k_to_4x4(K), dtype=torch.float32, device=dev)[None],
        image_width=W,
        image_height=H,
    )


def mask_weights(
    gaussians, T: np.ndarray, K: np.ndarray, W: int, H: int, mask: np.ndarray, renderer=None
) -> tuple[torch.Tensor, float]:
    """Per-Gaussian alpha carried inside ``mask`` at viewmat ``T``.

    Returns ``(w, masked_alpha)``: ``w`` (N,) with ``w_i = sum_{p in mask} w_i(p)``, and
    ``sum_{p in mask} alpha(p)`` from the same render. The two agree, ``w.sum() == masked_alpha``,
    up to float error (a check that the attribution is complete).
    """
    renderer = renderer or _renderer()
    dev = gaussians.mean_vectors.device
    colors = torch.zeros_like(gaussians.colors, requires_grad=True)
    m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=dev)
    with torch.enable_grad():
        out = _render(gaussians, colors, T, K, W, H, renderer)
        (out.color[0, 0] * m).sum().backward()
    w = colors.grad[0, :, 0].detach()
    return w, float((out.alpha[0, 0].detach() * m).sum())


def tag_by_mass(w: torch.Tensor, mass: float) -> torch.Tensor:
    """bool (N,): the fewest Gaussians whose weights sum to at least ``mass`` of the total."""
    tag = torch.zeros_like(w, dtype=torch.bool)
    total = float(w.sum())
    if total <= 0:
        return tag
    order = torch.argsort(w, descending=True)
    csum = torch.cumsum(w[order].double(), 0)
    k = int(
        torch.searchsorted(csum, torch.tensor([mass * total], dtype=csum.dtype, device=csum.device))
    )
    tag[order[: min(k + 1, len(w))]] = True
    return tag


@torch.no_grad()
def render_share(
    gaussians, tagged: torch.Tensor, T: np.ndarray, K: np.ndarray, W: int, H: int, renderer=None
) -> tuple[np.ndarray, np.ndarray]:
    """Share of each pixel's alpha carried by the ``tagged`` Gaussians, and the alpha itself.

    Returns ``(share, alpha)``, (H, W) float arrays; share is 0 where alpha < 1e-6.
    """
    renderer = renderer or _renderer()
    v = tagged.to(gaussians.colors.dtype)[None, :, None].expand_as(gaussians.colors).contiguous()
    out = _render(gaussians, v, T, K, W, H, renderer)
    alpha = out.alpha[0, 0]
    share = torch.where(alpha > 1e-6, out.color[0, 0] / alpha.clamp_min(1e-6), 0.0)
    return share.clamp(0, 1).cpu().numpy(), alpha.cpu().numpy()


def tag_cover(share: np.ndarray, mask: np.ndarray, share_min: float) -> float:
    """Fraction of ``mask`` pixels where tagged Gaussians carry >= ``share_min`` of the alpha."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    return float((share[mask] >= share_min).mean())


def tag_in_mask(share: np.ndarray, alpha: np.ndarray, mask: np.ndarray) -> float:
    """Of the tagged Gaussians' rendered alpha in this view, the fraction inside ``mask``.

    A diagnostic: Gaussians that were hidden from V1 should mostly land in V3's mask too.
    """
    a = share * alpha
    total = float(a.sum())
    return float(a[np.asarray(mask, dtype=bool)].sum() / total) if total > 0 else float("nan")

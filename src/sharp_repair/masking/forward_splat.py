"""Forward-splat source pixels into the target view and z-test them against the target depth.

Step 1 of the proposal. A target pixel is *disoccluded* when it is covered by some Gaussian
(rendered alpha >= ``alpha_min``) but no source pixel lands on it at the depth the target render
shows there. How it works:

1. Every source pixel is lifted to 3D with SHARP's source-view depth (the identity render).
   Each pixel is splatted as ``s x s`` sub-samples, so a surface that the target sees magnified
   leaves no cracks; ``s`` is chosen from the largest spread between the projections of
   neighbouring source pixels. Inside a 2x2 block of depth-continuous pixels the sub-sample depth
   is bilinear in inverse depth (exact for planes). Across a depth edge every sub-sample keeps
   its own pixel's depth, so the warp tears at occlusion boundaries instead of bridging the
   foreground and the background.
2. Each sub-sample lands on one target pixel. The target's rendered depth is the z-buffer: the
   sample observes that pixel only if its depth lies within ``depth_tol`` (relative) of the
   target depth, taken as the min..max over a ``depth_window`` neighbourhood so that blended
   depths along target edges do not reject both sides. Samples behind the target surface are
   hidden by it: the target sees something nearer that the source never saw (e.g. the side of a
   box, which background samples would otherwise mark as observed). Samples in front of it are
   flying pixels from blended source edges.
3. ``mask = covered & ~observed``.

All geometry is OpenCV convention with pixel centres at integer + 0.5 (as in gsplat), and
``T_src_to_tgt = w2c_tgt @ inv(w2c_src)`` (the viewmat SHARP's Gaussians are rendered with).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

# Label values for ``DisocclusionResult.labels()`` (saved as labels.png by run_masks.py).
OBSERVED, DISOCC_IN_FRUSTUM, DISOCC_OUT_OF_FRUSTUM, UNCOVERED = 0, 1, 2, 3


@dataclass
class DisocclusionResult:
    mask: np.ndarray  # bool (H, W): covered and not observed -- mask_disocc.png
    observed: np.ndarray  # bool (H, W): some source sample passed the depth test here
    covered: np.ndarray  # bool (H, W): target alpha >= alpha_min
    in_src_frustum: np.ndarray | None  # bool (H, W): target surface projects into the source image
    zbuf: np.ndarray  # float (H, W): nearest splatted source depth, inf where nothing landed
    warped: np.ndarray | None  # uint8 (H, W, 3): source colour of an observing sample, else 0
    supersample: int  # s, sub-samples per source pixel along each axis
    magnification: float  # largest projected spacing of neighbouring source pixels, in px

    def labels(self) -> np.ndarray:
        """uint8 (H, W): OBSERVED, DISOCC_IN_FRUSTUM, DISOCC_OUT_OF_FRUSTUM or UNCOVERED."""
        lab = np.full(self.mask.shape, OBSERVED, np.uint8)
        if self.in_src_frustum is None:
            lab[self.mask] = DISOCC_IN_FRUSTUM
        else:
            lab[self.mask & self.in_src_frustum] = DISOCC_IN_FRUSTUM
            lab[self.mask & ~self.in_src_frustum] = DISOCC_OUT_OF_FRUSTUM
        lab[~self.covered] = UNCOVERED
        return lab

    def stats(self) -> dict[str, float]:
        """Fractions of the whole target image."""
        lab = self.labels()
        return {
            "disocc_frac": float(self.mask.mean()),
            "disocc_in_frustum_frac": float((lab == DISOCC_IN_FRUSTUM).mean()),
            "disocc_out_of_frustum_frac": float((lab == DISOCC_OUT_OF_FRUSTUM).mean()),
            "uncovered_frac": float((lab == UNCOVERED).mean()),
            "observed_frac": float((self.observed & self.covered).mean()),
            "supersample": self.supersample,
            "magnification": self.magnification,
        }


def _t(x, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def _project(P: torch.Tensor, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Points (..., 3) in camera coordinates -> (u, v, z) in continuous pixel coordinates."""
    z = P[..., 2]
    zs = torch.where(z > 1e-6, z, torch.ones_like(z))
    u = K[0, 0] * P[..., 0] / zs + K[0, 1] * P[..., 1] / zs + K[0, 2]
    v = K[1, 1] * P[..., 1] / zs + K[1, 2]
    return u, v, z


def _window_minmax(d: torch.Tensor, valid: torch.Tensor, k: int) -> tuple[torch.Tensor, ...]:
    """Min and max of valid depths over a k x k window (k odd); inf / -inf if none is valid."""
    inf = torch.tensor(float("inf"), device=d.device)
    lo = torch.where(valid, d, inf)[None, None]
    hi = torch.where(valid, d, -inf)[None, None]
    if k > 1:
        lo = -F.max_pool2d(-lo, k, stride=1, padding=k // 2)
        hi = F.max_pool2d(hi, k, stride=1, padding=k // 2)
    return lo[0, 0], hi[0, 0]


@torch.no_grad()
def compute_disocclusion(
    src_depth: np.ndarray,
    K_src: np.ndarray,
    K_tgt: np.ndarray,
    T_src_to_tgt: np.ndarray,
    tgt_alpha: np.ndarray,
    tgt_depth: np.ndarray | None = None,
    *,
    alpha_min: float = 0.01,
    src_valid: np.ndarray | None = None,
    src_rgb: np.ndarray | None = None,
    depth_tol: float = 0.05,
    depth_window: int = 3,
    edge_tol: float = 0.05,
    supersample: int | None = None,
    max_supersample: int = 8,
    device: str | torch.device = "cpu",
) -> DisocclusionResult:
    """Forward-splat the source depth into the target and find the pixels nothing observed.

    Args:
        src_depth: (Hs, Ws) source-view z-depth, metres (SHARP's render at the identity pose).
        K_src, K_tgt: 3x3 intrinsics in pixels.
        T_src_to_tgt: 4x4 source-camera -> target-camera transform.
        tgt_alpha: (H, W) rendered alpha at the target; sets the output size.
        tgt_depth: (H, W) rendered z-depth at the target, the z-buffer for the depth test.
            Without it every landed sample counts as an observation, which misses surfaces
            the source saw edge-on (their pixels receive samples from behind them).
        alpha_min: target pixels below this alpha are uncovered and never in the mask.
        src_valid: (Hs, Ws) bool, source pixels to splat (default: finite, positive depth).
        src_rgb: (Hs, Ws, 3) uint8, optional; fills ``warped`` for figures.
        depth_tol: relative depth tolerance of the z-test.
        depth_window: odd window size for the target-depth min/max in the z-test.
        edge_tol: relative depth jump above which neighbouring source pixels are not
            interpolated between (a depth edge).
        supersample: fixed s; default chooses ceil(1.5 * magnification), capped.
        max_supersample: cap on the automatic s.
    """
    device = torch.device(device)
    Hs, Ws = src_depth.shape
    H, W = tgt_alpha.shape
    d = _t(src_depth, device)
    valid = torch.isfinite(d) & (d > 0)
    if src_valid is not None:
        valid &= _t(src_valid, device, torch.bool)
    d = torch.where(valid, d, torch.ones_like(d))
    inv = torch.where(valid, 1.0 / d, torch.zeros_like(d))

    T = np.asarray(T_src_to_tgt, dtype=np.float64)
    R, t = _t(T[:3, :3], device), _t(T[:3, 3], device)
    Kt = _t(K_tgt, device)
    Ks_inv = _t(np.linalg.inv(np.asarray(K_src, dtype=np.float64)), device)

    alpha = _t(tgt_alpha, device)
    covered = alpha >= alpha_min
    if tgt_depth is not None:
        dt = _t(tgt_depth, device)
        dt_valid = covered & torch.isfinite(dt) & (dt > 0)
        lo, hi = _window_minmax(dt, dt_valid, depth_window)
        lo, hi = (lo * (1 - depth_tol)).flatten(), (hi * (1 + depth_tol)).flatten()

    jj = torch.arange(Ws, device=device, dtype=torch.float32)[None, :].expand(Hs, Ws)
    ii = torch.arange(Hs, device=device, dtype=torch.float32)[:, None].expand(Hs, Ws)

    def to_target(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        """Source pixel coords + depth -> target (u, v, z)."""
        ray = torch.stack([x, y, torch.ones_like(x)], -1) @ Ks_inv.T
        P = (ray * z[..., None]) @ R.T + t
        return _project(P, Kt)

    # 2x2 blocks of continuous depth. Block (i, j) has corners (i..i+1, j..j+1); padded by one
    # on each side so that a sub-sample's block index i + {-1, 0} + 1 is always in range.
    blk = torch.stack([d[:-1, :-1], d[:-1, 1:], d[1:, :-1], d[1:, 1:]])
    blk_ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    blk_ok &= blk.amax(0) <= blk.amin(0) * (1 + edge_tol)
    cont = F.pad(blk_ok, (1, 1, 1, 1), value=False)
    inv_p = F.pad(inv[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]

    # Magnification: spacing between the projections of neighbouring, continuous pixel centres
    # that land near the target image. It sets the sub-sample count.
    u0, v0, z0 = to_target(jj + 0.5, ii + 0.5, d)
    near = valid & (z0 > 1e-6) & (u0 > -W) & (u0 < 2 * W) & (v0 > -H) & (v0 < 2 * H)
    steps = []
    for a, b in (
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
    ):
        ok = (
            near[a]
            & near[b]
            & (torch.maximum(d[a], d[b]) <= torch.minimum(d[a], d[b]) * (1 + edge_tol))
        )
        steps.append(torch.hypot(u0[a] - u0[b], v0[a] - v0[b])[ok])
    steps = torch.cat(steps)
    mag = float(steps.max()) if steps.numel() else 1.0
    s = supersample or int(min(max(np.ceil(1.5 * mag), 1), max_supersample))

    observed = torch.zeros(H * W, dtype=torch.bool, device=device)
    zbuf = torch.full((H * W,), float("inf"), device=device)
    warped = None
    if src_rgb is not None:
        rgb = torch.as_tensor(np.array(src_rgb), device=device).reshape(-1, 3)
        warped = torch.zeros((H * W, 3), dtype=torch.uint8, device=device)
    pix = torch.arange(Hs * Ws, device=device).reshape(Hs, Ws)

    for oy in (np.arange(s) + 0.5) / s:
        for ox in (np.arange(s) + 0.5) / s:
            # Sub-sample at (j + ox, i + oy). Its bilinear block starts one pixel up/left when
            # the offset is in the first half of the pixel; f is its position inside the block.
            bj, fx = (-1, ox + 0.5) if ox < 0.5 else (0, ox - 0.5)
            bi, fy = (-1, oy + 0.5) if oy < 0.5 else (0, oy - 0.5)
            r0, c0 = 1 + bi, 1 + bj
            in_blk = cont[r0 : r0 + Hs, c0 : c0 + Ws]
            q = inv_p[r0 : r0 + Hs + 1, c0 : c0 + Ws + 1]
            inv_s = (1 - fy) * ((1 - fx) * q[:-1, :-1] + fx * q[:-1, 1:]) + fy * (
                (1 - fx) * q[1:, :-1] + fx * q[1:, 1:]
            )
            z_src = torch.where(in_blk, 1.0 / inv_s.clamp_min(1e-12), d)
            u, v, z = to_target(jj + ox, ii + oy, z_src)
            col, row = torch.floor(u), torch.floor(v)
            land = valid & (z > 1e-6) & (col >= 0) & (col < W) & (row >= 0) & (row < H)
            idx = (row[land] * W + col[land]).long()
            zl = z[land]
            zbuf.scatter_reduce_(0, idx, zl, reduce="amin")
            ok = (
                (zl >= lo[idx]) & (zl <= hi[idx])
                if tgt_depth is not None
                else torch.ones_like(zl, dtype=torch.bool)
            )
            observed[idx[ok]] = True
            if warped is not None:
                warped[idx[ok]] = rgb[pix[land][ok]]

    observed = observed.reshape(H, W)
    mask = covered & ~observed

    in_src = None
    if tgt_depth is not None:
        # Back-project the target surface into the source camera: is it inside the source image?
        Kt_inv = torch.linalg.inv(Kt)
        jt = torch.arange(W, device=device, dtype=torch.float32)[None, :].expand(H, W) + 0.5
        it = torch.arange(H, device=device, dtype=torch.float32)[:, None].expand(H, W) + 0.5
        ray = torch.stack([jt, it, torch.ones_like(jt)], -1) @ Kt_inv.T
        P = ((ray * torch.where(dt_valid, dt, torch.ones_like(dt))[..., None]) - t) @ R
        us, vs, zs = _project(P, _t(K_src, device))
        in_src = dt_valid & (zs > 1e-6) & (us >= 0) & (us < Ws) & (vs >= 0) & (vs < Hs)
        in_src = in_src.cpu().numpy()

    return DisocclusionResult(
        mask=mask.cpu().numpy(),
        observed=observed.cpu().numpy(),
        covered=covered.cpu().numpy(),
        in_src_frustum=in_src,
        zbuf=zbuf.reshape(H, W).cpu().numpy(),
        warped=None if warped is None else warped.reshape(H, W, 3).cpu().numpy(),
        supersample=s,
        magnification=mag,
    )


def disocclusion_mask(
    src_depth: np.ndarray,
    K_src: np.ndarray,
    K_tgt: np.ndarray,
    T_src_to_tgt: np.ndarray,
    tgt_alpha: np.ndarray,
    tgt_depth: np.ndarray | None = None,
    alpha_min: float = 0.01,
    **kwargs,
) -> np.ndarray:
    """Return a bool (H, W) mask of target pixels never observed in the source.

    Thin wrapper around ``compute_disocclusion``; pass ``tgt_depth`` for the depth test.
    """
    return compute_disocclusion(
        src_depth, K_src, K_tgt, T_src_to_tgt, tgt_alpha, tgt_depth, alpha_min=alpha_min, **kwargs
    ).mask


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop 8-connected components of ``mask`` smaller than ``min_area`` pixels."""
    if min_area <= 1 or not mask.any():
        return mask
    from scipy import ndimage

    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    area = np.bincount(lab.ravel(), minlength=n + 1)
    keep = area >= min_area
    keep[0] = False
    return keep[lab]

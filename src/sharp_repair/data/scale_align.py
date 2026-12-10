"""Metric scale alignment."""

from __future__ import annotations

import numpy as np


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit dst ≈ s * R @ src + t for (N, 3) point sets. Returns (s, R, t). Used for T&T."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_src, mu_dst = src.mean(0), dst.mean(0)
    xs, xd = src - mu_src, dst - mu_dst
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / xs.var(0).sum())
    t = mu_dst - s * R @ mu_src
    return s, R, t


def robust_sim3(
    src: np.ndarray, dst: np.ndarray, k: float = 5.0, min_tol: float = 0.05, max_iter: int = 50
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Umeyama fit with iterative trimming: drop points whose residual exceeds
    max(min_tol, k * median residual of the current inliers), refit, repeat until stable.

    Returns (s, R, t, inlier_mask). Used for T&T, where a stretch of frames in a COLMAP rerun
    can disagree with the official poses by metres and drag the plain least-squares fit.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    inl = np.ones(len(src), dtype=bool)
    for _ in range(max_iter):
        s, R, t = umeyama_sim3(src[inl], dst[inl])
        err = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        new = err <= max(min_tol, k * float(np.median(err[inl])))
        if new.sum() < 3 or np.array_equal(new, inl):
            break
        inl = new
    return s, R, t, inl


def median_depth_ratio(
    sharp_depth: np.ndarray, sparse_uv: np.ndarray, sparse_depth: np.ndarray, min_points: int = 50
) -> float:
    """s = median(SHARP depth / COLMAP depth) over visible sparse points. Used for DL3DV."""
    sparse_uv = np.asarray(sparse_uv)
    sparse_depth = np.asarray(sparse_depth, dtype=np.float64)
    H, W = sharp_depth.shape
    u = np.round(sparse_uv[:, 0]).astype(int)
    v = np.round(sparse_uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (sparse_depth > 0)
    d_sharp = sharp_depth[v[ok], u[ok]]
    ok2 = np.isfinite(d_sharp) & (d_sharp > 0)
    if ok2.sum() < min_points:
        raise ValueError(f"Only {int(ok2.sum())} usable sparse points (< {min_points})")
    return float(np.median(d_sharp[ok2] / sparse_depth[ok][ok2]))

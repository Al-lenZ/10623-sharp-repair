"""Scale alignment on synthetic scenes with known scale."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sharp_repair.data import scale_align


def test_umeyama_recovers_known_sim3():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(100, 3))
    R = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
    s, t = 2.5, np.array([1.0, -2.0, 0.5])
    dst = s * src @ R.T + t
    s_hat, R_hat, t_hat = scale_align.umeyama_sim3(src, dst)
    assert s_hat == pytest.approx(s, rel=1e-6)
    np.testing.assert_allclose(R_hat, R, atol=1e-6)
    np.testing.assert_allclose(t_hat, t, atol=1e-6)


def test_robust_sim3_ignores_outlier_block():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(200, 3))
    R = Rotation.from_euler("xyz", [5, 40, -15], degrees=True).as_matrix()
    s, t = 3.5, np.array([2.0, 0.0, -1.0])
    dst = s * src @ R.T + t + rng.normal(scale=0.005, size=(200, 3))
    dst[50:80] += rng.normal(scale=5.0, size=(30, 3))  # a contiguous stretch of bad poses
    s_hat, R_hat, _, inl = scale_align.robust_sim3(src, dst)
    assert s_hat == pytest.approx(s, rel=1e-3)
    np.testing.assert_allclose(R_hat, R, atol=1e-3)
    assert not inl[50:80].any() and inl[:50].all() and inl[80:].all()


def test_median_depth_ratio_recovers_scale():
    rng = np.random.default_rng(0)
    H, W, s = 48, 64, 1.8
    colmap_depth = rng.uniform(1.0, 5.0, size=200)
    uv = np.stack([rng.integers(0, W, 200), rng.integers(0, H, 200)], axis=1)
    sharp_depth = np.zeros((H, W))
    sharp_depth[uv[:, 1], uv[:, 0]] = s * colmap_depth
    # Duplicate pixels overwrite; recompute COLMAP depth from the map for consistency.
    colmap_depth = sharp_depth[uv[:, 1], uv[:, 0]] / s
    assert scale_align.median_depth_ratio(sharp_depth, uv, colmap_depth) == pytest.approx(s)

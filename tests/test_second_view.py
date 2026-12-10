"""Second-view condition: depth scale, the V2 -> V1 similarity, and the Gaussian swap (CPU)."""

from typing import NamedTuple

import numpy as np
import pytest
import torch

from sharp_repair.optimize.second_view import (
    concat,
    depth_scale,
    in_front_of_view,
    subset,
    swap_in,
    v2_to_v1_transform,
)


class G(NamedTuple):  # same fields and order as sharp's Gaussians3D
    mean_vectors: torch.Tensor
    singular_values: torch.Tensor
    quaternions: torch.Tensor
    colors: torch.Tensor
    opacities: torch.Tensor


def gaussians(n: int, offset: float = 0.0) -> G:
    a = torch.arange(n, dtype=torch.float32) + offset
    return G(
        a[None, :, None].expand(1, n, 3).clone(),
        a[None, :, None].expand(1, n, 3).clone() + 1,
        torch.tensor([1.0, 0, 0, 0]).expand(1, n, 4).clone(),
        a[None, :, None].expand(1, n, 3).clone() / 100,
        torch.full((1, n), 0.5),
    )


def random_pose(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = q, rng.normal(size=3)
    return T


def test_depth_scale_recovers_known_ratio_and_ignores_excluded_pixels():
    rng = np.random.default_rng(0)
    H, W = 60, 80
    d_new = rng.uniform(1, 5, (H, W))
    d_ref = 2.5 * d_new * rng.lognormal(0, 0.02, (H, W))
    excl = np.zeros((H, W), bool)
    excl[:, :30] = True
    d_ref[excl] = 100.0  # would drag the median if used
    a_ref, a_new = np.ones((H, W)), np.ones((H, W))
    a_new[50:] = 0.2  # low alpha: not used either
    d_ref[50:] = 100.0
    fit = depth_scale(d_ref, a_ref, d_new, a_new, excl)
    assert fit.scale == pytest.approx(2.5, rel=0.01)
    assert fit.n_px == 50 * 50
    assert 0 < fit.iqr < 0.05


def test_depth_scale_needs_enough_pixels():
    d = np.ones((10, 10))
    with pytest.raises(ValueError):
        depth_scale(d, d, d, d, np.zeros((10, 10), bool), min_px=500)


def test_v2_to_v1_transform_inverts_pose_and_scale():
    rng = np.random.default_rng(1)
    T, s = random_pose(rng), 1.7
    x1 = rng.normal(size=(100, 3)) + [0, 0, 5]
    x2 = x1 @ T[:3, :3].T + T[:3, 3]  # V2 camera frame, V1's (metric) scale
    y = x2 / s  # what SHARP on V2 predicts: right shape, its own scale
    A = v2_to_v1_transform(T, s)
    assert np.allclose(y @ A[:, :3].T + A[:, 3], x1)


def test_v2_to_v1_transform_maps_covariances_by_the_linear_part():
    gs = pytest.importorskip("sharp.utils.gaussians")
    rng = np.random.default_rng(2)
    T, s = random_pose(rng), 0.6
    n = 50
    q = torch.nn.functional.normalize(torch.randn(1, n, 4), dim=-1)
    sv = torch.rand(1, n, 3) + 0.1
    g = gs.Gaussians3D(torch.randn(1, n, 3), sv, q, torch.rand(1, n, 3), torch.rand(1, n))
    A = torch.tensor(v2_to_v1_transform(T, s), dtype=torch.float32)
    out = gs.apply_transform(g, A)
    cov_in = gs.compose_covariance_matrices(q, sv)
    cov_out = gs.compose_covariance_matrices(out.quaternions, out.singular_values)
    L = A[:, :3]
    assert torch.allclose(cov_out, L @ cov_in @ L.T, atol=1e-5)
    assert torch.allclose(out.mean_vectors, g.mean_vectors @ L.T + A[:, 3], atol=1e-5)
    assert torch.equal(out.colors, g.colors) and torch.equal(out.opacities, g.opacities)


def test_swap_drops_tagged_and_appends_new():
    g1, g2 = gaussians(6), gaussians(3, offset=100)
    drop = torch.tensor([False, True, False, True, False, False])
    out = swap_in(g1, drop, g2)
    assert out.mean_vectors.shape == (1, 7, 3) and out.opacities.shape == (1, 7)
    assert out.mean_vectors[0, :, 0].tolist() == [0, 2, 4, 5, 100, 101, 102]
    for f_out, f1 in zip(out, subset(g1, ~drop), strict=True):
        assert torch.equal(f_out[:, :4], f1)
    assert torch.equal(concat(g1, g2).colors[0, 6:], g2.colors[0])


def test_in_front_of_view_flags_only_points_covering_observed_surface():
    K = np.array([[50.0, 0, 20], [0, 50.0, 15], [0, 0, 1]])
    alpha = np.ones((30, 40))
    alpha[:, :10] = 0.0  # uncovered columns: anything may go there
    depth = np.full((30, 40), 4.0)
    pts = np.array(
        [
            [0.0, 0.0, 2.0],  # centre pixel, well in front of the 4 m surface -> flagged
            [0.0, 0.0, 3.8],  # within the 10% tolerance -> kept
            [0.0, 0.0, 6.0],  # behind the surface (hidden from this view) -> kept
            [-0.7, 0.0, 2.0],  # projects to column 2.5: uncovered -> kept
            [5.0, 0.0, 2.0],  # outside the frustum -> kept
            [0.0, 0.0, -1.0],  # behind the camera -> kept
        ]
    )
    assert in_front_of_view(pts, K, alpha, depth).tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert in_front_of_view(pts, K, alpha, depth, tol=0.0)[1]

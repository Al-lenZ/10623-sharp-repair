"""Disocclusion masks on gsplat renders of a synthetic Gaussian scene (needs CUDA + ml-sharp).

Checks that the mask's projection conventions match gsplat's (pixel centres, viewmat) and that
it copes with alpha-blended rendered depth, against the exact ray-cast ground truth.
"""

import numpy as np
import pytest
import torch

from sharp_repair.masking import forward_splat

pytest.importorskip("sharp.utils.gsplat")
if not torch.cuda.is_available():
    pytest.skip("gsplat needs CUDA", allow_module_level=True)

from test_masking import TWO_PLANES, H, K, W, agreement, make_case, translate  # noqa: E402

from sharp_repair.baseline.render import render  # noqa: E402


def gaussians_on(rects, spacing_px=0.5):
    """Small isotropic Gaussians tiling each rectangle at ~spacing_px source pixels."""
    from sharp.utils.gaussians import Gaussians3D

    pts = []
    for c, e1, e2 in rects:
        step = spacing_px * c[2] / K[0, 0]
        n1 = int(np.ceil(np.linalg.norm(e1) / step))
        n2 = int(np.ceil(np.linalg.norm(e2) / step))
        a, b = np.meshgrid(np.linspace(-1, 1, 2 * n1 + 1), np.linspace(-1, 1, 2 * n2 + 1))
        pts.append(c + a.reshape(-1, 1) * e1 + b.reshape(-1, 1) * e2)
        pts[-1] = np.concatenate([pts[-1], np.full((len(pts[-1]), 1), step)], 1)
    pts = np.concatenate(pts)
    n = len(pts)
    dev = torch.device("cuda")
    f = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)[None]  # noqa: E731
    rng = np.random.default_rng(0)
    return Gaussians3D(
        mean_vectors=f(pts[:, :3]),
        singular_values=f(np.repeat(pts[:, 3:] * 0.6, 3, 1)),
        quaternions=f(np.tile([1.0, 0, 0, 0], (n, 1))),
        colors=f(rng.uniform(0.2, 0.8, (n, 3))),
        opacities=f(np.full(n, 0.99)),
    )


@pytest.mark.parametrize("dx", [0.1, -0.2])
def test_two_planes_on_gsplat_renders(dx):
    rects = [TWO_PLANES[0], (np.array([0, 0, 3.0]), np.array([2.0, 0, 0]), np.array([0, 1.5, 0]))]
    case = make_case(rects, translate(x=dx))
    g = gaussians_on(rects)
    _, src_alpha, src_depth = render(g, np.eye(4), K, W, H)
    _, alpha, depth = render(g, case["T"], K, W, H)
    assert (src_alpha > 0.5).mean() > 0.99

    res = forward_splat.compute_disocclusion(
        src_depth, K, K, case["T"], alpha, depth, device="cuda"
    )
    gt = case["gt"] & case["inside"]
    precision, recall = agreement(res.mask & res.in_src_frustum, gt, tol=2)
    assert precision > 0.95 and recall > 0.95

    ident = forward_splat.compute_disocclusion(
        src_depth, K, K, np.eye(4), src_alpha, src_depth, device="cuda"
    )
    assert ident.mask.mean() < 1e-3


def test_cuda_matches_cpu():
    case = make_case(TWO_PLANES, translate(x=0.15))
    args = (case["src_depth"], K, K, case["T"], case["tgt_alpha"], case["tgt_depth"])
    a = forward_splat.compute_disocclusion(*args, device="cpu")
    b = forward_splat.compute_disocclusion(*args, device="cuda")
    assert (a.mask != b.mask).sum() <= 2

"""Gaussian attribution (masking/attribution.py) on gsplat renders (needs CUDA + ml-sharp)."""

import numpy as np
import pytest
import torch

pytest.importorskip("sharp.utils.gsplat")
if not torch.cuda.is_available():
    pytest.skip("gsplat needs CUDA", allow_module_level=True)

from test_masking import H, K, W, rect, translate  # noqa: E402
from test_masking_gsplat import gaussians_on  # noqa: E402

from sharp_repair.baseline.render import render  # noqa: E402
from sharp_repair.masking import attribution as attr  # noqa: E402

# Left and right patches at different depths, with a gap between them.
LEFT = rect([-0.6, 0, 2.0], [0.4, 0, 0], [0, 0.6, 0])
RIGHT = rect([0.8, 0, 3.0], [0.5, 0, 0], [0, 0.8, 0])


def scene(rects):
    """Gaussians on each rectangle, and the index range of each rectangle's Gaussians."""
    parts = [gaussians_on([r]) for r in rects]
    sizes = [p.mean_vectors.shape[1] for p in parts]
    g = type(parts[0])(*[torch.cat([getattr(p, f) for p in parts], 1) for f in parts[0]._fields])
    edges = np.cumsum([0] + sizes)
    return g, [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def test_weights_sum_to_masked_alpha_and_stay_on_the_masked_patch():
    g, (left, right) = scene([LEFT, RIGHT])
    _, alpha, _ = render(g, np.eye(4), K, W, H)
    mask = np.zeros((H, W), bool)
    mask[:, : W // 3] = True  # only the left patch is there
    w, m_alpha = attr.mask_weights(g, np.eye(4), K, W, H, mask)
    assert float(w.sum()) == pytest.approx(m_alpha, rel=1e-3)
    assert m_alpha == pytest.approx(float(alpha[mask].sum()), rel=1e-3)
    assert float(w[right].sum()) < 1e-6 * float(w.sum())

    tag = attr.tag_by_mass(w, 0.9)
    assert tag[left].any() and not tag[right].any()


def test_occluded_gaussians_carry_nothing():
    back = rect([-0.6, 0, 4.0], [0.4, 0, 0], [0, 0.6, 0])  # behind LEFT, fully hidden by it
    g, (front, hidden) = scene([LEFT, back])
    mask = np.zeros((H, W), bool)
    mask[H // 3 : 2 * H // 3, W // 6 : W // 4] = True  # inside LEFT's footprint
    w, _ = attr.mask_weights(g, np.eye(4), K, W, H, mask)
    assert float(w[hidden].sum()) < 0.01 * float(w[front].sum())


def test_share_render_marks_tagged_gaussians_in_another_view():
    g, (left, right) = scene([LEFT, RIGHT])
    tag = torch.zeros(g.mean_vectors.shape[1], dtype=torch.bool, device="cuda")
    tag[left] = True
    T = translate(x=0.2)
    share, alpha = attr.render_share(g, tag, T, K, W, H)
    _, a_ref, _ = render(g, T, K, W, H)
    assert np.allclose(alpha, a_ref, atol=1e-4)
    on = alpha > 0.9
    # Each solid pixel belongs wholly to one patch; the patches never overlap in this view.
    assert ((share[on] > 0.99) | (share[on] < 0.01)).mean() > 0.97
    assert 0.2 < (share[on] > 0.5).mean() < 0.8

    all_tag = torch.ones_like(tag)
    share_all, _ = attr.render_share(g, all_tag, T, K, W, H)
    assert np.allclose(share_all[alpha > 0.01], 1.0, atol=1e-3)

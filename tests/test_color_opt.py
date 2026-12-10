"""optimize_colors with a stand-in renderer (CPU, no gsplat).

The stand-in renders each view as a fixed per-view blend of the colors, like a real
rasterization with frozen geometry, so the loop, the mask, the clamp and the callback can be
checked without CUDA.
"""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import torch

from sharp_repair.optimize import color_opt

G = namedtuple("G", "mean_vectors singular_values quaternions colors opacities")
N, H, W = 40, 6, 8


class BlendRenderer:
    """pixel(p) = sum_i w_i(p) c_i, with fixed weights per viewmat."""

    def __init__(self):
        self.weights = {}

    def __call__(self, g, extrinsics, intrinsics, image_width, image_height):
        key = float(extrinsics.sum())
        if key not in self.weights:
            gen = torch.Generator().manual_seed(len(self.weights))
            self.weights[key] = torch.rand(H * W, N, generator=gen).softmax(-1)
        img = (self.weights[key] @ g.colors[0]).T.reshape(1, 3, H, W)
        return SimpleNamespace(color=img)


def setup(monkeypatch):
    r = BlendRenderer()
    monkeypatch.setattr(color_opt, "_renderer", lambda: r)
    torch.manual_seed(0)
    g = G(
        torch.zeros(1, N, 3),
        torch.ones(1, N, 3),
        torch.zeros(1, N, 4),
        torch.rand(1, N, 3),
        torch.ones(1, N),
    )
    T2 = np.eye(4)
    T2[0, 3] = 1.0
    target = color_opt.render_colors(g, torch.rand(1, N, 3), T2, np.eye(3), W, H, r)
    return g, T2, target


def test_only_colors_change_and_stay_in_range(monkeypatch):
    g, T2, target = setup(monkeypatch)
    view = color_opt.ColorView(T2, np.eye(3), target)
    g2, log = color_opt.optimize_colors(g, [view], steps=50, lr=0.05)
    assert g2.colors.min() >= 0 and g2.colors.max() <= 1
    for name in ("mean_vectors", "singular_values", "quaternions", "opacities"):
        assert getattr(g2, name) is getattr(g, name)
    assert not torch.equal(g2.colors, g.colors)
    assert log[-1][1] < log[0][1]


def test_mask_limits_the_loss(monkeypatch):
    g, T2, target = setup(monkeypatch)
    mask = torch.zeros(H, W)
    mask[:, : W // 2] = 1
    view = color_opt.ColorView(T2, np.eye(3), target, mask=mask)
    img = color_opt.render_colors(g, g.colors, T2, np.eye(3), W, H)
    expected = ((img - target).abs()[:, :, : W // 2]).mean()
    assert torch.allclose(color_opt.view_loss(img, view), expected)


def test_anchor_keeps_source_view(monkeypatch):
    g, T2, target = setup(monkeypatch)
    src = color_opt.render_colors(g, g.colors, np.eye(4), np.eye(3), W, H)
    fill = color_opt.ColorView(T2, np.eye(3), target)

    def src_err(weight):
        views = [fill, color_opt.ColorView(np.eye(4), np.eye(3), src, weight=weight)]
        g2, _ = color_opt.optimize_colors(g, views, steps=50, lr=0.05)
        out = color_opt.render_colors(g2, g2.colors, np.eye(4), np.eye(3), W, H)
        return (out - src).abs().mean()

    assert src_err(10.0) < src_err(0.0)


def test_callback_steps(monkeypatch):
    g, T2, target = setup(monkeypatch)
    seen = []
    color_opt.optimize_colors(
        g,
        [color_opt.ColorView(T2, np.eye(3), target)],
        steps=60,
        log_every=25,
        callback=lambda s, gs: seen.append(s),
    )
    assert seen == [25, 50, 60]

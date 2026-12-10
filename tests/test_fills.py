import numpy as np
import pytest

from sharp_repair.optimize import fills


def _scene(seed=0, h=40, w=50):
    rng = np.random.default_rng(seed)
    photo = rng.uniform(0.1, 0.8, (h, w, 3))
    mask = np.zeros((h, w), bool)
    mask[10:25, 15:35] = True
    return photo, mask


def test_affine_match_recovers_known_gain_and_offset():
    photo, mask = _scene()
    a, b = np.array([0.8, 1.1, 0.95]), np.array([0.05, -0.02, 0.03])
    render = photo * a + b
    fill, info = fills.oracle_fill(photo, render, mask, covered=np.ones_like(mask))
    np.testing.assert_allclose(info["gain"], a, atol=1e-3)
    np.testing.assert_allclose(info["offset"], b, atol=1e-3)
    # inside the mask: the colour-matched photo, i.e. the render the photo maps to
    np.testing.assert_allclose(fill[mask], render[mask], atol=1e-3)


def test_oracle_fit_ignores_mask_and_uncovered_pixels():
    photo, mask = _scene(1)
    render = photo.copy()
    render[mask] = 0.0  # what the render shows in the mask must not enter the fit
    covered = np.ones_like(mask)
    covered[:, :5] = False
    render[:, :5] = 1.0  # nor uncovered pixels
    _, info = fills.oracle_fill(photo, render, mask, covered)
    np.testing.assert_allclose(info["gain"], 1.0, atol=1e-6)
    np.testing.assert_allclose(info["offset"], 0.0, atol=1e-6)


def test_oracle_fill_is_render_outside_mask():
    photo, mask = _scene(2)
    render = np.full_like(photo, 0.3)
    fill, _ = fills.oracle_fill(photo, render, mask, np.ones_like(mask))
    np.testing.assert_array_equal(fill[~mask], render[~mask])


def test_telea_fills_constant_hole_with_surrounding_colour():
    pytest.importorskip("cv2")
    render = np.zeros((40, 50, 3), np.float32)
    render[...] = [0.2, 0.5, 0.7]
    _, mask = _scene()
    render[mask] = 0.0  # hole content is ignored
    out = fills.telea_fill(render, mask)
    np.testing.assert_allclose(
        out[mask], np.broadcast_to([0.2, 0.5, 0.7], out[mask].shape), atol=2 / 255
    )
    np.testing.assert_array_equal(out[~mask], render[~mask])

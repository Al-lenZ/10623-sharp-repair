"""DL3DV undistortion: images_4 is distorted (OPENCV); resample onto the pinhole with the same K."""

import numpy as np

from sharp_repair.data import dl3dv


def _intr(dist):
    K = np.array([[436.6, 0, 480.0], [0, 435.2, 270.0], [0, 0, 1.0]])
    return dl3dv.Intrinsics(K, np.asarray(dist, dtype=np.float64), 960, 540)


def test_zero_distortion_is_identity():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8)
    np.testing.assert_array_equal(dl3dv.undistort_image(img, _intr([0, 0, 0, 0])), img)


def test_bright_dot_lands_at_its_pinhole_position():
    intr = _intr([0.06, -0.04, 0.001, -0.002])
    K = intr.K
    # A 3D direction near the corner, where distortion is largest.
    x, y = 0.9, 0.5
    xd, yd = dl3dv.distort_normalized(np.array(x), np.array(y), intr.dist)
    ud, vd = xd * K[0, 0] + K[0, 2], yd * K[1, 1] + K[1, 2]  # continuous pixel coords
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    # A 3x3 dot at the distorted position.
    img[int(vd) - 1 : int(vd) + 2, int(ud) - 1 : int(ud) + 2] = 255
    out = dl3dv.undistort_image(img, intr)[..., 0].astype(float)
    vv, uu = np.nonzero(out > 0)
    w = out[vv, uu]
    u_c, v_c = (uu + 0.5) @ w / w.sum(), (vv + 0.5) @ w / w.sum()
    u_pin, v_pin = x * K[0, 0] + K[0, 2], y * K[1, 1] + K[1, 2]
    assert abs(u_c - u_pin) < 1.0 and abs(v_c - v_pin) < 1.0
    assert abs(ud - u_pin) > 5  # the test only means something if distortion moved the dot

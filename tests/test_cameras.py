"""Camera conventions. Remove the xfail marker once data/cameras.py is implemented."""

import numpy as np
import pytest

from sharp_repair.data import cameras


def test_identity_quaternion_gives_identity_rotation():
    w2c = cameras.colmap_to_w2c(np.array([1.0, 0, 0, 0]), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(w2c[:3, :3], np.eye(3))
    np.testing.assert_allclose(w2c[:3, 3], [1.0, 2.0, 3.0])


def test_relative_extrinsics_of_same_pose_is_identity():
    w2c = cameras.colmap_to_w2c(np.array([0.9, 0.1, 0.3, 0.2]), np.array([0.5, -1.0, 2.0]))
    np.testing.assert_allclose(cameras.relative_extrinsics(w2c, w2c), np.eye(4), atol=1e-9)


def test_translation_distance():
    a = np.eye(4)
    b = np.eye(4)
    b[:3, 3] = [0.0, 0.0, -0.4]  # camera center moves +0.4 m along z
    assert cameras.translation_distance(a, b) == pytest.approx(0.4)


def test_check_sharp_intrinsics_rejects_off_center_principal_point():
    K = np.array([[500.0, 0, 100.0], [0, 500.0, 240.0], [0, 0, 1]])
    with pytest.raises(ValueError):
        cameras.check_sharp_intrinsics(K, width=640, height=480)

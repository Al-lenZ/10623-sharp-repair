"""Camera conventions: OpenCV (x right, y down, z forward), 4x4 world-to-camera, 3x3 K.

Every loader converts to this convention at load time.
"""

from __future__ import annotations

import numpy as np


def colmap_to_w2c(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """COLMAP (qw, qx, qy, qz) + t -> 4x4 w2c. COLMAP is already OpenCV convention."""
    qw, qx, qy, qz = np.asarray(qvec, dtype=np.float64) / np.linalg.norm(qvec)
    R = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = np.asarray(tvec, dtype=np.float64)
    return w2c


def c2w_to_w2c(c2w: np.ndarray) -> np.ndarray:
    """Invert a 4x4 camera-to-world matrix (e.g. official T&T .log files)."""
    c2w = np.asarray(c2w, dtype=np.float64)
    R, t = c2w[:3, :3], c2w[:3, 3]
    w2c = np.eye(4)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -R.T @ t
    return w2c


def camera_center(w2c: np.ndarray) -> np.ndarray:
    """World-space camera center of a 4x4 w2c."""
    w2c = np.asarray(w2c, dtype=np.float64)
    return -w2c[:3, :3].T @ w2c[:3, 3]


def relative_extrinsics(w2c_src: np.ndarray, w2c_tgt: np.ndarray) -> np.ndarray:
    """Target extrinsics in the source camera frame: w2c_tgt @ inv(w2c_src)."""
    w2c_src = np.asarray(w2c_src, dtype=np.float64)
    return np.asarray(w2c_tgt, dtype=np.float64) @ np.linalg.inv(w2c_src)


def translation_distance(w2c_src: np.ndarray, w2c_tgt: np.ndarray) -> float:
    """Distance between the two camera centers (meters, if poses are metric)."""
    return float(np.linalg.norm(camera_center(w2c_src) - camera_center(w2c_tgt)))


def k_to_4x4(K: np.ndarray) -> np.ndarray:
    """Pad a 3x3 K to the 4x4 form SHARP's renderer expects."""
    K4 = np.eye(4)
    K4[:3, :3] = np.asarray(K, dtype=np.float64)
    return K4


def check_sharp_intrinsics(
    K: np.ndarray,
    width: int,
    height: int,
    max_focal_diff: float = 0.01,
    max_pp_offset_px: float = 3.0,
) -> None:
    """Raise if K violates SHARP's assumptions: |fx-fy|/fx < 1%, principal point at center."""
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if abs(fx - fy) / fx >= max_focal_diff:
        raise ValueError(f"fx={fx:.2f} and fy={fy:.2f} differ by more than {max_focal_diff:.0%}")
    dx, dy = cx - width / 2, cy - height / 2
    if max(abs(dx), abs(dy)) > max_pp_offset_px:
        raise ValueError(
            f"Principal point ({cx:.1f}, {cy:.1f}) is ({dx:+.1f}, {dy:+.1f}) px from the centre "
            f"of a {width}x{height} image (limit {max_pp_offset_px} px)"
        )

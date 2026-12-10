"""Minimal reader for COLMAP binary sparse models (cameras.bin, images.bin)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# model_id -> (name, number of params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}


@dataclass
class ColmapCamera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        """3x3 intrinsics for pinhole models (distortion-free)."""
        if self.model == "PINHOLE":
            fx, fy, cx, cy = self.params
        elif self.model == "SIMPLE_PINHOLE":
            f, cx, cy = self.params
            fx = fy = f
        else:
            raise ValueError(f"Camera {self.id} is {self.model}; undistort to PINHOLE first")
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


@dataclass
class ColmapImage:
    id: int
    name: str
    camera_id: int
    qvec: np.ndarray  # (qw, qx, qy, qz), world-to-camera
    tvec: np.ndarray
    point3d_ids: np.ndarray  # ids of observed 3D points (-1 entries removed)
    xys: np.ndarray  # (N, 2) pixel coords of the observations in point3d_ids order


def read_cameras_bin(path: str | Path) -> dict[int, ColmapCamera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, model_id, w, h = struct.unpack("<iiQQ", f.read(24))
            name, n_params = CAMERA_MODELS[model_id]
            params = np.array(struct.unpack(f"<{n_params}d", f.read(8 * n_params)))
            cams[cid] = ColmapCamera(cid, name, w, h, params)
    return cams


def read_images_bin(path: str | Path) -> dict[int, ColmapImage]:
    images = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            (n_pts,) = struct.unpack("<Q", f.read(8))
            obs_dtype = [("x", "<f8"), ("y", "<f8"), ("id", "<i8")]
            obs = np.frombuffer(f.read(24 * n_pts), dtype=obs_dtype)
            keep = obs["id"] != -1
            images[iid] = ColmapImage(
                id=iid,
                name=name.decode(),
                camera_id=cid,
                qvec=np.array([qw, qx, qy, qz]),
                tvec=np.array([tx, ty, tz]),
                point3d_ids=obs["id"][keep].copy(),
                xys=np.stack([obs["x"][keep], obs["y"][keep]], axis=1),
            )
    return images


def read_points3d_bin(path: str | Path) -> dict[int, np.ndarray]:
    """Map point3D id -> xyz (world, COLMAP units)."""
    points = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            pid, x, y, z = struct.unpack("<Qddd", f.read(32))
            f.read(3 + 8)  # rgb, error
            (track_len,) = struct.unpack("<Q", f.read(8))
            f.read(8 * track_len)
            points[pid] = np.array([x, y, z])
    return points

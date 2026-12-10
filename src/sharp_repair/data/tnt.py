"""Tanks and Temples loader (nerfbaselines images + official poses/alignment).

Expected layout under ``root`` (the nerfbaselines tarballs extracted, plus the official files):

    <scene>/images/000001.jpg ...       # full resolution, undistorted (images_2/: x2-downscaled)
    <scene>/sparse/{cameras,images}.bin  # COLMAP rerun, arbitrary scale, K for full resolution
    official/<scene>/<Scene>_COLMAP_SfM.log   # camera-to-world, one entry per image, in order
    official/<scene>/<Scene>_trans.txt        # SfM -> LiDAR (meters) similarity transform

Scene names are case-insensitive on disk (``Ignatius`` -> ``ignatius/``).

Metric scale: fit a Sim(3) from nerfbaselines camera centres to the official SfM centres mapped
through the SfM-to-LiDAR alignment, then express every camera in that metric (LiDAR) frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from sharp_repair.data import cameras, colmap, scale_align


@dataclass
class Frame:
    name: str
    image_path: Path
    K: np.ndarray  # 3x3
    w2c: np.ndarray  # 4x4, OpenCV, metric
    H: int
    W: int
    # World-space (metric) positions of the COLMAP points this frame observes; used for overlap.
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))


@dataclass
class Scene:
    name: str
    frames: list[Frame]
    scale: float  # nerfbaselines units -> meters
    align_rmse_m: float  # residual of the camera-centre Sim(3) fit over inliers, meters
    n_official: int  # poses in the official .log
    dropped: list[str] = field(default_factory=list)  # frames whose pose disagrees with official


def read_log(path: str | Path) -> list[np.ndarray]:
    """Read a T&T ``.log`` trajectory: per camera, one metadata line then a 4x4 camera-to-world."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows) % 5:
        raise ValueError(f"{path}: {len(rows)} non-empty lines is not a multiple of 5")
    return [np.array(rows[i + 1 : i + 5], dtype=np.float64) for i in range(0, len(rows), 5)]


def _find(directory: Path, pattern: str) -> Path:
    hits = sorted(directory.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No {pattern} in {directory}")
    return hits[0]


def load_scene_full(root: str | Path, scene: str, images_dir: str = "images") -> Scene:
    root = Path(root)
    sdir = root / scene.lower()
    cams = colmap.read_cameras_bin(sdir / "sparse" / "cameras.bin")
    imgs = colmap.read_images_bin(sdir / "sparse" / "images.bin").values()
    imgs = sorted(imgs, key=lambda i: i.name)
    xyz = colmap.read_points3d_bin(sdir / "sparse" / "points3D.bin")

    off_dir = root / "official" / scene.lower()
    c2w_official = read_log(_find(off_dir, "*.log"))
    sfm_to_lidar = np.loadtxt(_find(off_dir, "*trans*.txt"))

    # The official .log lists cameras in image order: entry k <-> image (k+1):06d.
    src, dst, matched = [], [], []
    for im in imgs:
        k = int(Path(im.name).stem) - 1
        if 0 <= k < len(c2w_official):
            src.append(cameras.camera_center(cameras.colmap_to_w2c(im.qvec, im.tvec)))
            dst.append((sfm_to_lidar @ c2w_official[k][:, 3])[:3])
            matched.append(im.name)
    if len(src) < 3:
        raise ValueError(f"{scene}: only {len(src)} cameras matched the official poses")
    src, dst = np.array(src), np.array(dst)
    # Robust fit: on Church and Courthouse a few stretches of the nerfbaselines COLMAP rerun
    # disagree with the official poses by metres. Those frames' metric poses can't be trusted,
    # so they are dropped below (as are frames with no official pose).
    s, R, t, inl = scale_align.robust_sim3(src, dst)
    rmse = float(np.sqrt(np.mean(np.sum((s * src[inl] @ R.T + t - dst[inl]) ** 2, axis=1))))
    keep = {n for n, ok in zip(matched, inl, strict=True) if ok}
    dropped = sorted(n for n in matched if n not in keep)
    imgs = [im for im in imgs if im.name in keep]

    frames = []
    size_cache: dict[int, tuple[int, int]] = {}
    for im in imgs:
        cam = cams[im.camera_id]
        path = sdir / images_dir / im.name
        if im.camera_id not in size_cache:
            with Image.open(path) as pil:
                size_cache[im.camera_id] = pil.size
        W, H = size_cache[im.camera_id]
        K = cam.K()
        K[0] *= W / cam.width
        K[1] *= H / cam.height
        # x_cam_metric = s * x_cam_nb, with X_nb = R^T (X_metric - t) / s
        w2c_nb = cameras.colmap_to_w2c(im.qvec, im.tvec)
        w2c = np.eye(4)
        w2c[:3, :3] = w2c_nb[:3, :3] @ R.T
        w2c[:3, 3] = s * w2c_nb[:3, 3] - w2c[:3, :3] @ t
        pts = np.array([xyz[i] for i in im.point3d_ids if i in xyz]).reshape(-1, 3)
        frames.append(Frame(Path(im.name).stem, path, K, w2c, H, W, s * pts @ R.T + t))
    return Scene(scene, frames, s, rmse, len(c2w_official), dropped)


def load_scene(root: str | Path, scene: str) -> list[Frame]:
    """Load one scene's frames with metric OpenCV-convention poses."""
    return load_scene_full(root, scene).frames

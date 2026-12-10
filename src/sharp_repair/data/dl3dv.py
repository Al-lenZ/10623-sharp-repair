"""DL3DV-140 benchmark loader (960P, COLMAP poses, images undistorted here).

Expected layout under ``root`` (the HF benchmark as downloaded):

    <hash>/gaussian_splat/images_4/frame_00001.png ...   # 960x540 (one scene is 480x270)
    <hash>/gaussian_splat/sparse/0/{cameras,images,points3D}.bin
    <hash>/nerfstudio/transforms.json                     # OPENCV intrinsics + distortion

images_4 is the *distorted* capture (3840x2160 OPENCV, k1 up to ±0.065) downsampled x4, while
sparse/0/cameras.bin is the PINHOLE model of a COLMAP-undistorted 3828x2141 crop that is not in the
download (checked by patch NCC across views, 2026-11-18). So K and the distortion come from
transforms.json, and frames are undistorted to images_4_undist/ with the same K: a pinhole camera
with the principal point at the image centre, as SHARP assumes. Poses come from sparse/0.

Poses stay in COLMAP units here; the metric scale comes from SHARP's depth at the source frame
(scale_align.median_depth_ratio), so it is applied later, in build_manifest.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from sharp_repair.data import cameras, colmap
from sharp_repair.data.tnt import Frame

IMAGES_DIR = "gaussian_splat/images_4"  # distorted
UNDIST_DIR = "gaussian_splat/images_4_undist"  # written by undistort_frames
SPARSE_DIR = "gaussian_splat/sparse/0"
NS_JSON = "nerfstudio/transforms.json"


@dataclass
class Intrinsics:
    K: np.ndarray  # 3x3 at images_4 resolution; also the K of the undistorted images
    dist: np.ndarray  # OPENCV (k1, k2, p1, p2)
    W: int
    H: int


def read_intrinsics(root: str | Path, scene: str) -> Intrinsics:
    sdir = Path(root) / scene
    d = json.loads((sdir / NS_JSON).read_text())
    if d.get("camera_model") != "OPENCV":
        raise ValueError(f"{scene}: camera_model {d.get('camera_model')!r}, expected OPENCV")
    first = sorted((sdir / IMAGES_DIR).glob("*.png"))[0]
    with Image.open(first) as pil:
        W, H = pil.size
    s = W / d["w"]
    if abs(H / d["h"] - s) > 1e-6:
        raise ValueError(
            f"{scene}: images_4 {W}x{H} is not a uniform downscale of {d['w']}x{d['h']}"
        )
    K = np.array([[d["fl_x"] * s, 0, d["cx"] * s], [0, d["fl_y"] * s, d["cy"] * s], [0, 0, 1.0]])
    dist = np.array([d.get(k, 0.0) for k in ("k1", "k2", "p1", "p2")], dtype=np.float64)
    return Intrinsics(K, dist, W, H)


def distort_normalized(
    x: np.ndarray, y: np.ndarray, dist: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2 = dist
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def undistort_image(img: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """Resample a distorted HxWx3 uint8 image onto the pinhole camera with the same K.

    Pixel centres are at integer + 0.5 (COLMAP/nerfstudio convention), so cx = W/2 is the centre.
    """
    from scipy.ndimage import map_coordinates

    K = intr.K
    v, u = np.mgrid[0 : intr.H, 0 : intr.W].astype(np.float64) + 0.5
    xd, yd = distort_normalized((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], intr.dist)
    coords = [yd * K[1, 1] + K[1, 2] - 0.5, xd * K[0, 0] + K[0, 2] - 0.5]  # array indices
    out = np.stack(
        [
            map_coordinates(img[..., c].astype(np.float32), coords, order=1, mode="nearest")
            for c in range(img.shape[2])
        ],
        axis=-1,
    )
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def undistort_frames(root: str | Path, scene: str, frames: list[str]) -> int:
    """Write images_4_undist/<frame>.png for the given frames if missing; returns how many."""
    intr = read_intrinsics(root, scene)
    sdir = Path(root) / scene
    (sdir / UNDIST_DIR).mkdir(parents=True, exist_ok=True)
    n = 0
    for name in frames:
        dst = sdir / UNDIST_DIR / f"{name}.png"
        if dst.exists():
            continue
        with Image.open(sdir / IMAGES_DIR / f"{name}.png") as pil:
            img = np.asarray(pil.convert("RGB"))
        tmp = dst.with_suffix(".tmp.png")
        Image.fromarray(undistort_image(img, intr)).save(tmp)
        tmp.rename(dst)  # never leave a half-written image under the final name
        n += 1
    return n


@dataclass
class Observations:
    """COLMAP observations of one frame, at the loaded image resolution."""

    point3d_ids: np.ndarray  # (N,)
    uv: np.ndarray  # (N, 2) pixels
    depth: np.ndarray  # (N,) camera z, COLMAP units


@dataclass
class Scene:
    name: str
    frames: list[Frame]  # sorted by name; only registered frames present in images_4
    obs: dict[str, Observations] = field(default_factory=dict)  # keyed by frame name
    missing: list[str] = field(default_factory=list)  # registered but not in images_4


def list_scenes(root: str | Path) -> list[str]:
    return sorted(
        p.name for p in Path(root).iterdir() if p.is_dir() and re.fullmatch(r"[0-9a-f]{64}", p.name)
    )


def source_frame(scene: Scene) -> Frame:
    """The agreed source-frame rule: the middle registered frame, index N // 2 by name."""
    return scene.frames[len(scene.frames) // 2]


def load_scene_full(root: str | Path, scene: str) -> Scene:
    sdir = Path(root) / scene
    imgs = sorted(
        colmap.read_images_bin(sdir / SPARSE_DIR / "images.bin").values(), key=lambda i: i.name
    )
    xyz = colmap.read_points3d_bin(sdir / SPARSE_DIR / "points3D.bin")

    intr = read_intrinsics(root, scene)
    K = intr.K

    out = Scene(scene, [])
    for im in imgs:
        name = Path(im.name).stem
        if not (sdir / IMAGES_DIR / f"{name}.png").exists():
            out.missing.append(name)
            continue
        w2c = cameras.colmap_to_w2c(im.qvec, im.tvec)
        ids = np.array([i for i in im.point3d_ids if i in xyz], dtype=np.int64)
        pts = np.array([xyz[i] for i in ids]).reshape(-1, 3)
        cam_pts = pts @ w2c[:3, :3].T + w2c[:3, 3]
        depth = cam_pts[:, 2]
        uv = (cam_pts @ K.T)[:, :2] / np.maximum(depth, 1e-9)[:, None]  # pinhole, undistorted
        path = sdir / UNDIST_DIR / f"{name}.png"
        out.frames.append(Frame(name, path, K.copy(), w2c, intr.H, intr.W, pts))
        out.obs[name] = Observations(ids, uv, depth)
    return out


def load_scene(root: str | Path, scene: str) -> list[Frame]:
    """Load one scene's frames; poses are COLMAP scale until scale_align is applied."""
    return load_scene_full(root, scene).frames


def covisibility(scene: Scene, src: str, tgt: str) -> float:
    """Fraction of the target's observed COLMAP points that the source also observes."""
    a, b = scene.obs[src].point3d_ids, scene.obs[tgt].point3d_ids
    return float(np.isin(b, a).mean()) if len(b) else 0.0

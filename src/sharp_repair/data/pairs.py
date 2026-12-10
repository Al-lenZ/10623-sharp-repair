"""The pair manifest: one JSON line per source->target pair.

This is a shared contract (see docs/conventions.md). Every stage reads pairs from a
manifest and writes outputs keyed by ``pair_id``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

_ID_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")
_SEP = "__"


def make_pair_id(dataset: str, scene: str, src_frame: str, tgt_frame: str) -> str:
    """Build ``<dataset>__<scene>__<src_frame>__<tgt_frame>``; safe as a directory name."""
    parts = (dataset, scene, src_frame, tgt_frame)
    for part in parts:
        if not _ID_COMPONENT.match(part) or _SEP in part:
            raise ValueError(f"Invalid pair_id component: {part!r}")
    return _SEP.join(parts)


@dataclass(frozen=True)
class Pair:
    """One source->target pair. Cameras are OpenCV convention, translations in meters."""

    pair_id: str
    dataset: str
    scene: str
    src_frame: str
    tgt_frame: str
    K_src: list[list[float]]  # 3x3, pixels
    K_tgt: list[list[float]]  # 3x3, pixels
    w2c_src: list[list[float]]  # 4x4 world-to-camera, metric
    w2c_tgt: list[list[float]]  # 4x4 world-to-camera, metric
    scale: float  # factor applied to the raw reconstruction to get meters
    translation_m: float  # distance between camera centers, meters
    bin: str | None  # translation bin label, e.g. "0.25-0.50"; None if outside all bins
    H: int
    W: int

    def __post_init__(self) -> None:
        for name, shape in (("K_src", (3, 3)), ("K_tgt", (3, 3))):
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must be {shape}")
        for name in ("w2c_src", "w2c_tgt"):
            if np.asarray(getattr(self, name)).shape != (4, 4):
                raise ValueError(f"{name} must be (4, 4)")

    def matrix(self, name: str) -> np.ndarray:
        """Return one of K_src, K_tgt, w2c_src, w2c_tgt as a float64 array."""
        return np.asarray(getattr(self, name), dtype=np.float64)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> Pair:
        record = json.loads(line)
        expected = {f.name for f in fields(cls)}
        if set(record) != expected:
            raise ValueError(f"Manifest keys mismatch: {sorted(set(record) ^ expected)}")
        return cls(**record)


def read_manifest(path: str | Path) -> list[Pair]:
    """Read a ``manifest.jsonl`` file."""
    with open(path) as f:
        return [Pair.from_json(line) for line in f if line.strip()]


def write_manifest(pairs: list[Pair], path: str | Path) -> None:
    """Write pairs to ``manifest.jsonl``; refuses duplicate pair_ids."""
    ids = [p.pair_id for p in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate pair_id in manifest")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for p in pairs:
            f.write(p.to_json() + "\n")


def reprojection_overlap(
    points: np.ndarray, K: np.ndarray, w2c: np.ndarray, H: int, W: int
) -> float:
    """Fraction of world ``points`` (N, 3) that land in front of and inside a camera's image."""
    if len(points) == 0:
        return 0.0
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    front = z > 1e-6
    uv = cam[front] @ K.T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return float(inside.sum() / len(points))


def select_pairs(scene_frames, config: dict) -> list[tuple[str, str]]:
    """Choose (src_frame, tgt_frame) candidates for one scene per the dataset config.

    Mimics SHARP App. D: split the frames (sorted by name) into consecutive sets of
    ``view_set_size`` and keep ordered pairs within a set whose overlap exceeds
    ``min_depth_overlap`` in both directions. The paper measures overlap with LiDAR depth;
    here it is approximated by reprojecting each frame's observed COLMAP points into the
    other frame (no occlusion test). Frames need ``name``, ``K``, ``w2c``, ``H``, ``W`` and
    ``points`` (metric world xyz).
    """
    size = int(config["view_set_size"])
    min_overlap = float(config["min_depth_overlap"])
    frames = sorted(scene_frames, key=lambda f: f.name)
    out = []
    for start in range(0, len(frames), size):
        view_set = frames[start : start + size]
        for a in view_set:
            for b in view_set:
                if a is b:
                    continue
                ab = reprojection_overlap(a.points, b.K, b.w2c, b.H, b.W)
                ba = reprojection_overlap(b.points, a.K, a.w2c, a.H, a.W)
                if min(ab, ba) > min_overlap:
                    out.append((a.name, b.name))
    return out

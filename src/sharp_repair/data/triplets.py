"""Three-view protocol: triplets (V1, V2, V3) built from the pair manifest.

V1 is a scene's source frame, V2 a repair view whose disoccluded mask gets filled, and V3 a
held-out view scored inside its own disoccluded mask (both masks are relative to V1). V2 and V3
are both targets of V1 in the pair manifest, so every view already has a SHARP render, a mask
and an undistorted GT frame; a triplet refers to its two pairs by ``pair_id`` and takes cameras
from them.

Selection (proposal Sec. 2): tag the Gaussians that carry most of the rendered alpha in V2's
mask, and keep V3 if those Gaussians cover at least ``min_tag_cover`` of V3's mask and V3 is at
least ``min_v2v3_m`` from V2, so the test measures 3D consistency rather than copying V2. The
GPU part (tagging, coverage) is in ``masking/attribution.py``; this module holds the rules.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from sharp_repair.data import cameras
from sharp_repair.data.pairs import _ID_COMPONENT, _SEP, Pair


@dataclass(frozen=True)
class TripletCriteria:
    """Thresholds from ``configs/eval/triplets.yaml``."""

    min_v2v3_m: float = 0.15  # V3 at least this far from V2 (camera centres, meters)
    min_tag_cover: float = 0.5  # fraction of V3's mask the tagged Gaussians must cover
    tag_mass: float = 0.9  # tag the fewest Gaussians carrying this share of V2's mask alpha
    share_min: float = 0.5  # a V3 pixel is covered when tagged Gaussians carry >= this of its alpha
    min_mask_frac: float = 0.01  # V2 and V3 masks must cover at least this fraction of the image

    @classmethod
    def from_config(cls, cfg: dict) -> TripletCriteria:
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in cfg.items() if k in names})


@dataclass(frozen=True)
class Triplet:
    """One kept triplet. Cameras live in the two referenced pairs of the pair manifest."""

    triplet_id: str
    dataset: str
    scene: str
    v1_frame: str
    v2_frame: str
    v3_frame: str
    pair_v2: str  # pair_id of V1 -> V2
    pair_v3: str  # pair_id of V1 -> V3
    translation_v1v2: float  # meters
    translation_v1v3: float  # meters; triplets are binned by this
    dist_v2v3: float  # meters
    bin: str | None  # V1 -> V3 translation bin (the V3 pair's bin)
    v2_mask_frac: float  # fraction of V2's image in its mask
    v3_mask_frac: float  # fraction of V3's image in its mask
    v3_tag_cover: float  # fraction of V3's mask covered by the Gaussians tagged from V2's mask

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> Triplet:
        record = json.loads(line)
        expected = {f.name for f in fields(cls)}
        if set(record) != expected:
            raise ValueError(f"Triplet keys mismatch: {sorted(set(record) ^ expected)}")
        return cls(**record)


def make_triplet_id(dataset: str, scene: str, v1: str, v2: str, v3: str) -> str:
    """``<dataset>__<scene>__<v1>__<v2>__<v3>``; safe as a directory name."""
    parts = (dataset, scene, v1, v2, v3)
    for part in parts:
        if not _ID_COMPONENT.match(part) or _SEP in part:
            raise ValueError(f"Invalid triplet_id component: {part!r}")
    return _SEP.join(parts)


def read_triplets(path: str | Path) -> list[Triplet]:
    with open(path) as f:
        return [Triplet.from_json(line) for line in f if line.strip()]


def write_triplets(triplets: list[Triplet], path: str | Path) -> None:
    """Write ``<name>_triplets.jsonl``; refuses duplicate triplet_ids."""
    ids = [t.triplet_id for t in triplets]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate triplet_id")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in triplets:
            f.write(t.to_json() + "\n")


def view_distance(a: Pair, b: Pair) -> float:
    """Distance between the target cameras of two pairs (meters)."""
    return cameras.translation_distance(a.matrix("w2c_tgt"), b.matrix("w2c_tgt"))


def candidate_views(pairs: list[Pair]) -> list[tuple[Pair, Pair, float]]:
    """All ordered (V2 pair, V3 pair, V2-V3 distance) with a shared source and V2 != V3.

    Distance is not filtered here, so rejected candidates can be listed with their reason.
    """
    groups: dict[tuple[str, str, str], list[Pair]] = {}
    for p in pairs:
        groups.setdefault((p.dataset, p.scene, p.src_frame), []).append(p)
    out = []
    for group in groups.values():
        for p2 in group:
            for p3 in group:
                if p2.tgt_frame != p3.tgt_frame:
                    out.append((p2, p3, view_distance(p2, p3)))
    return out


def rejection(
    dist_v2v3: float,
    v2_mask_frac: float,
    v3_mask_frac: float,
    v3_tag_cover: float | None,
    criteria: TripletCriteria,
) -> str | None:
    """Why a candidate fails the criteria (first failing rule), or None if it is kept.

    ``v3_tag_cover`` may be None when it was not computed because an earlier rule failed.
    """
    if v2_mask_frac < criteria.min_mask_frac:
        return "v2_mask_small"
    if v3_mask_frac < criteria.min_mask_frac:
        return "v3_mask_small"
    if dist_v2v3 < criteria.min_v2v3_m:
        return "v2v3_too_close"
    if v3_tag_cover is None or v3_tag_cover < criteria.min_tag_cover:
        return "low_tag_cover"
    return None


def make_triplet(
    p2: Pair, p3: Pair, dist_v2v3: float, v2_mask_frac: float, v3_mask_frac: float, cover: float
) -> Triplet:
    if (p2.dataset, p2.scene, p2.src_frame) != (p3.dataset, p3.scene, p3.src_frame):
        raise ValueError(f"{p2.pair_id} and {p3.pair_id} do not share a source")
    return Triplet(
        triplet_id=make_triplet_id(p2.dataset, p2.scene, p2.src_frame, p2.tgt_frame, p3.tgt_frame),
        dataset=p2.dataset,
        scene=p2.scene,
        v1_frame=p2.src_frame,
        v2_frame=p2.tgt_frame,
        v3_frame=p3.tgt_frame,
        pair_v2=p2.pair_id,
        pair_v3=p3.pair_id,
        translation_v1v2=p2.translation_m,
        translation_v1v3=p3.translation_m,
        dist_v2v3=dist_v2v3,
        bin=p3.bin,
        v2_mask_frac=v2_mask_frac,
        v3_mask_frac=v3_mask_frac,
        v3_tag_cover=cover,
    )


def best_per_v3(triplets: list[Triplet]) -> list[Triplet]:
    """Keep one triplet per held-out view: the V2 whose tagged Gaussians cover most of V3's mask.

    Ties go to the farther V2. Order follows the input's first occurrence of each V3.
    """
    best: dict[str, Triplet] = {}
    for t in triplets:
        cur = best.get(t.pair_v3)
        if cur is None or (t.v3_tag_cover, t.dist_v2v3) > (cur.v3_tag_cover, cur.dist_v2v3):
            best[t.pair_v3] = t
    return list(best.values())

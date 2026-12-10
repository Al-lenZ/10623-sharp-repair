"""Triplet rules (data/triplets.py) and the CPU parts of masking/attribution.py."""

import numpy as np
import pytest
import torch

from sharp_repair.data import triplets as tri
from sharp_repair.data.pairs import Pair, make_pair_id
from sharp_repair.masking import attribution as attr
from sharp_repair.utils.io import load_yaml

K = [[500.0, 0, 480], [0, 500.0, 270], [0, 0, 1]]


def pose(center) -> list[list[float]]:
    """Identity rotation, camera centre at ``center``."""
    w2c = np.eye(4)
    w2c[:3, 3] = -np.asarray(center, dtype=np.float64)
    return w2c.tolist()


def pair(tgt: str, center, scene="s", src="f100", bin_="0.25-0.50") -> Pair:
    return Pair(
        pair_id=make_pair_id("dl3dv", scene, src, tgt),
        dataset="dl3dv",
        scene=scene,
        src_frame=src,
        tgt_frame=tgt,
        K_src=K,
        K_tgt=K,
        w2c_src=pose([0, 0, 0]),
        w2c_tgt=pose(center),
        scale=1.0,
        translation_m=float(np.linalg.norm(center)),
        bin=bin_,
        H=540,
        W=960,
    )


def test_candidate_views_within_one_source_only():
    a, b, c = pair("f101", [0.1, 0, 0]), pair("f110", [0.4, 0, 0]), pair("f090", [-0.3, 0, 0])
    other = pair("f101", [0.1, 0, 0], scene="t")
    cands = tri.candidate_views([a, b, c, other])
    assert len(cands) == 6  # 3 x 2 ordered pairs in scene s; t has a single target
    d = {(p2.tgt_frame, p3.tgt_frame): dist for p2, p3, dist in cands}
    assert d[("f101", "f110")] == pytest.approx(0.3)
    assert d[("f110", "f090")] == pytest.approx(0.7)
    assert all(p2.scene == p3.scene == "s" for p2, p3, _ in cands)


def test_rejection_rules_in_order():
    c = tri.TripletCriteria()
    assert tri.rejection(0.3, 0.005, 0.2, 0.9, c) == "v2_mask_small"
    assert tri.rejection(0.3, 0.2, 0.005, 0.9, c) == "v3_mask_small"
    assert tri.rejection(0.1, 0.2, 0.2, 0.9, c) == "v2v3_too_close"
    assert tri.rejection(0.3, 0.2, 0.2, 0.4, c) == "low_tag_cover"
    assert tri.rejection(0.3, 0.2, 0.2, None, c) == "low_tag_cover"
    assert tri.rejection(0.15, 0.01, 0.01, 0.5, c) is None  # thresholds are inclusive


def test_criteria_from_repo_config():
    c = tri.TripletCriteria.from_config(load_yaml("configs/eval/triplets.yaml"))
    assert (c.min_v2v3_m, c.min_tag_cover) == (0.15, 0.5)  # the proposal's numbers


def test_make_triplet_and_roundtrip(tmp_path):
    p2, p3 = pair("f101", [0.1, 0, 0]), pair("f110", [0.6, 0, 0], bin_="0.50-1.00")
    t = tri.make_triplet(p2, p3, 0.5, 0.05, 0.08, 0.7)
    assert t.triplet_id == "dl3dv__s__f100__f101__f110"
    assert (t.bin, t.translation_v1v3, t.pair_v3) == ("0.50-1.00", 0.6, p3.pair_id)
    tri.write_triplets([t], tmp_path / "t.jsonl")
    assert tri.read_triplets(tmp_path / "t.jsonl") == [t]
    with pytest.raises(ValueError):
        tri.write_triplets([t, t], tmp_path / "dup.jsonl")
    with pytest.raises(ValueError):
        tri.make_triplet(p2, pair("f110", [0.6, 0, 0], scene="t"), 0.5, 0.05, 0.08, 0.7)
    with pytest.raises(ValueError):
        tri.make_triplet_id("dl3dv", "s", "a__b", "c", "d")


def test_best_per_v3_keeps_highest_cover_then_farthest():
    v3 = pair("f120", [0.8, 0, 0])
    ts = [
        tri.make_triplet(pair("f101", [0.1, 0, 0]), v3, 0.7, 0.1, 0.1, 0.6),
        tri.make_triplet(pair("f110", [0.4, 0, 0]), v3, 0.4, 0.1, 0.1, 0.9),
        tri.make_triplet(pair("f090", [-0.3, 0, 0]), v3, 1.1, 0.1, 0.1, 0.9),
    ]
    other = tri.make_triplet(v3, pair("f101", [0.1, 0, 0]), 0.7, 0.1, 0.1, 0.55)
    best = tri.best_per_v3(ts + [other])
    assert [t.v2_frame for t in best] == ["f090", "f120"]


def test_tag_by_mass():
    w = torch.tensor([1.0, 5.0, 0.0, 3.0, 1.0])
    assert attr.tag_by_mass(w, 0.8).tolist() == [False, True, False, True, False]  # 5+3 = 8 of 10
    assert attr.tag_by_mass(w, 0.81).sum() == 3
    assert attr.tag_by_mass(w, 1.0).tolist() == [True, True, False, True, True]
    assert not attr.tag_by_mass(torch.zeros(4), 0.9).any()


def test_tag_cover_and_in_mask():
    share = np.array([[1.0, 0.6, 0.2], [0.0, 1.0, 0.0]])
    alpha = np.ones_like(share)
    mask = np.array([[1, 1, 1], [0, 0, 0]], bool)
    assert attr.tag_cover(share, mask, 0.5) == pytest.approx(2 / 3)
    assert attr.tag_cover(share, np.zeros_like(mask), 0.5) == 0.0
    assert attr.tag_in_mask(share, alpha, mask) == pytest.approx(1.8 / 2.8)

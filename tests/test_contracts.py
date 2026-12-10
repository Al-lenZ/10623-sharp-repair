"""Shared contracts: pair manifest, bins, output layout, metric rows."""

import numpy as np
import pytest

from sharp_repair.data.binning import assign_bin, bin_labels
from sharp_repair.data.pairs import Pair, make_pair_id, read_manifest, write_manifest
from sharp_repair.eval.aggregate import COLUMNS, MetricRow, append_rows
from sharp_repair.utils import paths

EDGES = [0.0, 0.25, 0.5, 1.0]


def _pair(tgt="000020", t=0.3):
    K = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
    eye = np.eye(4).tolist()
    return Pair(
        pair_id=make_pair_id("dl3dv", "scene01", "000010", tgt),
        dataset="dl3dv",
        scene="scene01",
        src_frame="000010",
        tgt_frame=tgt,
        K_src=K,
        K_tgt=K,
        w2c_src=eye,
        w2c_tgt=eye,
        scale=1.7,
        translation_m=t,
        bin=assign_bin(t, EDGES),
        H=480,
        W=640,
    )


def test_pair_id_rejects_separator_and_slashes():
    assert make_pair_id("tnt", "Barn", "001", "002") == "tnt__Barn__001__002"
    with pytest.raises(ValueError):
        make_pair_id("tnt", "a/b", "001", "002")
    with pytest.raises(ValueError):
        make_pair_id("tnt", "a__b", "001", "002")


def test_manifest_roundtrip(tmp_path):
    pairs = [_pair("000020"), _pair("000030", t=0.7)]
    path = tmp_path / "m.jsonl"
    write_manifest(pairs, path)
    assert read_manifest(path) == pairs
    assert pairs[0].matrix("w2c_src").shape == (4, 4)


def test_manifest_rejects_duplicates_and_bad_shapes(tmp_path):
    with pytest.raises(ValueError):
        write_manifest([_pair(), _pair()], tmp_path / "m.jsonl")
    with pytest.raises(ValueError):
        Pair(**{**_pair().__dict__, "w2c_src": np.eye(3).tolist()})


def test_bins():
    assert bin_labels(EDGES) == ["0.00-0.25", "0.25-0.50", "0.50-1.00"]
    assert assign_bin(0.0, EDGES) == "0.00-0.25"
    assert assign_bin(0.25, EDGES) == "0.25-0.50"
    assert assign_bin(1.0, EDGES) is None


def test_output_layout():
    d = paths.pair_dir("exp1_dl3dv", paths.STAGE_SHARP, "dl3dv__s__1__2")
    assert d.as_posix() == "outputs/exp1_dl3dv/sharp/dl3dv__s__1__2"
    assert paths.inpaint_stage("sd2") == "inpaint_sd2"
    assert paths.inpaint_sample(3) == "inpaint_3.png"
    assert paths.manifest_path("dl3dv_v1").as_posix() == "manifests/dl3dv_v1.jsonl"


def test_metric_rows(tmp_path):
    row = MetricRow("p", "dl3dv", "s", "0.00-0.25", 0.1, "sharp", "full", lpips_alex=0.3)
    csv_path = tmp_path / "metrics.csv"
    append_rows([row], csv_path)
    append_rows([row], csv_path)
    lines = csv_path.read_text().splitlines()
    assert lines[0].split(",") == COLUMNS
    assert len(lines) == 3
    with pytest.raises(ValueError):
        MetricRow("p", "dl3dv", "s", None, 0.1, "regression", "full")

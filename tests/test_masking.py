"""Disocclusion masking against exact ray-cast ground truth on synthetic scenes.

Scenes are rectangles in the source camera frame (the source camera is the world). Ground
truth for a target pixel: ray-cast the surface it sees, project that point into the source at
full precision, and call it visible if the source ray through that point hits it first.
"""

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

from sharp_repair.masking import coverage, forward_splat

H, W = 120, 160
F_PX = 150.0
K = np.array([[F_PX, 0, W / 2], [0, F_PX, H / 2], [0, 0, 1]])


def rect(center, e1, e2):
    """Rectangle center +- e1 +- e2 (half-extent vectors)."""
    return tuple(np.asarray(v, dtype=np.float64) for v in (center, e1, e2))


def wall(z, half=50.0):
    return rect([0, 0, z], [half, 0, 0], [0, half, 0])


def box(cx, cy, z0, z1, h):
    """Axis-aligned box: x, y in [c - h, c + h], z in [z0, z1]; all faces except the back."""
    zc, hz = (z0 + z1) / 2, (z1 - z0) / 2
    return [
        rect([cx, cy, z0], [h, 0, 0], [0, h, 0]),
        rect([cx - h, cy, zc], [0, h, 0], [0, 0, hz]),
        rect([cx + h, cy, zc], [0, h, 0], [0, 0, hz]),
        rect([cx, cy - h, zc], [h, 0, 0], [0, 0, hz]),
        rect([cx, cy + h, zc], [h, 0, 0], [0, 0, hz]),
    ]


def pixel_centers(h, w):
    v, u = np.mgrid[0:h, 0:w] + 0.5
    return u, v


def raycast(rects, K_, c2w, u, v):
    """z-depth in the camera c2w along rays through continuous pixel coords (u, v); inf = miss."""
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K_).T  # camera z = 1
    dirs, o = rays @ c2w[:3, :3].T, c2w[:3, 3]
    best = np.full(u.shape, np.inf)
    for c, e1, e2 in rects:
        n = np.cross(e1, e2)
        denom = dirs @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = ((c - o) @ n) / denom
        p = o + tt[..., None] * dirs
        a = (p - c) @ e1 / (e1 @ e1)
        b = (p - c) @ e2 / (e2 @ e2)
        hit = np.isfinite(tt) & (tt > 1e-9) & (np.abs(a) <= 1) & (np.abs(b) <= 1)
        best = np.where(hit & (tt < best), tt, best)
    return best


def look_at(center, target):
    """w2c (OpenCV) of a camera at ``center`` looking at ``target``, y roughly down."""
    z = np.asarray(target, float) - center
    z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    c2w[:3, 3] = center
    return np.linalg.inv(c2w)


def translate(x=0.0, y=0.0, z=0.0):
    """w2c of a camera moved by (x, y, z) from the source camera, same orientation."""
    T = np.eye(4)
    T[:3, 3] = -np.array([x, y, z])
    return T


def make_case(rects, T, K_tgt=K):
    """Source depth, target depth/alpha and the ground-truth mask for target pose T."""
    us, vs = pixel_centers(H, W)
    src_depth = raycast(rects, K, np.eye(4), us, vs)
    tgt_depth = raycast(rects, K_tgt, np.linalg.inv(T), us, vs)
    covered = np.isfinite(tgt_depth)
    P = np.stack([us, vs, np.ones_like(us)], -1) @ np.linalg.inv(K_tgt).T
    P = (P * np.where(covered, tgt_depth, 1.0)[..., None] - T[:3, 3]) @ T[:3, :3]
    z = P[..., 2]
    u, v = K[0, 0] * P[..., 0] / z + K[0, 2], K[1, 1] * P[..., 1] / z + K[1, 2]
    inside = covered & (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    z_hit = raycast(rects, K, np.eye(4), np.where(inside, u, 0.5), np.where(inside, v, 0.5))
    visible = inside & (np.abs(z_hit - z) < 1e-6 * z + 1e-9)
    return dict(
        src_depth=src_depth,
        tgt_depth=np.where(covered, tgt_depth, 0.0),
        tgt_alpha=covered.astype(np.float32),
        gt=covered & ~visible,
        inside=inside,
        T=T,
        K_tgt=K_tgt,
    )


def run(case, **kw):
    return forward_splat.compute_disocclusion(
        case["src_depth"], K, case["K_tgt"], case["T"], case["tgt_alpha"], case["tgt_depth"], **kw
    )


def agreement(pred, gt, tol=1):
    """(precision, recall) with a tol-pixel boundary tolerance."""
    st = np.ones((2 * tol + 1, 2 * tol + 1), bool)
    recall = (gt & binary_dilation(pred, st)).sum() / max(gt.sum(), 1)
    precision = (pred & binary_dilation(gt, st)).sum() / max(pred.sum(), 1)
    return precision, recall


TWO_PLANES = [rect([0, 0, 1.0], [0.25, 0, 0], [0, 0.2, 0]), wall(3.0)]
BOX_SCENE = box(0.0, 0.0, 1.5, 2.1, 0.3) + [wall(4.0)]


# --- basic properties ------------------------------------------------------------------------
@pytest.mark.parametrize("rects", [[wall(2.0)], TWO_PLANES, BOX_SCENE])
def test_identity_pose_has_no_disocclusion(rects):
    c = make_case(rects, np.eye(4))
    assert not c["gt"].any()
    res = run(c)
    assert not res.mask.any()
    assert res.supersample <= 2


def test_identity_without_target_depth():
    depth = np.full((48, 64), 2.0)
    Ks = np.array([[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1]])
    mask = forward_splat.disocclusion_mask(depth, Ks, Ks, np.eye(4), np.ones((48, 64)))
    assert not mask.any()


def test_identity_warp_reproduces_source_colors():
    c = make_case(TWO_PLANES, np.eye(4))
    rgb = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    res = run(c, src_rgb=rgb)
    np.testing.assert_array_equal(res.warped, rgb)


def test_uncovered_pixels_are_excluded():
    c = make_case(TWO_PLANES, translate(x=0.15))
    alpha = c["tgt_alpha"].copy()
    alpha[:, : W // 2] = 0.0
    res = forward_splat.compute_disocclusion(
        c["src_depth"], K, K, c["T"], alpha, c["tgt_depth"], alpha_min=0.01
    )
    assert not res.mask[:, : W // 2].any()
    assert res.mask[:, W // 2 :].any()
    assert (res.labels()[:, : W // 2] == forward_splat.UNCOVERED).all()


# --- single surfaces: nothing inside the source frustum is disoccluded ------------------------
@pytest.mark.parametrize(
    "T",
    [translate(x=0.3), translate(y=-0.2), translate(z=-0.5), look_at(np.zeros(3), [0.4, 0.1, 2])],
    ids=["right", "up", "back", "rotate"],
)
def test_single_wall_only_out_of_frustum(T):
    c = make_case([wall(2.0)], T)
    res = run(c)
    np.testing.assert_array_equal(res.in_src_frustum, c["inside"])
    assert not (res.mask & c["inside"]).any()
    # Everything the source never saw is flagged, apart from a 1 px frustum-boundary tolerance.
    _, recall = agreement(res.mask, c["gt"])
    assert recall == 1.0


def test_forward_motion_leaves_no_cracks():
    """Camera moves 60% of the way to a slanted wall: ~2.5x magnification."""
    slanted = [rect([0, 0, 2.0], [3.0, 0, 1.0], [0, 3.0, 0])]
    c = make_case(slanted, translate(z=1.2))
    res = run(c)
    assert res.magnification > 2.0
    assert res.supersample >= 3
    assert not (res.mask & c["inside"]).any()
    # With a single sample per pixel the same pair does crack.
    cracked = run(c, supersample=1)
    assert (cracked.mask & c["inside"]).sum() > 100


# --- occlusion ---------------------------------------------------------------------------------
@pytest.mark.parametrize("dx", [0.05, 0.15, -0.15])
def test_two_planes_disocclusion_strip(dx):
    c = make_case(TWO_PLANES, translate(x=dx))
    res = run(c)
    gt = c["gt"] & c["inside"]
    pred = res.mask & res.in_src_frustum
    precision, recall = agreement(pred, gt)
    assert precision > 0.98 and recall > 0.98
    # Strip width: f * |dx| * (1/z_fg - 1/z_bg) px, on the side the camera moves towards.
    width = F_PX * abs(dx) * (1 / 1.0 - 1 / 3.0)
    rows = pred[H // 2]
    assert abs(rows.sum() - width) <= 1.5
    cols = np.flatnonzero(rows)
    fg_cols = np.flatnonzero(np.isclose(c["tgt_depth"][H // 2], 1.0))
    if dx > 0:  # camera moves right: the background right of the foreground opens up
        assert cols.min() > fg_cols.max()
    else:
        assert cols.max() < fg_cols.min()


def test_box_side_face_needs_depth_test():
    """The target sees the right face of a deep box, which the source sees edge-on (not at all).

    Background the source did see lies behind that face in the target, so background samples
    land on it from behind; only the depth test rejects them.
    """
    deep_box = box(0.0, 0.0, 1.0, 3.0, 0.1)
    T = look_at(np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 2.0])
    c = make_case(deep_box + [wall(6.0)], T)
    us, vs = pixel_centers(H, W)
    on_face = np.isclose(raycast([deep_box[2]], K, np.linalg.inv(T), us, vs), c["tgt_depth"])
    assert on_face.sum() > 500 and c["gt"][on_face].all()
    interior = binary_erosion(on_face, np.ones((3, 3), bool))

    res = run(c)
    precision, recall = agreement(res.mask, c["gt"])
    assert precision > 0.99 and recall > 0.99
    assert res.mask[interior].all()  # the 3x3 depth window may give up the 1 px silhouette rim
    strict = run(c, depth_window=1)
    assert strict.mask[on_face].all()

    no_ztest = forward_splat.compute_disocclusion(c["src_depth"], K, K, T, c["tgt_alpha"])
    assert no_ztest.mask[interior].mean() < 0.5


def test_blended_source_edges_do_not_fill_holes():
    """SHARP's rendered depth blends foreground and background along edges ("flying pixels")."""
    c = make_case(TWO_PLANES, translate(x=0.15))
    d = c["src_depth"].copy()
    edge = binary_dilation(np.isclose(d, 1.0)) & ~np.isclose(d, 1.0)
    d[edge] = 2.0  # halfway, a 1 px ring around the foreground
    blurred = dict(c, src_depth=d)
    res = run(blurred)
    gt = c["gt"] & c["inside"]
    precision, recall = agreement(res.mask & res.in_src_frustum, gt)
    assert precision > 0.95 and recall > 0.98


def test_labels_and_stats():
    c = make_case(TWO_PLANES, translate(x=0.3))
    res = run(c)
    lab = res.labels()
    assert set(np.unique(lab)) <= {0, 1, 2, 3}
    assert ((lab == 1) | (lab == 2)).sum() == res.mask.sum()
    assert (lab == forward_splat.DISOCC_OUT_OF_FRUSTUM).any()  # the right edge of the view
    st = res.stats()
    assert st["disocc_frac"] == pytest.approx(
        st["disocc_in_frustum_frac"] + st["disocc_out_of_frustum_frac"]
    )


def test_remove_small_components():
    m = np.zeros((20, 20), bool)
    m[1, 1] = True
    m[5:10, 5:10] = True
    out = forward_splat.remove_small_components(m, 4)
    assert not out[1, 1] and out[5:10, 5:10].all()
    np.testing.assert_array_equal(forward_splat.remove_small_components(m, 0), m)


# --- coverage ------------------------------------------------------------------------------------
def test_coverage_full_alpha_is_one():
    assert coverage.coverage(np.ones((48, 64))) == pytest.approx(1.0)


def test_coverage_in_frustum():
    alpha = np.zeros((4, 4))
    alpha[:, :2] = 1.0
    assert coverage.coverage(alpha) == pytest.approx(0.5)
    inside = np.zeros((4, 4), bool)
    inside[:, :3] = True
    assert coverage.coverage(alpha, in_frustum=inside) == pytest.approx(2 / 3)
    assert np.isnan(coverage.coverage(alpha, in_frustum=np.zeros((4, 4), bool)))

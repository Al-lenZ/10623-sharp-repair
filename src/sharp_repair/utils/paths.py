"""Output layout: outputs/<exp>/<stage>/<pair_id>/ — mirrored to s3://<bucket>/outputs/.

This is a shared contract (see docs/conventions.md). Use these helpers rather than
building paths by hand.
"""

from __future__ import annotations

from pathlib import Path

OUTPUTS_ROOT = Path("outputs")
MANIFESTS_ROOT = Path("manifests")

# Stage names
STAGE_SHARP = "sharp"
STAGE_MASKS = "masks"
STAGE_INPAINT = "inpaint"  # use inpaint_stage(backbone) for the per-backbone directory
STAGE_COLOR_OPT = "color_opt"

# Per-pair file names
GAUSSIANS = "gaussians.ply"
RENDER = "render.png"
ALPHA = "alpha.npy"
DEPTH = "depth.npy"
MASK_DISOCC = "mask_disocc.png"
METRICS_CSV = "metrics.csv"


def inpaint_stage(backbone: str) -> str:
    return f"{STAGE_INPAINT}_{backbone}"


def inpaint_sample(k: int) -> str:
    """File name of the k-th inpainting sample, e.g. ``inpaint_0.png``."""
    return f"inpaint_{k}.png"


def pair_dir(exp: str, stage: str, pair_id: str, root: str | Path = OUTPUTS_ROOT) -> Path:
    return Path(root) / exp / stage / pair_id


def metrics_csv(exp: str, root: str | Path = OUTPUTS_ROOT) -> Path:
    return Path(root) / exp / METRICS_CSV


def manifest_path(name: str, root: str | Path = MANIFESTS_ROOT) -> Path:
    """e.g. manifest_path("dl3dv_v1") -> manifests/dl3dv_v1.jsonl"""
    return Path(root) / f"{name}.jsonl"

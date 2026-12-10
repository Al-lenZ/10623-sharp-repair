"""Config and image I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as sRGB uint8 (H, W, 3) — the format SHARP's predict_image expects."""
    return np.asarray(Image.open(path).convert("RGB"))


def write_rgb(image: np.ndarray, path: str | Path) -> None:
    """Write an sRGB uint8 (H, W, 3) image."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)

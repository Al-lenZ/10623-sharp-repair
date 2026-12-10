"""Run SHARP with the dataset's real focal length.

Do not use the ``sharp predict`` CLI: it reads EXIF and falls back to 30 mm.
Build the predictor as ``sharp/cli/predict.py`` does, then call
``predict_image(predictor, image, f_px, device)`` directly.
"""

from __future__ import annotations

from pathlib import Path


def load_predictor(checkpoint: str | Path, device: str = "cuda"):
    """create_predictor(PredictorParams()) + load_state_dict + eval().to(device)."""
    raise NotImplementedError


def predict(predictor, image_rgb_uint8, f_px: float, device: str = "cuda"):
    """Return SHARP Gaussians (source camera frame, meters, linear RGB)."""
    raise NotImplementedError

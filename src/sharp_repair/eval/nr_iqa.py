"""No-reference image quality (MUSIQ or CLIP-IQA, via pyiqa), scored per patch.

Which one we report is chosen by scripts/select_nr_iqa.py (the score must rank a real fill
above a blurred fill and above a texture pasted from another scene) and recorded as ``nr_iqa``
in configs/eval/metrics.yaml. Higher is better for both.
"""

from __future__ import annotations

from functools import cache

import torch

CANDIDATES = ("musiq", "clipiqa")


@cache
def _model(name: str, device: torch.device):
    import pyiqa

    return pyiqa.create_metric(name, device=device, as_loss=False)


def scorer(name: str, device: torch.device):
    """Return fn(patches (N, 3, h, w) in [0, 1]) -> (N,) scores on CPU."""
    model = _model(name, torch.device(device))
    if model.lower_better:
        raise ValueError(f"{name}: expected a higher-is-better metric")

    @torch.no_grad()
    def fn(patches: torch.Tensor) -> torch.Tensor:
        return model(patches.clamp(0, 1)).reshape(-1).float().cpu()

    return fn

"""Translation bins (meters). Edges come from configs/eval/bins.yaml."""

from __future__ import annotations

from collections.abc import Sequence


def bin_label(lo: float, hi: float) -> str:
    """Label for the bin [lo, hi), e.g. ``"0.25-0.50"``."""
    return f"{lo:.2f}-{hi:.2f}"


def bin_labels(edges: Sequence[float]) -> list[str]:
    return [bin_label(lo, hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]


def assign_bin(translation_m: float, edges: Sequence[float]) -> str | None:
    """Return the label of the bin containing ``translation_m``, or None if outside."""
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if lo <= translation_m < hi:
            return bin_label(lo, hi)
    return None

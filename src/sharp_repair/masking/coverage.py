"""Coverage = fraction of in-frustum target pixels with rendered alpha above a threshold."""

from __future__ import annotations

import numpy as np


def coverage(
    alpha: np.ndarray, threshold: float = 0.5, in_frustum: np.ndarray | None = None
) -> float:
    """Fraction of target pixels with ``alpha > threshold``, over ``in_frustum`` if given.

    Returns nan when ``in_frustum`` selects no pixel.
    """
    covered = np.asarray(alpha) > threshold
    if in_frustum is not None:
        in_frustum = np.asarray(in_frustum, dtype=bool)
        if not in_frustum.any():
            return float("nan")
        covered = covered[in_frustum]
    return float(covered.mean())

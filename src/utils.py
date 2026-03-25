"""
Generic utility functions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def calculate_autocorrelation(time_series: ArrayLike, lag: int = 1, demean: bool = True) -> float:
    """
    Compute the lag-k autocorrelation of a one-dimensional series.

    Parameters
    ----------
    time_series : ArrayLike
        One-dimensional input array.
    lag : int, default=1
        Positive lag order.
    demean : bool, default=True
        Whether to subtract the mean before computing the coefficient.

    Returns
    -------
    float
        Autocorrelation in the range [-1, 1].
    """
    x = np.asarray(time_series, dtype=float)
    if x.ndim != 1:
        raise ValueError("time_series must be one-dimensional")
    if lag <= 0 or lag >= x.size:
        raise ValueError("lag must be between 1 and len(time_series)-1")
    if demean:
        x = x - x.mean()
    x1 = x[:-lag]
    x2 = x[lag:]
    denom = np.sqrt(np.sum(x1**2) * np.sum(x2**2))
    if denom == 0:
        return 0.0
    return float(np.sum(x1 * x2) / denom)

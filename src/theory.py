"""
Core theory utilities for the phase-transition model.

This module computes psychological sensitivity chi, the critical point rc,
Ginzburg-Landau parameters, and the effective potential. The implementation
tracks the Phase 1 derivations documented in `docs/internal/DEVELOPMENT.md`
and `legacy/source_materials/Methods.md`:
- chi: the response slope implied by probability mass near the threshold
  boundary (Methods Eq. 5 intuition).
- rc: the analytic critical point obtained from the stability condition
  chi * Gamma = 1 (Methods Eq. 8).
- GL parameters: alpha = rc - r, with u > 0 controlling saturation.
- Potential: V(q) = 0.5 * alpha * q^2 + 0.25 * u * q^4 (Methods Eq. 10).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import binom


def calculate_chi(phi: float, theta: float, k_avg: int) -> float:
    """
    Compute psychological sensitivity χ = dS/dp|_{p=0.5} using the
    probability mass of a binomial distribution near the threshold boundary.

    Methods Eq. 5 assumes symmetric thresholds (phi = 1 - theta), so a small
    risk perturbation mainly moves individuals who sit close to the boundary.
    The response slope is therefore proportional to boundary probability mass.
    We approximate this quantity by summing the binomial PMF at the two
    thresholds and scaling by k_avg, which yields a sensitivity range where
    χ can exceed 2.

    Parameters
    ----------
    phi : float
        Upper threshold, typically between 0.5 and 1, with phi ≈ 1 - theta.
    theta : float
        Lower threshold.
    k_avg : int
        Number of signals sampled per agent at each step. This must match the
        ABM setting in `NetworkConfig.sample_n`. When the ABM uses
        `sample_mode="fixed"`, `k_avg = sample_n`; when it uses
        `sample_mode="degree"`, `k_avg ≈ avg_degree`.

    Returns
    -------
    float
        Approximate response slope.

    Example
    -------
    >>> chi = calculate_chi(phi=0.54, theta=0.46, k_avg=50)
    >>> print(f"chi = {chi:.3f}")  # about 9.6
    """
    if k_avg <= 0:
        raise ValueError("k_avg must be a positive integer")

    n = int(round(k_avg))
    p0 = 0.5
    k_high = int(round(phi * n))
    k_low = int(round(theta * n))

    pmf_high = binom.pmf(k_high, n, p0)
    pmf_low = binom.pmf(k_low, n, p0)

    # Under symmetric thresholds, pmf_high ≈ pmf_low; multiplying by n
    # rescales the quantity to the macroscopic sensitivity level.
    chi = n * (pmf_high + pmf_low)
    return float(chi)


def calculate_rc(n_m: float, n_w: float, chi: ArrayLike) -> np.ndarray:
    """
    Compute the critical removal ratio r_c.

    Under the symmetric assumption p_main = (1 - q) / 2 and
    p_we = 0.5 + q / 2, the derivation is:
    1. Feedback gradient Γ = ∂p_env/∂q|_{q=0}
       = [r·n_w - (1-r)·n_m] / {2·[(1-r)·n_m + r·n_w]}
    2. Solve the stability condition χ·Γ = 1 for r_c.
    3. The resulting closed form is
       r_c = n_m(χ+2) / [n_m(χ+2) + n_w(χ-2)].

    Parameters
    ----------
    n_m : float
        Mainstream-media base count, must be positive.
    n_w : float
        We-media base count, must be positive.
    chi : ArrayLike
        Psychological sensitivity, scalar or array.

    Returns
    -------
    np.ndarray
        Critical ratio with the same shape as chi.

    Notes
    -----
    - When χ < 2, the denominator term (χ - 2) becomes negative, which may
      produce r_c > 1 (no transition) or r_c < 0.
    - When χ = 2, r_c = 1 defines the critical boundary.
    - When χ > 2, 0 < r_c < 1 and a phase transition is possible.
    """
    if n_m <= 0 or n_w <= 0:
        raise ValueError("n_m and n_w must be positive")

    chi_arr = np.asarray(chi, dtype=float)
    numerator = n_m * (chi_arr + 2.0)
    denominator = n_m * (chi_arr + 2.0) + n_w * (chi_arr - 2.0)

    # Handle the singular case where the denominator becomes zero.
    with np.errstate(divide='ignore', invalid='ignore'):
        rc = numerator / denominator
        # Set singular cases to inf, corresponding to no finite transition point.
        rc = np.where(np.isclose(denominator, 0.0), np.inf, rc)

    return rc


def get_gl_params(r: ArrayLike, rc: float, u: float = 1.0) -> Tuple[np.ndarray, float]:
    """
    Map the control parameter r to the GL coefficients.

    Parameters
    ----------
    r : ArrayLike
        Current removal ratio, scalar or array.
    rc : float
        Critical point.
    u : float, default=1.0
        Saturation coefficient.

    Returns
    -------
    tuple[np.ndarray, float]
        alpha with the same shape as r, and u returned for convenience.
    """
    alpha = np.asarray(rc - np.asarray(r, dtype=float), dtype=float)
    return alpha, float(u)


def potential_energy(q: ArrayLike, alpha: float, u: float = 1.0) -> np.ndarray:
    """
    Compute the effective potential V(q) = 0.5 * alpha * q^2 + 0.25 * u * q^4.

    Parameters
    ----------
    q : ArrayLike
        Polarization coordinate, scalar or array.
    alpha : float
        Quadratic coefficient determined by r_c - r.
    u : float
        Quartic coefficient. It must remain positive so that the potential is bounded.

    Returns
    -------
    np.ndarray
        Potential values with the same shape as q.
    """
    q_arr = np.asarray(q, dtype=float)
    return 0.5 * alpha * q_arr**2 + 0.25 * u * q_arr**4

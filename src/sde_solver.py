"""
SDE solver used to validate stochastic dynamics under the GL potential (Phase 2).

Core equation (approximate form of Methods Eq. 9):
    dq = (-alpha*q - u*q^3) dt + sigma * sqrt(dt) * N(0,1)

The drift term corresponds to V'(q) = alpha*q + u*q^3 and the noise term has
variance sigma^2. The stationary density satisfies
P(q) ∝ exp(-V(q)/D), where D = sigma^2 / 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from .theory import potential_energy


@dataclass
class SDEConfig:
    alpha: float
    u: float = 1.0
    sigma: float = 0.2
    dt: float = 1e-2
    steps: int = 10_000
    n_trajectories: int = 1
    seed: Optional[int] = None


def euler_maruyama_step(q: np.ndarray, alpha: float, u: float, sigma: float, dt: float, rng: np.random.Generator) -> np.ndarray:
    """
    Execute one Euler-Maruyama update step.

    The update is
    q_{t+1} = q_t + (-alpha*q_t - u*q_t^3) dt + sigma * sqrt(dt) * xi_t,
    where xi_t ~ N(0, 1).
    """
    noise = rng.standard_normal(q.shape, dtype=float)
    drift = (-alpha * q - u * q**3) * dt
    diffusion = sigma * np.sqrt(dt) * noise
    return q + drift + diffusion


def run_sde_simulation(
    config: SDEConfig,
    q0: ArrayLike = 0.0,
    record_interval: int = 1,
    log_interval: Optional[int] = None,
    progress_fn: Optional[Callable[[int, int, float, np.ndarray], None]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run Langevin dynamics for one or multiple trajectories and return time series outputs.

    Parameters
    ----------
    config : SDEConfig
        Simulation configuration containing alpha, u, sigma, dt, steps,
        n_trajectories, and seed.
    q0 : ArrayLike, default=0.0
        Initial condition. A scalar is broadcast to all trajectories.
    record_interval : int, default=1
        Record every `record_interval` steps. Values larger than 1 perform
        temporal subsampling to reduce storage.
    log_interval : int, optional
        Interval for calling `progress_fn`. Choose a multiple of
        `record_interval` to limit overhead.
    progress_fn : callable, optional
        Callback with signature `progress_fn(step, total, t, q)` for custom
        progress reporting.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Recorded timestamps `t` with shape [T,] and trajectory matrix
        `q_traj` with shape [T, n_trajectories].
    """
    rng = np.random.default_rng(config.seed)
    n_traj = int(config.n_trajectories)

    q = np.broadcast_to(np.asarray(q0, dtype=float), (n_traj,)).copy()
    times = []
    records = []

    for step in range(config.steps):
        t = step * config.dt
        if step % record_interval == 0:
            times.append(t)
            records.append(q.copy())
        q = euler_maruyama_step(q, config.alpha, config.u, config.sigma, config.dt, rng)
        if log_interval and progress_fn and (step + 1) % log_interval == 0:
            progress_fn(step + 1, config.steps, t + config.dt, q)

    # Record the final step.
    times.append(config.steps * config.dt)
    records.append(q.copy())

    t_arr = np.asarray(times, dtype=float)
    q_arr = np.stack(records, axis=0)  # [T, n_traj]
    return t_arr, q_arr


def theoretical_pdf(q: ArrayLike, alpha: float, u: float, sigma: float) -> np.ndarray:
    """
    Evaluate the stationary density P(q) ∝ exp(-V(q)/D), where D = sigma^2 / 2.
    The returned density is normalized numerically.
    """
    q_arr = np.asarray(q, dtype=float)
    V = potential_energy(q_arr, alpha=alpha, u=u)
    D = sigma**2 / 2.0
    unnorm = np.exp(-V / D)

    # Numerical normalization via the trapezoidal rule.
    # `np.trapezoid` also works for non-uniform q grids.
    norm = np.trapezoid(unnorm, q_arr)
    if norm <= 0:
        raise ValueError("Normalization constant must be positive; check the parameters or q range.")
    return unnorm / norm

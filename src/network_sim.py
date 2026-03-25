"""
Network-based agent simulation (Phase 3).

Key features
------------
- Supports BA and ER graph generation via networkx.
- Local perception combines the global media signal p_env with the fraction
  of high-arousal neighbors, weighted by beta.
- State updates follow threshold rules S_i ∈ {H, M, L} determined by p_i and
  agent thresholds (phi_i, theta_i).
- The simulator records Q(t) and A(t) at every step.

When beta = 0 and the thresholds are symmetric, the model reduces to the
homogeneous-mixing approximation, which is useful for comparing against the
theoretical rc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import networkx as nx
import numpy as np
from numpy.typing import ArrayLike

try:  # Optional acceleration: sparse multiplication for neighbor-high counts
    from scipy.sparse import csr_matrix  # type: ignore
except Exception:  # pragma: no cover - fall back to pure Python if scipy is unavailable
    csr_matrix = None

STATE_HIGH = 1
STATE_MEDIUM = 0
STATE_LOW = -1


@dataclass
class NetworkConfig:
    """
    Configuration for the network agent model.

    Mapping between theory and simulation
    -------------------------------------
    - `theory.calculate_chi(k_avg)` maps to:
      - `sample_n` when `sample_mode="fixed"`
      - `avg_degree` approximately when `sample_mode="degree"`
    - To validate the theoretical rc, prefer `sample_mode="fixed"` and set
      `sample_n` equal to the `k_avg` used in the theoretical calculation.
    """
    n: int  # Number of nodes
    avg_degree: float  # Average degree used for graph generation
    model: Literal["ba", "er"] = "ba"  # Graph model: BA scale-free or ER random
    beta: float = 0.0  # Strength of high-arousal neighbor influence (0 = no local coupling)
    update_rate: float = 0.1  # Fraction of nodes updated each step (0.1 = 10%)
    # Time-scale convention (recommended for sweep-based comparisons):
    # - Each ABM step updates only `update_rate` of the nodes, so one "sweep"
    #   can be interpreted as one average full-population update.
    # - Sweep time is t_sweep = t_step * update_rate. For example, when
    #   update_rate = 0.1, roughly 10 steps ≈ 1 sweep.
    # - If autocorrelation is measured in step lags, an ABM lag of k steps
    #   corresponds to a sweep lag of about k * update_rate.
    # - update_rate = 1.0 may introduce periodic oscillations or spurious
    #   correlation; smaller values are recommended.
    init_state: Literal["random", "medium"] = "random"  # Initial state: random or all-medium
    sample_mode: Literal["degree", "fixed"] = "degree"  # Signal sampling mode
    sample_n: int = 50  # Fixed sample count when sample_mode="fixed"
    # Important: match sample_n to the k_avg used in theory.calculate_chi() when validating rc.
    symmetric_mode: bool = False  # True: ideal symmetric case; False: empirical asymmetric case
    r: float = 0.5  # Mainstream-media removal ratio
    n_m: float = 10.0  # Mainstream-media base count
    n_w: float = 5.0  # We-media base count
    phi: float = 0.6  # High-arousal threshold
    theta: float = 0.4  # Low-arousal threshold
    seed: Optional[int] = None  # Random seed
    # Local-coupling convention used when beta > 0:
    # - "high_only": count only high-arousal neighbors (default; asymmetric input)
    # - "symmetric": construct a symmetric local probability
    #   p_local = 0.5 + q_local/2 from neighbors in high/low/medium states,
    #   where q_local = (n_high - n_low) / deg and medium contributes the 0.5 baseline.
    local_mode: Literal["high_only", "symmetric"] = "high_only"


def generate_network(cfg: NetworkConfig) -> nx.Graph:
    rng = np.random.default_rng(cfg.seed)
    if cfg.model == "ba":
        m = max(1, int(round(cfg.avg_degree / 2)))
        g = nx.barabasi_albert_graph(cfg.n, m, seed=cfg.seed)
    elif cfg.model == "er":
        p = cfg.avg_degree / max(cfg.n - 1, 1)
        g = nx.erdos_renyi_graph(cfg.n, p, seed=cfg.seed)
        if not nx.is_connected(g):
            # Ensure connectivity by keeping the largest connected component and relabeling nodes to 0..n-1.
            largest = max(nx.connected_components(g), key=len)
            g = g.subgraph(largest).copy()
            g = nx.convert_node_labels_to_integers(g, first_label=0)
        else:
            g = nx.convert_node_labels_to_integers(g, first_label=0)
    else:
        raise ValueError("Unsupported model; choose 'ba' or 'er'")

    # Cache adjacency lists for faster access.
    nx.set_node_attributes(g, {i: list(g.neighbors(i)) for i in g.nodes}, "neighbors")
    return g


class NetworkAgentModel:
    def __init__(self, cfg: NetworkConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.g = generate_network(cfg)
        self.n = self.g.number_of_nodes()
        # Cache node degrees for degree-based signal sampling.
        self.degrees = np.array([deg for _, deg in self.g.degree()], dtype=int)
        # Cache a sparse adjacency matrix when scipy is available for fast neighbor counts.
        self._adj_csr: Optional["csr_matrix"] = None
        if csr_matrix is not None:
            try:
                # networkx>=3 recommends to_scipy_sparse_array; this also works on older versions.
                self._adj_csr = nx.to_scipy_sparse_array(self.g, format="csr", dtype=np.int8)  # type: ignore[assignment]
            except Exception:
                self._adj_csr = None
        # Thresholds could be heterogeneous by agent; here they are kept global for simplicity.
        self.phi = np.full(self.n, cfg.phi, dtype=float)
        self.theta = np.full(self.n, cfg.theta, dtype=float)
        # Initialize either random three-way states or an all-medium baseline for stability checks.
        if cfg.init_state == "random":
            probs = np.array([1 / 3, 1 / 3, 1 / 3])
            self.state = self.rng.choice(
                [STATE_LOW, STATE_MEDIUM, STATE_HIGH], size=self.n, p=probs
            )
        elif cfg.init_state == "medium":
            self.state = np.full(self.n, STATE_MEDIUM, dtype=int)
        else:
            raise ValueError("init_state must be either 'random' or 'medium'")

    def _macro_stats(self) -> Tuple[float, float, int, int]:
        n_high = int(np.sum(self.state == STATE_HIGH))
        n_low = int(np.sum(self.state == STATE_LOW))
        q = (n_high - n_low) / self.n
        a = (n_high + n_low) / self.n
        return q, a, n_high, n_low

    def _global_env(self, q: float, a: float) -> float:
        # Follow Methods Eq. (1)(2)(3).
        p_main = (1 - q) / 2.0
        if self.cfg.symmetric_mode:
            # Ideal symmetric case: p_we = 0.5 at q = 0, mirroring mainstream for rc validation.
            p_we = 0.5 + q / 2.0
        else:
            # Empirical asymmetric case: p_we depends on activity and polarization, allowing a cooling bias when a < 1.
            p_we = (a + q) / 2.0
        num = (1 - self.cfg.r) * self.cfg.n_m * p_main + self.cfg.r * self.cfg.n_w * p_we
        denom = (1 - self.cfg.r) * self.cfg.n_m + self.cfg.r * self.cfg.n_w
        return num / denom

    def _local_perception(self, p_env: float) -> np.ndarray:
        beta = float(self.cfg.beta)
        if beta == 0.0:
            return np.full(self.n, float(np.clip(p_env, 0.0, 1.0)), dtype=float)

        # Neighbor statistics, using sparse acceleration when available.
        if self.cfg.local_mode == "high_only":
            if self._adj_csr is not None:
                high_vec = (self.state == STATE_HIGH).astype(np.int8, copy=False)
                neighbor_high = np.asarray(self._adj_csr.dot(high_vec), dtype=float).reshape(-1)
            else:
                neighbor_high = np.zeros(self.n, dtype=float)
                for node in self.g.nodes:
                    nbrs = self.g.nodes[node]["neighbors"]
                    if not nbrs:
                        continue
                    neighbor_high[node] = np.sum(self.state[nbrs] == STATE_HIGH)
            local_num = beta * neighbor_high
        elif self.cfg.local_mode == "symmetric":
            # q_local = (n_high - n_low) / deg, which can be computed from the sum of neighbor states (state ∈ {-1,0,1}).
            if self._adj_csr is not None:
                state_vec = self.state.astype(np.int8, copy=False)
                neighbor_sum = np.asarray(self._adj_csr.dot(state_vec), dtype=float).reshape(-1)
            else:
                neighbor_sum = np.zeros(self.n, dtype=float)
                for node in self.g.nodes:
                    nbrs = self.g.nodes[node]["neighbors"]
                    if not nbrs:
                        continue
                    neighbor_sum[node] = float(np.sum(self.state[nbrs]))
            local_num = beta * (0.5 * self.degrees + 0.5 * neighbor_sum)
        else:
            raise ValueError("local_mode must be either 'high_only' or 'symmetric'")

        # p_i = (global_num + beta * k_high) / (global_den + beta * k_i).
        # In practice we combine the global baseline with the local contribution directly.
        base_num = p_env * ((1 - self.cfg.r) * self.cfg.n_m + self.cfg.r * self.cfg.n_w)
        base_den = (1 - self.cfg.r) * self.cfg.n_m + self.cfg.r * self.cfg.n_w

        local_den = beta * self.degrees

        denom = base_den + local_den
        # Avoid division by zero: isolated nodes respond only to the global signal.
        denom_safe = np.where(denom == 0, base_den, denom)
        num = base_num + local_num
        p_i = num / denom_safe
        return np.clip(p_i, 0.0, 1.0)

    def _update_states(self, p_i: np.ndarray) -> None:
        # Option A: degree-based sampling; Option B: fixed sample count for homogeneous-mixing comparisons.
        if self.cfg.sample_mode == "degree":
            N_SAMPLES = np.maximum(self.degrees, 1)
        elif self.cfg.sample_mode == "fixed":
            N_SAMPLES = np.full(self.n, max(1, int(self.cfg.sample_n)), dtype=int)
        else:
            raise ValueError("sample_mode must be either 'degree' or 'fixed'")

        signal_counts = self.rng.binomial(n=N_SAMPLES, p=p_i)
        perceived_risk = signal_counts / N_SAMPLES
        new_state = np.where(
            perceived_risk >= self.phi,
            STATE_HIGH,
            np.where(perceived_risk <= self.theta, STATE_LOW, STATE_MEDIUM),
        )
        # Use asynchronous updating to avoid periodic oscillations induced by full synchrony.
        update_mask = self.rng.random(self.n) < self.cfg.update_rate
        self.state = np.where(update_mask, new_state, self.state)

    def step(self) -> Tuple[float, float]:
        q, a, _, _ = self._macro_stats()
        p_env = self._global_env(q, a)
        p_i = self._local_perception(p_env)
        self._update_states(p_i)
        q_new, a_new, _, _ = self._macro_stats()
        return q_new, a_new

    def run(self, steps: int, record_interval: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        times = []
        q_records = []
        a_records = []
        for step in range(steps):
            if step % record_interval == 0:
                q, a, _, _ = self._macro_stats()
                times.append(step)
                q_records.append(q)
                a_records.append(a)
            self.step()
        # Record the final step.
        q, a, _, _ = self._macro_stats()
        times.append(steps)
        q_records.append(q)
        a_records.append(a)
        return (
            np.asarray(times, dtype=float),
            np.asarray(q_records, dtype=float),
            np.asarray(a_records, dtype=float),
        )

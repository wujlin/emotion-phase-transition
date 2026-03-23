# Competing Feedback Channels Drive Phase Transitions in Collective Emotion

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains the source code, simulation scripts, and figure-generation pipelines for the paper:

> **Competing feedback channels drive phase transitions in collective emotion**
> Jinlin Wu and Zhihang Liu
> *Chaos, Solitons & Fractals* (under review)

---

## Overview

We develop a mixed-feedback model of collective emotion in which a **stabilizing mainstream channel** and an **amplifying user-generated channel** compete to shape public emotional states. The model predicts:

1. A **pitchfork bifurcation** at a critical channel-balance ratio $r_c$, derived analytically via mean-field theory and Ginzburg–Landau reduction.
2. A **direction–intensity decomposition**: system activity (moderate-buffer depletion) rises *before* polarization direction is selected, providing an early-warning indicator.
3. **Network robustness**: agent-based simulations on Erdős–Rényi and Barabási–Albert networks confirm the transition under finite-size fluctuations.
4. **Empirical signatures** in COVID-19 social-media data (Weibo): elevated activity predicts larger polarization jumps, and user-generated dominance covaries with higher volatility.

---

## Repository Structure

```
emotion-phase-transition/
├── src/                        # Core library
│   ├── theory.py               # Mean-field: χ, r_c, GL potential
│   ├── network_sim.py          # Agent-based model (ER/BA networks)
│   ├── sde_solver.py           # Stochastic differential equation solver
│   ├── plot_style.py           # Unified plotting style
│   ├── utils.py                # Shared utilities
│   └── empirical/              # Empirical analysis modules
│       ├── classifier.py       # Media-type classification
│       ├── data_loader.py      # Corpus loading & filtering
│       ├── time_series.py      # Time-series construction
│       ├── llm_annotator.py    # LLM-based annotation (Qwen3-8B)
│       ├── hypothesis_test.py  # Statistical testing
│       └── ...
├── scripts/                    # Simulation & analysis entry points
│   ├── run_csd_abm.py          # Critical slowing down (ABM)
│   ├── run_finite_size_binder.py   # Binder cumulant analysis
│   ├── run_note4_*_sweep.py    # Parameter landscape sweeps
│   ├── run_note7_empirical.py  # Empirical hypothesis tests
│   ├── network_validation.py   # Network topology validation
│   └── ...
├── notebooks/                  # Figure generation & analysis
│   ├── 01–07_*.ipynb           # Step-by-step analysis notebooks
│   ├── 99_Paper_Figures.ipynb  # Master figure notebook
│   ├── make_fig*.py            # Individual figure scripts
│   ├── make_supp_*.py          # Supplementary figure scripts
│   └── regenerate_all_figures.sh
├── tests/                      # Unit tests
├── data/config/                # Configuration files
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Environment Setup

```bash
conda create -n ept python=3.11 -y
conda activate ept
pip install -r requirements.txt
```

### 2. Reproduce Key Results

**Mean-field theory & effective potential (Fig. 1):**
```bash
cd notebooks
python make_fig1a_bifurcation.py
python make_fig1b_potential.py
python make_fig1c_sym_asym_qa.py
```

**Agent-based simulations (Fig. 2):**
```bash
# Run simulations (may take ~30 min on GPU-equipped machine)
python ../scripts/network_validation.py
# Generate figures
python make_fig2a_network_validation.py
python make_fig2b_binder_u4.py
python make_fig2c_activity.py
```

**Critical slowing down (Fig. 3):**
```bash
python ../scripts/run_csd_abm.py
python make_fig3a_csd_scaling.py
python make_fig3b_csd_sde_vs_abm.py
python make_fig3c_csd_timeseries.py
```

**Parameter landscape (Fig. 4):**
```bash
python ../scripts/run_note4_k_sweep_abm.py
python ../scripts/run_note4_ratio_sweep_abm.py
python ../scripts/run_note4_beta_sweep.py
python make_fig4a_rc_landscape.py
python make_fig4b_k_effect.py
python make_fig4c_media_ratio.py
python make_fig4d_beta_effect.py
```

**Regenerate all figures at once:**
```bash
bash regenerate_all_figures.sh
```

### 3. Empirical Analysis

The empirical analysis requires the annotated Weibo corpus, which is not included due to platform terms of service. Aggregated segment-level statistics are available from the corresponding authors upon request.

```bash
python ../scripts/run_note7_empirical.py --help
```

---

## Key Modules

### `src/theory.py`
Analytical calculations: psychological sensitivity χ, critical channel-balance ratio $r_c$, Ginzburg–Landau coefficients (α, u), and effective potential $V_{\text{eff}}(q)$.

### `src/network_sim.py`
Agent-based model on configurable network topologies (ER, BA). Supports symmetric and activity-coupled regimes, with adjustable parameters for thresholds (φ, θ), information density (k), media ratio ($n_w/n_m$), and local coupling (β).

### `src/sde_solver.py`
Euler–Maruyama solver for the reduced stochastic dynamics near criticality. Used to validate critical slowing down signatures against ABM results.

---

## Data Availability

- **Simulation data**: All simulation outputs can be regenerated using the scripts in this repository.
- **Empirical data**: The raw Weibo corpus is subject to platform terms of service. Anonymized, aggregated segment-level statistics are available from the corresponding authors upon reasonable request.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{wu2026competing,
  author  = {Wu, Jinlin and Liu, Zhihang},
  title   = {Competing feedback channels drive phase transitions in collective emotion},
  journal = {Chaos, Solitons \& Fractals},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Contact

- **Jinlin Wu** — jwu923@connect.hkust-gz.edu.cn
- **Zhihang Liu** — zhihangliu@cuhk.edu.hk

# Stateful Circular Potential Field (SCPF) for Autonomous Tractor-Trailer Navigation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Official simulation codebase and experimental benchmark suite for:

> **A Gap-Informed Stateful Circular Potential Field with Articulation Invariance for Autonomous Tractor-Trailer Navigation in Constrained Environments**  
> *Aries Jehan Tamamy, Igi Ardiyanto, and Adha Imam Cahyadi\**  
> Correspondence: `adha.imam@ugm.ac.id` / `jehantammy@dsn.dinus.ac.id`  
> Department of Electrical and Information Engineering, Universitas Gadjah Mada, Yogyakarta, Indonesia  
> Department of Electrical Engineering, Universitas Dian Nuswantoro, Semarang, Indonesia  

---

## Overview

This repository provides the complete numerical simulation engine, experiment runners, and raw benchmark logs for autonomous tractor-trailer navigation in tightly constrained, obstacle-dense environments. Classical Artificial Potential Field (`APF`) and memoryless Circular Potential Field (`CPF`) controllers suffer from concave local minima, Goal Non-Reachable with Obstacles Nearby (`GNRON`) deadlocks, and inability to account for nonholonomic trailer off-tracking or mechanical jackknife instability. Even contemporary constrained local planners—such as discrete-time Control Barrier Function filters (`CBF-QP`) and articulation-aware Dynamic Window Approach (`Art-DWA`)—maintain local safety constraints but become entrapped inside non-convex pockets deeper than their receding rollout horizon when topological gap screening is absent.

The **Stateful Circular Potential Field (SCPF)** framework integrates three coupled layers:

1. **Topological Perception & Full-Body Kinematic Gap Screening**:
   - Groups raw range scans (`R_sense = 8.0 m`) via Euclidean clustering (`d_thresh = 1.2 m`) and extracts rolling convex hulls (`H_k`) via Andrew's Monotone Chain algorithm.
   - Screens candidate openings against the **time-dependent full-body articulated OBB swept envelope** (`W_body(δ, γ)`), which sums:
     - Vehicle body width (`w_veh = 0.6000 m`),
     - Transient trailer linkage off-tracking (`ΔR_trail(γ_max) = L_2·sin(70°) = 1.1276 m`), and
     - Outer front-bumper overhang swing-out at minimum turning radius `R_min = L_1 / tan(45°) = 0.80 m` (`ΔR_swing(45°) = sqrt((R_min + w_veh/2)² + L_f1²) - (R_min + w_veh/2) = sqrt(1.10² + 1.00²) - 1.10 = 0.3866 m`, where `L_f1 = L_1 + l_f1 = 1.00 m`), plus a `0.0058 m` range discretization buffer (`d_margin = 0.3924 m`), yielding the worst-case full-body aperture threshold:
       `W_swept = 0.6000 + 1.1276 + 0.3924 = 2.12 m`.
   - Seals sub-threshold apertures (`W_gap < W_swept`) with virtual barriers and latches topological escape subgoals (`W_esc`) outside non-convex enclosures.

2. **Field Modulation & GNRON Resolution**:
   - Applies directional hysteresis with survival urgency scaling, neutralizes inward boundary penetration via orthogonal attractive projection (`F'_att`), and resolves GNRON deadlocks via target-proximity repulsive attenuation (`β_goal(d_g) = min(1, (d_g / (ρ_0 · η_g))²) = min(1, 1.5625 · (d_g / ρ_0)²)`, with `η_g = 0.8`) and terminal stopping latch (`goal_tol = 1.0 m` at the tractor rear axle, corresponding to front-bumper arrival at `P_goal`).

3. **Kinematic Safety Regulation & Discrete-Time Articulation Invariance**:
   - Expands trailer repulsive clearance dynamically (`ρ_dyn_trailer = ρ_trailer_base · (1 + k_γ · |γ| / γ_max)`) and enforces a virtual counter-torque governor (`τ_jk`) processed through an explicit **4-stage discrete actuation pipeline** (`Δt = 0.1 s`):
     - **Stage 1 (Raw demand synthesis)**: `δ_raw,k = clip(δ_apf,k + τ_trailer,k + τ_jk,k, -δ_max, +δ_max)`
     - **Stage 2 (Pre-filter slew-rate limiter)**: `δ_rate,k = clip(δ_raw,k, δ_ref,k-1 - Δδ_max, δ_ref,k-1 + Δδ_max)` with `Δδ_max = δ̇_max·Δt = 0.1 rad` (`5.73°`)
     - **Stage 3 (First-order low-pass filter)**: `δ_filt,k = α_steer·δ_rate,k + (1 - α_steer)·δ_k-1` with `α_steer = 0.5`
     - **Stage 4 (Mechanical travel saturation)**: `δ_k = clip(δ_filt,k, -δ_max, +δ_max)` with `δ_max = 45.0°`
   - Under the neutralization steering threshold (`δ_crit(60°) = arctan((L_1/L_2)·sin(60°)) = 30.0°`), discrete-time zero-order-hold (ZOH) forward invariance is certified for both rate-limiter architectures (`results/governor_bound.json`):
     - **Cascaded internal rate state (`δ_ref,k-1 = δ_rate,k-1`)**: Reduces steering from `45.0°` below `30.0°` in `K_trans = 4 steps` (`0.40 s`, sequence `{45.00°, 42.14°, 37.84°, 32.82°}`), bounding analytical ZOH overshoot by `Δγ_overshoot ≤ 7.86° < 10.0°` (`γ_peak ≤ 67.86° < 70.0°`, worst-case adversarial closed-loop peak `66.61°`).
     - **Coupled output-feedback rate clamping (`δ_ref,k-1 = δ_k-1`)**: Limits applied per-step change to `α_steer·Δδ_max = 0.05 rad` (`2.865°/step`), requiring `K_trans = ceil(0.2618 / 0.05) = 6 steps` (`0.60 s`, sequence `{45.00°, 42.14°, 39.27°, 36.41°, 33.54°, 30.68°}`), bounding analytical ZOH overshoot by `Δγ_overshoot ≤ 9.54° < 10.0°` (`γ_peak ≤ 69.54° < 70.0°`, worst-case adversarial closed-loop peak `67.87°`).

All trajectories, tables, and experimental figures are generated directly via closed-loop 4th-order Runge-Kutta (RK4) integration (`Δt = 0.1 s`).

---

## Repository Structure

```text
scpf-tractor-trailer/
├── scpf/                             # Core simulation & controller package
│   ├── config.py                     # System & algorithm parameters (Table 1) & full-body W_swept
│   ├── vehicle.py                    # Nonholonomic kinematics, 4-stage actuator, & OBB footprints
│   ├── geometry.py                   # 2D polygon/circle distance & dynamic obstacle updates
│   ├── perception.py                 # 2D LiDAR raycasting, clustering, convex hull & gap screening
│   ├── planners.py                   # APF, CPF, CBF-QP, Art-DWA, and proposed SCPF (with ablation flags)
│   ├── simulator.py                  # Closed-loop RK4 episode runner & 4-stage actuator pipeline
│   ├── scenarios.py                  # Canonical scenes, Dual Monte Carlo (v1 & v2), & 4D Hybrid A* verifier
│   └── __init__.py
├── experiments/                      # Reproducible benchmark evaluation scripts
│   ├── common.py                     # Multiprocessing runner, Wilson CI, and exact McNemar test helpers
│   ├── run_canonical.py              # 5-planner canonical scenario evaluations (Table 2, Figs. 6–9)
│   ├── run_ablation.py               # 10-variant single-component & pairwise ablation suite (Table 3)
│   ├── run_sensitivity.py            # Parametric sensitivity sweeps: k_circ, k_gamma, k_jk, k_rep (Fig. 10)
│   ├── run_monte_carlo.py            # Dual-protocol 100-trial Monte Carlo & 4D feasibility (Fig. 11)
│   ├── run_governor_stress.py        # Discrete ZOH bounds (4-step & 6-step) vs. adversarial stress tests (Fig. 5)
│   ├── run_dynamic.py                # Unmapped moving obstacle evasion (Fig. 12)
│   ├── run_escape_set.py             # Multi-pose interior C-shape escape verification
│   ├── run_timing.py                 # Single-core per-step computational latency benchmark
│   └── __init__.py
├── results/                          # Machine-readable CSV & JSON experimental logs
│   ├── canonical.csv                 # Quantitative metrics for canonical scenarios across all 5 planners
│   ├── canonical_logs.json           # Full time-series trajectories for canonical runs
│   ├── ablation.csv                  # All 10 ablation configurations across canonical, escape, & MC suites
│   ├── ablation_summary.json         # Aggregated ablation statistics matching Table 3
│   ├── sensitivity.csv               # Full sensitivity sweep runs
│   ├── sensitivity_summary.json      # Aggregated sensitivity metrics matching Fig. 10
│   ├── monte_carlo.csv               # Protocol v2 (35-48 obs): 500 paired runs (100 seeds × 5 planners)
│   ├── monte_carlo_v1.csv            # Protocol v1 (15-30 obs): 500 paired runs (initial submission audit)
│   ├── monte_carlo_summary.json      # Wilson 95% CIs, 4D kinodynamic feasibility, & McNemar p-values
│   ├── governor_bound.json           # Analytic ZOH bounds (4-step & 6-step) vs. adversarial simulation peaks
│   ├── robustness.csv                # Stress tests under reduced slew rate, delay, and sensor noise
│   ├── robustness_summary.json       # Aggregated robustness summary
│   ├── dynamic.csv                   # Dynamic obstacle crossing runs across speeds/angles/phases
│   ├── dynamic_logs.json             # Trajectory logs for dynamic evasion
│   ├── dynamic_summary.json          # Aggregated dynamic avoidance summary
│   ├── escape_set.csv                # Multi-pose C-shape interior escape results
│   └── timing.json                   # Per-step CPU execution latency statistics
├── figures/                          # Experimental figures generated from closed-loop RK4 runs (.pdf & .png)
├── generate_experimental_figures.py  # Generates all experimental figures in figures/
├── run_all_experiments.py            # Master pipeline to run all experiments and regenerate figures
├── verify_reproducibility.py         # Automated verification of analytical bounds & benchmark logs
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
└── README.md                         # Documentation
```

---

## Installation & Quick Verification

```bash
git clone https://github.com/Jehantamamy/scpf-tractor-trailer.git
cd scpf-tractor-trailer
pip install -r requirements.txt
python verify_reproducibility.py
```

To re-run all experiments from scratch:

```bash
python run_all_experiments.py
```

---

## Summary of Experimental Results

### 1. Canonical Scenarios Across 5 Planners (Table 2)

| Scenario | Algorithm | Status | Path Length (m) | Max \|γ\| (°) | Min Clearance (m) | Chattering (rad/step) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | APF | Collision | 4.6 | 3.2 | 0.00 | 0.0133 |
| | CPF | Collision | 4.6 | 6.7 | 0.00 | 0.0350 |
| | CBF-QP | Success | 19.2 | 56.4 | 0.01 | 0.0185 |
| | Art-DWA | Success | 15.7 | 19.8 | 0.14 | 0.0106 |
| | **SCPF (Ours)** | **Success** | **17.3** | **39.8** | **1.56** | **0.0135** |
| **A. C-Shape Trap** | APF | Jackknife | 12.7 | 72.5* | 0.15 | 0.0287 |
| | CPF | Collision | 11.6 | 27.7 | 0.00 | 0.0372 |
| | CBF-QP | Collision | 12.6 | 41.6 | 0.00 | 0.0397 |
| | Art-DWA | Trapped | 18.8 | 53.6 | 0.15 | 0.0124 |
| | **SCPF (Ours)** | **Success** | **26.7** | **48.2** | **1.26** | **0.0143** |
| **B. Zigzag Corridor** | APF | Jackknife | 12.1 | 70.5* | 0.42 | 0.0689 |
| | CPF | Collision | 14.1 | 42.3 | 0.00 | 0.0227 |
| | CBF-QP | Collision | 17.3 | 56.6 | 0.00 | 0.0592 |
| | Art-DWA | Collision | 12.6 | 21.1 | 0.00 | 0.0091 |
| | **SCPF (Ours)** | **Success** | **34.8** | **56.3** | **0.52** | **0.0194** |
| **C. Dense Clutter (GNRON)** | APF | Collision | 18.3 | 67.6 | 0.00 | 0.0456 |
| | CPF | Collision | 7.4 | 26.7 | 0.00 | 0.0192 |
| | CBF-QP | Success | 16.5 | 46.8 | 0.45 | 0.0510 |
| | Art-DWA | Success | 14.8 | 21.2 | 0.14 | 0.0136 |
| | **SCPF (Ours)** | **Success** | **15.6** | **34.2** | **0.62** | **0.0348** |

*\*Indicates mechanical jackknife failure (`|γ| ≥ γ_max = 70.0°`). In interior C-Shape turnaround escape (`cshape_escape`, Fig. 7b), APF jackknifes at `4.2 m` (`70.2°*`), CPF collides at `3.2 m`, CBF-QP times out safely inside the cavity (`62.0°`), and Art-DWA stalls trapped at `10.3 m` (`53.6°`), whereas SCPF projects `W_esc` to exit in `38.4 m` with peak `|γ| = 65.5° < 70.0°` and `0.58 m` clearance.*

### 2. Component-Wise Ablation Study (Table 3 — Reconciled 1:1 with `results/ablation_summary.json`)

| Configuration Variant | C-Shape Trap | C-Shape Escape | Zigzag Chicane | Dense Clutter (GNRON) | Escape Set (36) | MC-Dense (100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Proposed SCPF** | **Success (26.7m, 48.2°)** | **Success (38.4m, 65.5°)** | **Success (34.8m, 56.3°)** | **Success (15.6m, 34.2°)** | **30/36 (83.3%)** | **92/100 (92.0%)** |
| **w/o Governor (`NCT`)** | Success (26.7m, 48.2°) | **Jackknife (2.2m, 70.2°\*)** | Success (34.8m, 56.3°) | Success (15.6m, 34.2°) | 9/36 (25.0%) | 91/100 (91.0%) |
| **w/o Convex Hull / `W_esc`** | **Collision (13.6m, 47.4°)** | **Collision (4.6m, 46.4°)** | Success (35.5m, 54.6°) | **Collision (7.6m, 35.0°)** | 0/36 (0.0%) | 54/100 (54.0%) |
| **w/o Gap Screening (`W_swept`)** | Success (26.7m, 48.2°) | Success (38.4m, 65.5°) | Success (34.8m, 56.3°) | **Collision (7.1m, 12.6°)** | 30/36 (83.3%) | 71/100 (71.0%) |
| **w/o Orthogonal Projection** | Success (26.3m, 46.1°) | Success (38.4m, 65.5°) | Success (34.3m, 56.5°) | Success (15.2m, 28.7°) | 29/36 (80.6%) | 96/100 (96.0%) |
| **w/o Directional Hysteresis** | **Collision (5.8m, 54.1°)** | **Timeout (150.0m, 65.5°)** | **Collision (14.5m, 40.1°)** | Success (15.6m, 34.2°) | 0/36 (0.0%) | 74/100 (74.0%) |
| **w/o Adaptive Trailer Zone** | Success (26.6m, 48.2°) | Success (37.1m, 66.2°) | Success (34.4m, 55.8°) | Success (15.8m, 33.5°) | 30/36 (83.3%) | 94/100 (94.0%) |
| **w/o GNRON Attenuation (`β_goal`)** | Success (26.7m, 48.2°) | Success (38.4m, 65.5°) | Success (34.8m, 56.3°) | **Trapped (34.7m, 65.2°)** | 30/36 (83.3%) | 92/100 (92.0%) |
| **w/o Governor + Trailer Zone** | Success (26.6m, 48.2°) | **Jackknife (2.2m, 70.2°\*)** | Success (34.4m, 55.8°) | Success (15.8m, 33.5°) | 0/36 (0.0%) | 93/100 (93.0%) |
| **w/o Hysteresis + Projection** | **Collision (13.7m, 64.1°)** | **Timeout (150.0m, 66.1°)** | **Collision (14.2m, 38.9°)** | Success (15.2m, 28.7°) | 0/36 (0.0%) | 74/100 (74.0%) |

### 3. Dual-Protocol 100-Trial Monte Carlo Benchmarks & 4D Kinodynamic Feasibility

#### Protocol v2: Dense Clutter Stress-Test (`35–48` obstacles, mean `41.4 ± 2.8`, `results/monte_carlo.csv`)
Independently verified via: (i) 2D body-inflated connectivity (`100/100`), (ii) 2D `W_swept`-inflated connectivity (`100/100`), and (iii) **4D Forward-Only Articulated Kinodynamic Hybrid A\*** (`99/100` feasible; only `seed = 77` is kinodynamically blocked at the start pose under forward-only nonholonomic constraints):

| Planner | Success (`N_all = 100`) | 95% Wilson CI | Success (`N_4D_feas = 99`) | Collisions | Jackknifes (≥ 70°) | Trapped / Timeout | Max \|γ\| (°) | Paired McNemar p (vs. SCPF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline APF** | 57.0% (57/100) | [47.2%, 66.3%] | 57.6% (57/99) | 31 | 12 | 0 | 72.6°* | p = 5.82 × 10⁻¹¹ |
| **Standard CPF** | 56.0% (56/100) | [46.2%, 65.3%] | 56.6% (56/99) | 44 | 0 | 0 | 50.2° | p = 2.84 × 10⁻¹⁰ |
| **Constrained CBF-QP** | 63.0% (63/100) | [53.2%, 71.8%] | 63.6% (63/99) | 35 | 0 | 2 | 63.0° | p = 3.73 × 10⁻⁹ |
| **Articulated DWA (`Art-DWA`)** | 67.0% (67/100) | [57.3%, 75.4%] | 67.7% (67/99) | 33 | 0 | 0 | 45.0° | p = 4.17 × 10⁻⁷ |
| **Proposed SCPF** | **92.0% (92/100)** | **[85.0%, 95.9%]** | **92.9% (92/99)** | **6** | **0** | **2** | **66.2°** | — |

#### Protocol v1: Initial Submission Moderate Clutter (`15–30` obstacles, mean `24.4 ± 3.1`, `results/monte_carlo_v1.csv`)
Preserved for complete version-to-version audit traceability (`100/100` 4D kinodynamically feasible):
- **Baseline APF**: `75.0%` (`75/100`, 95% CI `[65.7%, 82.5%]`, `15` collisions, `10` jackknifes, max `|γ| = 72.5°*`)
- **Standard CPF**: `76.0%` (`76/100`, 95% CI `[66.8%, 83.3%]`, `24` collisions, `0` jackknifes, max `|γ| = 47.8°`)
- **Constrained CBF-QP**: `82.0%` (`82/100`, 95% CI `[73.3%, 88.3%]`, `16` collisions, `2` timeouts, `0` jackknifes, max `|γ| = 60.0°`)
- **Articulated DWA (`Art-DWA`)**: `89.0%` (`89/100`, 95% CI `[81.4%, 93.8%]`, `11` collisions, `0` jackknifes, max `|γ| = 38.9°`)
- **Proposed SCPF**: **`98.0%`** (`98/100`, 95% CI `[93.0%, 99.4%]`, `2` collisions, `0` jackknifes, max `|γ| = 53.5°`)

---

## Protocol Audit Trail & Version Changelog

1. **v1 (Initial Submission)**: Evaluated canonical scenes under axle-point proximity and Moderate Clutter (`15–30` obstacles, where SCPF achieved `98/100 = 98.0%`).
2. **v2 (Round 2 Revision)**: Enforced exact full-body OBB polygon collision checking (`tractor` + `trailer` footprints) and introduced the heavier Dense Clutter benchmark (`35–48` obstacles, where SCPF achieved `92/100 = 92.0%`), causing collinear `Baseline` APF/CPF runs to register body collisions at `4.6 m`.
3. **v3 (Current Resubmission)**:
   - Derived the time-dependent full-body OBB swept width `W_body(δ, γ)` including front overhang `L_f1 = 1.0 m` (`ΔR_swing(45°) = 0.3866 m`), rigorously justifying `W_swept = 2.12 m`.
   - Derived exact discrete-time ZOH overshoot bounds for both the 4-step (`0.40 s`, `7.86°`) cascaded rate-state pipeline and the 6-step (`0.60 s`, `9.54°`) output-coupled pipeline (`results/governor_bound.json`).
   - Added contemporary articulation-aware baselines (`CBF-QP` and `Art-DWA`), 4D forward-only Kinodynamic Hybrid A\* feasibility verification (`kinodynamic_feasible`), and preserved both `Protocol v1` (`98/100`) and `Protocol v2` (`92/100`) datasets.
   - Reconciled all 10 ablation configurations in `Table 3` and `README.md` directly from `results/ablation_summary.json`.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

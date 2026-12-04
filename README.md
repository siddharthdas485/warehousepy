# WarehousePy

A modular, reproducible Python simulation and benchmarking framework for **single- and multi-robot autonomous warehouse navigation**, built to support empirical reinforcement learning research and academic paper preparation.

## Repository Structure

```
warehousepy/
│
├── agents/
│   ├── __init__.py
│   ├── greedy_agent.py        # Myopic Manhattan & optional BFS planner baselines
│   ├── qlearning_agent.py     # Tabular Q-learning with layout-invariant state encoding
│   └── random_agent.py        # Uniform stochastic baseline
│
├── simulator/
│   ├── __init__.py
│   ├── grid.py                # 2D warehouse grid, BFS solvability checks, pathfinding
│   ├── robot.py               # Per-robot kinematic and telemetry state
│   ├── rewards.py             # Configurable task and potential-based shaping rewards
│   └── simulation.py          # Single- and multi-robot discrete-time simulation engine
│
├── research/
│   ├── __init__.py
│   ├── configs/
│   │   └── experiment_config.yaml
│   ├── experiments/
│   │   ├── single_robot.py        # Exp 1: Policy comparison on paired unseen layouts
│   │   ├── multi_robot.py         # Exp 2: Fleet scaling (1-4 robots) & conflicts
│   │   ├── obstacle_density.py    # Exp 3: Robustness under 0%-30% clutter
│   │   └── training_analysis.py   # Exp 4: Multi-seed learning curves & (alpha, gamma) sweep
│   ├── metrics.py             # Episode metrics, 95% CIs, Cohen's d, Mann-Whitney / Welch tests
│   ├── run_experiments.py     # CLI orchestrator
│   ├── analyze_results.py     # Summary tables & Markdown/LaTeX-ready report
│   └── visualize_results.py   # 300-DPI publication-ready Matplotlib figures
│
├── results/
│   ├── raw/                   # Per-episode raw CSV logs
│   ├── processed/             # Summary statistics, p-values, and paper_tables.md
│   └── figures/               # Publication-quality PNG figures
│
├── tests/
│   ├── test_simulator.py
│   ├── test_agents.py
│   └── test_research.py
│
└── README.md
```

## Problem Formulation (MDP)

- **Environment**: Discrete 2D grid of size $W \times H$ containing static obstacles (density $\rho$), $K$ packages, $N$ robots, and delivery zones. Generated layouts verify BFS reachability between all robots, packages, and delivery zones.
- **State Encoding (Q-Learning)**: Layout-invariant egocentric tuple $(c, \operatorname{sgn}(\Delta x), \operatorname{sgn}(\Delta y), o_U, o_D, o_L, o_R, a_{t-1})$, capturing carrying status, relative target direction, 4-neighbor obstacle/robot occupancy, and previous action (for escaping concave obstacle traps).
- **Actions**: Cardinal moves $\{\text{UP}, \text{DOWN}, \text{LEFT}, \text{RIGHT}\}$ (plus $\text{WAIT}$ in multi-robot coordination).
- **Multi-Robot Conflict Model**: Simultaneous step resolution detects and resolves both **vertex collisions** (multiple robots claiming the same cell) and **edge-swap collisions** (two robots swapping adjacent cells), applying a configurable `robot_collision_penalty`.
- **Rewards**: Step cost, wall/robot collision penalties, package pickup reward, delivery reward, episode completion bonus, and optional potential-based Manhattan progress shaping (with both raw task reward and shaped reward logged separately for unbiased evaluation).

## Quickstart

### 1. Run Unit and Integration Tests

```bash
python -m pytest -v
```

### 2. Run the Full Research Benchmark

```bash
python -m research.run_experiments
```

Or run individual stages:

```bash
python -m research.run_experiments --experiments single_robot obstacle_density --skip-figures
python -m research.analyze_results
python -m research.visualize_results
```

For a fast smoke run:

```bash
python -m research.run_experiments --quick
```

## Outputs for Research Paper Writing

1. **`results/raw/*.csv`**: Full episode-level telemetry with random seeds for paired statistical comparisons.
2. **`results/processed/paper_tables.md`** & **`results/processed/*.csv`**: Mean $\pm$ standard deviation, 95% Student-$t$ confidence intervals, Welch's $t$-tests, Mann-Whitney $U$ $p$-values, and Cohen's $d$ effect sizes.
3. **`results/figures/*.png`**: 300-DPI figures (`fig1_single_robot_comparison.png`, `fig2_multi_robot_scaling.png`, `fig3_obstacle_density.png`, `fig4_training_convergence.png`, `fig5_hyperparameter_sensitivity.png`).


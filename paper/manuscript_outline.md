# Research Paper Manuscript Outline: Autonomous Warehouse Navigation with Tabular Q-Learning

## Working Title
**Layout-Invariant Tabular Q-Learning for Single- and Multi-Robot Autonomous Warehouse Navigation: Congestion Mitigation and Robustness Analysis**

## 1. Abstract (Draft Structure)
- **Context**: Autonomous mobile robots (AMRs) in grid-structured fulfillment warehouses must balance path efficiency, obstacle avoidance, and inter-robot collision prevention.
- **Approach**: We introduce **WarehousePy**, a deterministic discrete-time simulation benchmark with BFS-verified solvable layouts, vertex and edge-swap conflict resolution, and a compact layout-invariant egocentric state representation for tabular Q-learning.
- **Key Empirical Findings**:
  - In single-robot $10\times 10$ navigation ($n=30$ paired episodes), Q-Learning achieves $0.700 \pm 0.347$ delivery completion and $65.493 \pm 56.968$ raw reward vs. Random ($0.067 \pm 0.121$, $-95.867 \pm 29.106$; Mann-Whitney $p = 3.33 \times 10^{-11}$, Cohen's $d = 3.567$).
  - In multi-robot scaling ($1$–$4$ robots on $12\times 12$ grids, $n=25$ episodes/condition), myopic Greedy experiences severe congestion scaling ($91.280 \to 294.600 \to 405.760$ inter-robot collisions), whereas Q-Learning learns congestion avoidance via `WAIT` actions, reducing 4-robot collisions by 78% ($88.200 \pm 132.834$) and outperforming Greedy in delivery rate ($0.510$ vs. $0.415$) and throughput ($2.040$ vs. $1.660$ deliveries per 100 steps).

## 2. Problem Formulation (MDP)
- **Grid Environment**: `simulator/grid.py`, `simulator/simulation.py`.
- **State Space** (`agents/qlearning_agent.py`):
  $$s_t = (c_t, \operatorname{sgn}(\Delta x_t), \operatorname{sgn}(\Delta y_t), o_U, o_D, o_L, o_R, a_{t-1})$$
- **Action Space**: $\{\text{UP}, \text{DOWN}, \text{LEFT}, \text{RIGHT}\}$ (+ $\text{WAIT}$ in multi-robot mode).
- **Reward Decomposition** (`simulator/rewards.py`): Raw task reward ($r_{\text{step}}, r_{\text{collision}}, r_{\text{pickup}}, r_{\text{delivery}}, r_{\text{complete}}$) separated from potential-based Manhattan shaping ($F(s, s') = \lambda (d(s) - d(s'))$).

## 3. Experimental Setup
- Configuration: `research/configs/experiment_config.yaml`
- Paired held-out evaluation seeds (training seeds disjoint from evaluation seeds).
- Statistical protocol (`research/metrics.py`, `research/analyze_results.py`): 95% Student-$t$ CIs, Welch's $t$-test, Mann-Whitney $U$ test, and Cohen's $d$.

## 4. Results Mapping (Tables & Figures)
- **Table 1 & Table 2**: Single-robot comparison & hypothesis tests (`results/processed/single_robot_summary.csv`, `results/processed/statistical_tests.csv`, `results/processed/paper_tables.md`) + **Figure 1** (`results/figures/fig1_single_robot_comparison.png`).
- **Table 3**: Multi-robot fleet scaling (`results/processed/multi_robot_summary.csv`) + **Figure 2** (`results/figures/fig2_multi_robot_scaling.png`).
- **Table 4**: Obstacle density robustness $0\%$–$30\%$ (`results/processed/obstacle_density_summary.csv`) + **Figure 3** (`results/figures/fig3_obstacle_density.png`).
- **Training & Sensitivity**: Multi-seed convergence (`results/processed/training_summary.csv`) + **Figure 4** (`results/figures/fig4_training_convergence.png`) and $(\alpha, \gamma)$ sensitivity (`results/processed/hyperparameter_summary.csv`) + **Figure 5** (`results/figures/fig5_hyperparameter_sensitivity.png`).

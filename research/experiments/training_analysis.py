"""Experiment 4: Q-Learning convergence dynamics and hyperparameter sensitivity."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agents import QLearningAgent
from research.metrics import load_config
from simulator.rewards import RewardConfig
from simulator.simulation import WarehouseSimulation


def run(
    config: Dict[str, Any],
    output_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run multi-seed Q-Learning training curves and (alpha, gamma) sensitivity sweep."""
    base_seed = int(config.get("seed", 42))
    env_cfg = config.get("environment", {})
    q_cfg = config.get("qlearning", {})
    exp_cfg = config.get("experiments", {}).get("training_analysis", {})
    reward_cfg = RewardConfig.from_dict(config.get("rewards"))

    width = int(env_cfg.get("width", 10))
    height = int(env_cfg.get("height", 10))
    n_packages = int(env_cfg.get("n_packages", 5))
    obstacle_density = float(env_cfg.get("obstacle_density", 0.15))
    n_delivery_zones = int(env_cfg.get("n_delivery_zones", 1))
    max_steps = int(env_cfg.get("max_steps", 200))
    ensure_solvable = bool(env_cfg.get("ensure_solvable", True))

    n_seeds = int(exp_cfg.get("n_seeds", 5))
    training_episodes = int(exp_cfg.get("training_episodes", q_cfg.get("training_episodes", 400)))
    eval_interval = int(exp_cfg.get("eval_interval", q_cfg.get("eval_interval", 20)))
    eval_episodes = int(exp_cfg.get("eval_episodes", q_cfg.get("eval_episodes", 10)))

    def make_sim_factory() -> Any:
        def sim_factory(ep_seed: int) -> WarehouseSimulation:
            return WarehouseSimulation(
                width=width,
                height=height,
                n_robots=1,
                n_packages=n_packages,
                obstacle_density=obstacle_density,
                n_delivery_zones=n_delivery_zones,
                max_steps=max_steps,
                reward_config=reward_cfg,
                seed=ep_seed,
                ensure_solvable=ensure_solvable,
            )

        return sim_factory

    sim_factory = make_sim_factory()

    # Part A: Multi-seed learning curve analysis
    curve_rows: List[Dict[str, Any]] = []
    for seed_idx in range(n_seeds):
        run_seed = base_seed + seed_idx * 1000
        agent = QLearningAgent(
            alpha=float(q_cfg.get("alpha", 0.15)),
            gamma=float(q_cfg.get("gamma", 0.95)),
            epsilon=float(q_cfg.get("epsilon_start", 1.0)),
            epsilon_min=float(q_cfg.get("epsilon_min", 0.05)),
            epsilon_decay=float(q_cfg.get("epsilon_decay", 0.99)),
            seed=run_seed,
        )
        history = agent.train(
            sim_factory=sim_factory,
            n_episodes=training_episodes,
            eval_interval=eval_interval,
            eval_episodes=eval_episodes,
            regenerate_each_episode=True,
            base_seed=run_seed + 40000,
        )
        for row in history:
            row_copy = dict(row)
            row_copy["seed_idx"] = seed_idx
            row_copy["seed"] = run_seed
            curve_rows.append(row_copy)

    curves_df = pd.DataFrame(curve_rows)

    # Part B: Hyperparameter sensitivity grid (alpha x gamma)
    learning_rates = [float(a) for a in exp_cfg.get("learning_rates", [0.05, 0.15, 0.30])]
    gammas = [float(g) for g in exp_cfg.get("gammas", [0.85, 0.95, 0.99])]
    sensitivity_episodes = int(exp_cfg.get("sensitivity_episodes", 250))

    sens_rows: List[Dict[str, Any]] = []
    for alpha in learning_rates:
        for gamma in gammas:
            for seed_idx in range(min(3, n_seeds)):
                run_seed = base_seed + 80000 + seed_idx * 100
                agent = QLearningAgent(
                    alpha=alpha,
                    gamma=gamma,
                    epsilon=float(q_cfg.get("epsilon_start", 1.0)),
                    epsilon_min=float(q_cfg.get("epsilon_min", 0.05)),
                    epsilon_decay=float(q_cfg.get("epsilon_decay", 0.99)),
                    seed=run_seed,
                )
                agent.train(
                    sim_factory=sim_factory,
                    n_episodes=sensitivity_episodes,
                    eval_interval=0,
                    regenerate_each_episode=True,
                    base_seed=run_seed + 500,
                )
                eval_stats = agent.evaluate(
                    sim_factory=sim_factory,
                    n_episodes=15,
                    base_seed=base_seed + 90000,
                )
                sens_rows.append(
                    {
                        "alpha": alpha,
                        "gamma": gamma,
                        "seed_idx": seed_idx,
                        "q_table_size": len(agent.q_table),
                        **eval_stats,
                    }
                )

    sens_df = pd.DataFrame(sens_rows)

    raw_dir = output_dir or Path(config.get("paths", {}).get("raw_dir", "results/raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    curves_df.to_csv(raw_dir / "training_curves.csv", index=False)
    sens_df.to_csv(raw_dir / "hyperparameter_sensitivity.csv", index=False)
    return curves_df, sens_df


if __name__ == "__main__":
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "experiment_config.yaml")
    c_df, s_df = run(cfg)
    print(f"Saved {len(c_df)} training curve rows and {len(s_df)} sensitivity rows.")


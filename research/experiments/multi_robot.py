"""Experiment 2: Multi-robot fleet scaling and coordination analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from agents import GreedyAgent, QLearningAgent, RandomAgent
from research.metrics import episode_to_metrics, load_config
from simulator.rewards import RewardConfig
from simulator.simulation import WarehouseSimulation


def _train_multi_robot_qlearning(
    config: Dict[str, Any],
    width: int,
    height: int,
    n_robots: int,
    n_packages: int,
    obstacle_density: float,
    max_steps: int,
    include_wait_action: bool,
    reward_cfg: RewardConfig,
    seed: int,
) -> QLearningAgent:
    q_cfg = config.get("qlearning", {})
    env_cfg = config.get("environment", {})
    ensure_solvable = bool(env_cfg.get("ensure_solvable", True))
    n_delivery_zones = int(env_cfg.get("n_delivery_zones", 1))

    agent = QLearningAgent(
        alpha=float(q_cfg.get("alpha", 0.15)),
        gamma=float(q_cfg.get("gamma", 0.95)),
        epsilon=float(q_cfg.get("epsilon_start", 1.0)),
        epsilon_min=float(q_cfg.get("epsilon_min", 0.05)),
        epsilon_decay=float(q_cfg.get("epsilon_decay", 0.99)),
        include_wait_action=include_wait_action,
        seed=seed,
    )

    def sim_factory(ep_seed: int) -> WarehouseSimulation:
        return WarehouseSimulation(
            width=width,
            height=height,
            n_robots=n_robots,
            n_packages=n_packages,
            obstacle_density=obstacle_density,
            n_delivery_zones=n_delivery_zones,
            max_steps=max_steps,
            reward_config=reward_cfg,
            seed=ep_seed,
            ensure_solvable=ensure_solvable,
            include_wait_action=include_wait_action,
        )

    agent.train(
        sim_factory=sim_factory,
        n_episodes=int(q_cfg.get("training_episodes", 400)),
        eval_interval=0,
        regenerate_each_episode=True,
        base_seed=seed + 20000 + n_robots * 1000,
    )
    return agent


def run(config: Dict[str, Any], output_dir: Optional[Path] = None) -> pd.DataFrame:
    """Execute multi-robot scaling experiment across fleet sizes."""
    base_seed = int(config.get("seed", 42))
    env_cfg = config.get("environment", {})
    exp_cfg = config.get("experiments", {}).get("multi_robot", {})
    reward_cfg = RewardConfig.from_dict(config.get("rewards"))

    width = int(exp_cfg.get("grid_width", 12))
    height = int(exp_cfg.get("grid_height", 12))
    n_packages = int(exp_cfg.get("n_packages", 8))
    obstacle_density = float(exp_cfg.get("obstacle_density", env_cfg.get("obstacle_density", 0.15)))
    max_steps = int(exp_cfg.get("max_steps", env_cfg.get("max_steps", 200)))
    n_episodes = int(exp_cfg.get("n_episodes", 25))
    include_wait = bool(exp_cfg.get("include_wait_action", True))
    n_delivery_zones = int(env_cfg.get("n_delivery_zones", 1))
    ensure_solvable = bool(env_cfg.get("ensure_solvable", True))
    robot_counts: List[int] = [int(r) for r in exp_cfg.get("robot_counts", [1, 2, 3, 4])]
    agent_names: List[str] = list(exp_cfg.get("agents", ["random", "greedy", "qlearning"]))

    records: List[Dict[str, Any]] = []

    for n_robots in robot_counts:
        trained_ql: Optional[QLearningAgent] = None
        if "qlearning" in agent_names:
            trained_ql = _train_multi_robot_qlearning(
                config=config,
                width=width,
                height=height,
                n_robots=n_robots,
                n_packages=n_packages,
                obstacle_density=obstacle_density,
                max_steps=max_steps,
                include_wait_action=include_wait,
                reward_cfg=reward_cfg,
                seed=base_seed + n_robots,
            )

        for ep in range(n_episodes):
            eval_seed = base_seed + 60000 + n_robots * 500 + ep
            for agent_key in agent_names:
                sim = WarehouseSimulation(
                    width=width,
                    height=height,
                    n_robots=n_robots,
                    n_packages=n_packages,
                    obstacle_density=obstacle_density,
                    n_delivery_zones=n_delivery_zones,
                    max_steps=max_steps,
                    reward_config=reward_cfg,
                    seed=eval_seed,
                    ensure_solvable=ensure_solvable,
                    include_wait_action=include_wait,
                )
                if agent_key == "random":
                    agent = RandomAgent(seed=eval_seed + 1)
                elif agent_key == "greedy":
                    agent = GreedyAgent(mode="manhattan", seed=eval_seed + 2)
                elif agent_key == "qlearning":
                    assert trained_ql is not None
                    agent = trained_ql
                else:
                    raise ValueError(f"Unsupported agent key: {agent_key}")

                res = sim.run_episode(agent)
                records.append(
                    episode_to_metrics(
                        result=res,
                        agent_name=agent.name,
                        experiment="multi_robot",
                        episode_idx=ep,
                        seed=eval_seed,
                        extra={"packages_per_robot": float(res.delivered_packages) / n_robots},
                    )
                )

    df = pd.DataFrame(records)
    raw_dir = output_dir or Path(config.get("paths", {}).get("raw_dir", "results/raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_dir / "multi_robot_results.csv", index=False)
    return df


if __name__ == "__main__":
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "experiment_config.yaml")
    out_df = run(cfg)
    print(f"Saved {len(out_df)} multi-robot episode rows.")


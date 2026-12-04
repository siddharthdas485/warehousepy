"""Unit tests for Random, Greedy, and Q-Learning warehouse agents."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents import GreedyAgent, QLearningAgent, RandomAgent, create_agent
from simulator.grid import ALL_ACTIONS
from simulator.simulation import WarehouseSimulation


def test_create_agent_factory() -> None:
    assert isinstance(create_agent("random", seed=1), RandomAgent)
    assert isinstance(create_agent("greedy", seed=1), GreedyAgent)
    assert isinstance(create_agent("qlearning", seed=1), QLearningAgent)
    with pytest.raises(ValueError):
        create_agent("unknown_agent")


def test_random_agent_valid_actions() -> None:
    sim = WarehouseSimulation(width=6, height=6, n_robots=1, n_packages=2, obstacle_density=0.1, seed=5)
    agent = RandomAgent(avoid_obstacles=True, seed=5)
    for _ in range(15):
        action = agent.select_action(sim, robot_id=0)
        assert action in ALL_ACTIONS
        res = sim.step(action)
        assert res.wall_collisions == 0
        if res.done:
            break


def test_greedy_agent_completes_simple_warehouse() -> None:
    sim = WarehouseSimulation(width=7, height=7, n_robots=1, n_packages=3, obstacle_density=0.05, max_steps=120, seed=10)
    agent = GreedyAgent(mode="manhattan", seed=10)
    res = sim.run_episode(agent)
    assert res.success is True
    assert res.delivered_packages == 3
    assert res.wall_collisions == 0


def test_qlearning_td_update_and_persistence(tmp_path: Path) -> None:
    agent = QLearningAgent(alpha=0.5, gamma=0.9, epsilon=1.0, epsilon_min=0.1, epsilon_decay=0.5, seed=3)
    s0 = (0, 1, 0, 0, 0, 0, 0, "NONE")
    s1 = (0, 1, 0, 0, 0, 0, 0, "RIGHT")
    td = agent.update(s0, "RIGHT", reward=2.0, next_state=s1, done=False)
    assert pytest.approx(td) == 2.0
    assert pytest.approx(agent.q_table[s0][agent.actions.index("RIGHT")]) == 1.0

    eps_after = agent.decay_epsilon()
    assert pytest.approx(eps_after) == 0.5

    save_path = agent.save(tmp_path / "q_model.json")
    loaded = QLearningAgent()
    loaded.load(save_path)
    assert s0 in loaded.q_table
    assert pytest.approx(loaded.q_table[s0][loaded.actions.index("RIGHT")]) == 1.0


def test_qlearning_training_improves_delivery_performance() -> None:
    def factory(seed: int) -> WarehouseSimulation:
        return WarehouseSimulation(
            width=7,
            height=7,
            n_robots=1,
            n_packages=3,
            obstacle_density=0.10,
            max_steps=120,
            seed=seed,
        )

    agent = QLearningAgent(alpha=0.2, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.97, seed=42)
    untrained_eval = agent.evaluate(factory, n_episodes=8, base_seed=5000)

    agent.train(sim_factory=factory, n_episodes=120, eval_interval=0, base_seed=100)
    trained_eval = agent.evaluate(factory, n_episodes=8, base_seed=5000)

    assert trained_eval["eval_delivery_rate"] >= untrained_eval["eval_delivery_rate"]
    assert trained_eval["eval_raw_reward"] > untrained_eval["eval_raw_reward"]


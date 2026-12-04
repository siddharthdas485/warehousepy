"""Tabular Q-Learning agent with egocentric relative state representation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from simulator.grid import ALL_ACTIONS, MOVEMENT_ACTIONS
from simulator.simulation import WarehouseSimulation

from . import BaseAgent

StateKey = Tuple[int, int, int, int, int, int, int, str]


class QLearningAgent(BaseAgent):
    """
    Tabular Q-Learning agent using a compact, layout-invariant relative state encoding.

    State tuple:
        (carrying, dir_x, dir_y, obs_up, obs_down, obs_left, obs_right, last_action)
    where ``dir_x, dir_y in {-1, 0, 1}`` point toward the active target (nearest
    package or delivery zone), ``obs_* in {0, 1}`` encode immediate 4-neighbor
    obstacles/walls/robots, and ``last_action`` enables wall-following around
    concave obstacle configurations.
    """

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.992,
        include_wait_action: bool = False,
        seed: Optional[int] = None,
        name: str = "Q-Learning",
    ) -> None:
        super().__init__(name=name, seed=seed)
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        if not 0.0 <= epsilon_min <= 1.0:
            raise ValueError("epsilon_min must be in [0, 1].")

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_start = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.actions: Tuple[str, ...] = ALL_ACTIONS if include_wait_action else MOVEMENT_ACTIONS

        self.q_table: Dict[StateKey, np.ndarray] = {}
        self.training_mode: bool = False
        self.training_history: List[Dict[str, float]] = []

    @staticmethod
    def _sign(delta: int) -> int:
        if delta < 0:
            return -1
        if delta > 0:
            return 1
        return 0

    def encode_state(self, sim: WarehouseSimulation, robot_id: int = 0) -> StateKey:
        """Encode current simulation observation into a discrete hashable state key."""
        obs = sim.get_observation(robot_id)
        carrying = 1 if obs["carrying"] else 0
        dir_x = self._sign(int(obs["dx"]))
        dir_y = self._sign(int(obs["dy"]))
        u, d, l, r = obs["local_obstacles"]
        last_action = str(obs["last_action"])
        return (carrying, dir_x, dir_y, int(u), int(d), int(l), int(r), last_action)

    def _get_q_values(self, state: StateKey) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions), dtype=np.float64)
        return self.q_table[state]

    def select_action(
        self,
        sim: WarehouseSimulation,
        robot_id: int = 0,
        training: Optional[bool] = None,
    ) -> str:
        """Select an action using epsilon-greedy exploration (or pure greedy at eval time)."""
        use_explore = self.training_mode if training is None else bool(training)
        if use_explore and self._rng.random() < self.epsilon:
            return str(self._rng.choice(self.actions))

        state = self.encode_state(sim, robot_id=robot_id)
        q_vals = self._get_q_values(state)
        max_q = float(np.max(q_vals))
        best_indices = np.flatnonzero(np.isclose(q_vals, max_q, atol=1e-9))
        chosen_idx = int(self._rng.choice(best_indices))
        return self.actions[chosen_idx]

    def update(
        self,
        state: StateKey,
        action: str,
        reward: float,
        next_state: StateKey,
        done: bool,
    ) -> float:
        """Apply one tabular Q-learning TD(0) update and return absolute TD error."""
        action_idx = self.actions.index(action)
        q_values = self._get_q_values(state)
        next_q_values = self._get_q_values(next_state)

        target = float(reward) if done else float(reward) + self.gamma * float(np.max(next_q_values))
        td_error = target - float(q_values[action_idx])
        q_values[action_idx] += self.alpha * td_error
        return abs(td_error)

    def decay_epsilon(self) -> float:
        """Decay exploration rate multiplicatively down to epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def train(
        self,
        sim_factory: Callable[[int], WarehouseSimulation],
        n_episodes: int = 400,
        eval_interval: int = 25,
        eval_episodes: int = 10,
        regenerate_each_episode: bool = True,
        base_seed: int = 42,
    ) -> List[Dict[str, float]]:
        """
        Train the Q-learning agent over n_episodes and record training & checkpoint metrics.
        """
        self.training_mode = True
        self.training_history = []
        sim = sim_factory(base_seed)

        for ep in range(1, n_episodes + 1):
            if regenerate_each_episode:
                sim.reset(regenerate_layout=True, seed=base_seed + ep)
            else:
                sim.reset(regenerate_layout=False)

            ep_td_errors: List[float] = []
            while not sim.is_done():
                states = [self.encode_state(sim, robot_id=i) for i in range(sim.n_robots)]
                actions = [self.select_action(sim, robot_id=i, training=True) for i in range(sim.n_robots)]
                step_res = sim.step(actions)
                next_states = [self.encode_state(sim, robot_id=i) for i in range(sim.n_robots)]

                for i, rstep in enumerate(step_res.robot_steps):
                    td = self.update(
                        state=states[i],
                        action=actions[i],
                        reward=rstep.reward,
                        next_state=next_states[i],
                        done=step_res.done,
                    )
                    ep_td_errors.append(td)

            current_eps = self.decay_epsilon()
            record: Dict[str, float] = {
                "episode": float(ep),
                "train_reward": float(sim.total_reward),
                "train_raw_reward": float(sim.raw_reward),
                "train_steps": float(sim.step_count),
                "train_collisions": float(sim.total_collisions),
                "train_deliveries": float(sim.delivered_count),
                "train_delivery_rate": float(sim.delivered_count / max(1, sim.total_packages)),
                "train_success": float(1.0 if sim.is_success() else 0.0),
                "mean_td_error": float(np.mean(ep_td_errors)) if ep_td_errors else 0.0,
                "epsilon": float(current_eps),
                "q_table_size": float(len(self.q_table)),
                "eval_reward": float("nan"),
                "eval_raw_reward": float("nan"),
                "eval_delivery_rate": float("nan"),
                "eval_collisions": float("nan"),
                "eval_steps": float("nan"),
            }

            if eval_interval > 0 and (ep % eval_interval == 0 or ep == 1 or ep == n_episodes):
                eval_stats = self.evaluate(
                    sim_factory=sim_factory,
                    n_episodes=eval_episodes,
                    base_seed=base_seed + 100000,
                )
                record.update(eval_stats)

            self.training_history.append(record)

        self.training_mode = False
        return self.training_history

    def evaluate(
        self,
        sim_factory: Callable[[int], WarehouseSimulation],
        n_episodes: int = 10,
        base_seed: int = 100000,
    ) -> Dict[str, float]:
        """Run greedy (epsilon=0) evaluation episodes without updating Q-values."""
        prev_mode = self.training_mode
        self.training_mode = False
        rewards: List[float] = []
        raw_rewards: List[float] = []
        delivery_rates: List[float] = []
        collisions: List[float] = []
        steps_list: List[float] = []

        for idx in range(n_episodes):
            eval_sim = sim_factory(base_seed + idx)
            res = eval_sim.run_episode(self)
            rewards.append(res.total_reward)
            raw_rewards.append(res.raw_reward)
            delivery_rates.append(res.delivered_packages / max(1, res.total_packages))
            collisions.append(float(res.total_collisions))
            steps_list.append(float(res.steps))

        self.training_mode = prev_mode
        return {
            "eval_reward": float(np.mean(rewards)),
            "eval_raw_reward": float(np.mean(raw_rewards)),
            "eval_delivery_rate": float(np.mean(delivery_rates)),
            "eval_collisions": float(np.mean(collisions)),
            "eval_steps": float(np.mean(steps_list)),
        }

    def save(self, path: str | Path) -> Path:
        """Persist Q-table and hyperparameters to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "actions": list(self.actions),
            "q_table": {json.dumps(list(k)): v.tolist() for k, v in self.q_table.items()},
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def load(self, path: str | Path) -> None:
        """Load Q-table and hyperparameters from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.alpha = float(payload["alpha"])
        self.gamma = float(payload["gamma"])
        self.epsilon = float(payload["epsilon"])
        self.epsilon_min = float(payload["epsilon_min"])
        self.epsilon_decay = float(payload["epsilon_decay"])
        self.actions = tuple(payload["actions"])
        self.q_table = {
            tuple(json.loads(k)): np.array(v, dtype=np.float64)
            for k, v in payload["q_table"].items()
        }


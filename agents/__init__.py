"""Warehouse navigation agent policies and factory helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from simulator.simulation import WarehouseSimulation


class BaseAgent(ABC):
    """Abstract base class for all warehouse navigation agents."""

    def __init__(self, name: Optional[str] = None, seed: Optional[int] = None) -> None:
        self.name = name or self.__class__.__name__
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """Reset any per-episode internal agent memory."""

    @abstractmethod
    def select_action(self, sim: WarehouseSimulation, robot_id: int = 0) -> str:
        """Choose a discrete action for robot_id given the current simulation state."""


from .greedy_agent import GreedyAgent  # noqa: E402
from .qlearning_agent import QLearningAgent  # noqa: E402
from .random_agent import RandomAgent  # noqa: E402


def create_agent(agent_type: str, seed: Optional[int] = None, **kwargs: object) -> BaseAgent:
    """Instantiate an agent policy by name ('random', 'greedy', 'qlearning')."""
    key = agent_type.strip().lower()
    if key in {"random", "random_agent"}:
        return RandomAgent(seed=seed, **kwargs)  # type: ignore[arg-type]
    if key in {"greedy", "greedy_agent"}:
        return GreedyAgent(seed=seed, **kwargs)  # type: ignore[arg-type]
    if key in {"qlearning", "q_learning", "q-learning", "qlearning_agent"}:
        return QLearningAgent(seed=seed, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"Unknown agent_type: {agent_type!r}")


__all__ = [
    "BaseAgent",
    "RandomAgent",
    "GreedyAgent",
    "QLearningAgent",
    "create_agent",
]


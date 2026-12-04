"""Uniform random baseline agent."""

from __future__ import annotations

from typing import Optional

from simulator.simulation import WarehouseSimulation

from . import BaseAgent


class RandomAgent(BaseAgent):
    """Selects actions uniformly at random (optionally filtering out immediate collisions)."""

    def __init__(
        self,
        avoid_obstacles: bool = False,
        seed: Optional[int] = None,
        name: str = "Random",
    ) -> None:
        super().__init__(name=name, seed=seed)
        self.avoid_obstacles = bool(avoid_obstacles)

    def select_action(self, sim: WarehouseSimulation, robot_id: int = 0) -> str:
        if self.avoid_obstacles:
            candidates = sim.valid_actions_for_robot(robot_id, avoid_other_robots=True)
        else:
            candidates = list(sim.available_actions)
        return str(self._rng.choice(candidates))


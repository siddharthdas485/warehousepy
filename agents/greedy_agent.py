"""Heuristic greedy navigation agent."""

from __future__ import annotations

from typing import List, Optional

from simulator.grid import ACTION_DELTAS, MOVEMENT_ACTIONS, Position, add_pos, manhattan_distance
from simulator.simulation import WarehouseSimulation

from . import BaseAgent


class GreedyAgent(BaseAgent):
    """
    Myopic heuristic agent that minimizes Manhattan distance to the current target.

    Optionally supports ``mode="bfs"`` as a full-knowledge shortest-path planner,
    while defaulting to ``mode="manhattan"`` (local myopic greedy baseline).
    """

    def __init__(
        self,
        mode: str = "manhattan",
        avoid_robots: bool = True,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        if mode not in {"manhattan", "bfs"}:
            raise ValueError("GreedyAgent mode must be 'manhattan' or 'bfs'.")
        super().__init__(name=name or ("Greedy-BFS" if mode == "bfs" else "Greedy"), seed=seed)
        self.mode = mode
        self.avoid_robots = bool(avoid_robots)

    def _select_manhattan(self, sim: WarehouseSimulation, robot_id: int, target: Position) -> str:
        robot = sim.robots[robot_id]
        occupied = sim.other_robot_positions(robot_id) if self.avoid_robots else None

        best_actions: List[str] = []
        best_dist = 10**9
        for action in MOVEMENT_ACTIONS:
            nxt = add_pos(robot.pos, ACTION_DELTAS[action])
            if sim.grid.is_blocked(nxt, occupied=occupied):
                continue
            dist = manhattan_distance(nxt, target)
            if dist < best_dist:
                best_dist = dist
                best_actions = [action]
            elif dist == best_dist:
                best_actions.append(action)

        if not best_actions:
            return "WAIT" if sim.include_wait_action else str(self._rng.choice(MOVEMENT_ACTIONS))
        return str(self._rng.choice(best_actions))

    def _select_bfs(self, sim: WarehouseSimulation, robot_id: int, target: Position) -> str:
        robot = sim.robots[robot_id]
        occupied = sim.other_robot_positions(robot_id) if self.avoid_robots else None
        path_res = sim.grid.shortest_path_bfs(robot.pos, target, extra_blocked=occupied)
        if path_res.found and len(path_res.path) >= 2:
            nxt = path_res.path[1]
            dx = nxt[0] - robot.pos[0]
            dy = nxt[1] - robot.pos[1]
            for action, delta in ACTION_DELTAS.items():
                if delta == (dx, dy):
                    return action
        return self._select_manhattan(sim, robot_id, target)

    def select_action(self, sim: WarehouseSimulation, robot_id: int = 0) -> str:
        target = sim.get_target_for_robot(robot_id, use_bfs=(self.mode == "bfs"))
        if target is None:
            valid = sim.valid_actions_for_robot(robot_id, avoid_other_robots=self.avoid_robots)
            return str(self._rng.choice(valid))
        if self.mode == "bfs":
            return self._select_bfs(sim, robot_id, target)
        return self._select_manhattan(sim, robot_id, target)


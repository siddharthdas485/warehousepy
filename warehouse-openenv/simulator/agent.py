from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol, Set

import numpy as np

from .environment import WarehouseEnvironment
from .utils import (
    ACTION_DELTAS,
    ALL_ACTIONS,
    Position,
    add_pos,
    manhattan,
    rng_from_seed,
    shortest_path_bfs,
)


class Agent(Protocol):
    name: str

    def select_action(self, env: WarehouseEnvironment) -> str: ...


class AgentType(str, Enum):
    RANDOM = "Random Agent"
    GREEDY = "Greedy Agent"
    SMART_RULE = "Smart Rule-Based Agent"


@dataclass
class BaseAgent:
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self._rng = rng_from_seed(self.seed)

    @property
    def name(self) -> str:
        return self.__class__.__name__.replace("Agent", " Agent")


class RandomAgent(BaseAgent):
    def select_action(self, env: WarehouseEnvironment) -> str:
        valid = env.valid_actions()
        return str(self._rng.choice(valid))


class GreedyAgent(BaseAgent):
    def _best_action_towards(self, env: WarehouseEnvironment, target: Position) -> str:
        robot = env.robot_pos
        best_actions = []
        best_dist = 10**9
        for a in ALL_ACTIONS:
            nxt = add_pos(robot, ACTION_DELTAS[a])
            if nxt in env.obstacles or not (0 <= nxt[0] < env.width and 0 <= nxt[1] < env.height):
                continue
            d = manhattan(nxt, target)
            if d < best_dist:
                best_dist = d
                best_actions = [a]
            elif d == best_dist:
                best_actions.append(a)
        if not best_actions:
            return str(self._rng.choice(list(ALL_ACTIONS)))
        return str(self._rng.choice(best_actions))

    def select_action(self, env: WarehouseEnvironment) -> str:
        target = env.current_target()
        if target is None:
            return str(self._rng.choice(env.valid_actions()))
        return self._best_action_towards(env, target)


class SmartRuleBasedAgent(BaseAgent):
    """
    A practical, readable baseline:
    - Determine target (package if not carrying, delivery zone if carrying)
    - Plan a shortest path with BFS avoiding obstacles
    - Follow the path step-by-step
    """

    def _blocked_cells(self, env: WarehouseEnvironment) -> Set[Position]:
        return set(env.obstacles)

    def select_action(self, env: WarehouseEnvironment) -> str:
        target = env.current_target()
        if target is None:
            return str(self._rng.choice(env.valid_actions()))

        blocked = self._blocked_cells(env)
        res = shortest_path_bfs(
            start=env.robot_pos,
            goal=target,
            width=env.width,
            height=env.height,
            blocked=blocked,
        )
        if res.found and len(res.path) >= 2:
            nxt = res.path[1]
            dx = nxt[0] - env.robot_pos[0]
            dy = nxt[1] - env.robot_pos[1]
            for a, d in ACTION_DELTAS.items():
                if d == (dx, dy):
                    return a

        # Fallback: greedy move (still obstacle-aware)
        # This keeps behavior stable even in cluttered layouts.
        robot = env.robot_pos
        best_actions = []
        best_dist = 10**9
        for a in ALL_ACTIONS:
            nxt = add_pos(robot, ACTION_DELTAS[a])
            if nxt in env.obstacles or not (0 <= nxt[0] < env.width and 0 <= nxt[1] < env.height):
                continue
            d = manhattan(nxt, target)
            if d < best_dist:
                best_dist = d
                best_actions = [a]
            elif d == best_dist:
                best_actions.append(a)
        return str(self._rng.choice(best_actions)) if best_actions else str(self._rng.choice(list(ALL_ACTIONS)))


def create_agent(agent_type: AgentType, seed: Optional[int] = None) -> Agent:
    if agent_type == AgentType.RANDOM:
        return RandomAgent(seed=seed)
    if agent_type == AgentType.GREEDY:
        return GreedyAgent(seed=seed)
    return SmartRuleBasedAgent(seed=seed)


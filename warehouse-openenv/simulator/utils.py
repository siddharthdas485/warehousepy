from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

Position = Tuple[int, int]  # (x, y)


ACTION_DELTAS: Dict[str, Position] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

ALL_ACTIONS: Sequence[str] = ("UP", "DOWN", "LEFT", "RIGHT")


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def in_bounds(pos: Position, width: int, height: int) -> bool:
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def add_pos(a: Position, b: Position) -> Position:
    return (a[0] + b[0], a[1] + b[1])


def rng_from_seed(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def sample_unique_positions(
    rng: np.random.Generator,
    width: int,
    height: int,
    n: int,
    forbidden: Optional[Set[Position]] = None,
) -> List[Position]:
    forbidden = forbidden or set()
    all_positions: List[Position] = [(x, y) for y in range(height) for x in range(width)]
    candidates = [p for p in all_positions if p not in forbidden]
    if n > len(candidates):
        raise ValueError("Not enough free cells to place all entities.")
    idx = rng.choice(len(candidates), size=n, replace=False)
    return [candidates[i] for i in idx]


@dataclass(frozen=True)
class PathResult:
    found: bool
    path: List[Position]  # includes start and goal if found


def shortest_path_bfs(
    start: Position,
    goal: Position,
    width: int,
    height: int,
    blocked: Set[Position],
) -> PathResult:
    if start == goal:
        return PathResult(True, [start])
    if goal in blocked:
        return PathResult(False, [])

    q = deque([start])
    parent: Dict[Position, Optional[Position]] = {start: None}

    while q:
        cur = q.popleft()
        for action in ALL_ACTIONS:
            nxt = add_pos(cur, ACTION_DELTAS[action])
            if not in_bounds(nxt, width, height):
                continue
            if nxt in blocked:
                continue
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt == goal:
                # reconstruct
                path = [goal]
                p = cur
                while p is not None:
                    path.append(p)
                    p = parent[p]
                path.reverse()
                return PathResult(True, path)
            q.append(nxt)

    return PathResult(False, [])


def next_action_towards(a: Position, b: Position) -> Optional[str]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if abs(dx) > abs(dy):
        return "RIGHT" if dx > 0 else "LEFT"
    if dy != 0:
        return "DOWN" if dy > 0 else "UP"
    return None


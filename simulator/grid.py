"""Grid representation, layout generation, and pathfinding utilities."""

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
    "WAIT": (0, 0),
}

MOVEMENT_ACTIONS: Tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT")
ALL_ACTIONS: Tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "WAIT")


def manhattan_distance(a: Position, b: Position) -> int:
    """Compute L1 Manhattan distance between two grid coordinates."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def add_pos(pos: Position, delta: Position) -> Position:
    """Return coordinate offset by delta."""
    return (pos[0] + delta[0], pos[1] + delta[1])


@dataclass(frozen=True)
class PathResult:
    """Result of a grid shortest-path search."""

    found: bool
    path: List[Position]

    @property
    def distance(self) -> int:
        """Number of steps in the path, or -1 if unreachable."""
        return len(self.path) - 1 if self.found else -1


class WarehouseGrid:
    """2D discrete warehouse grid containing obstacles, packages, and delivery zones."""

    def __init__(
        self,
        width: int = 10,
        height: int = 10,
        obstacle_density: float = 0.15,
        n_obstacles: Optional[int] = None,
        n_packages: int = 5,
        n_delivery_zones: int = 1,
        seed: Optional[int] = None,
    ) -> None:
        if width < 3 or height < 3:
            raise ValueError("Grid dimensions must be at least 3x3.")
        if not 0.0 <= obstacle_density < 0.85:
            raise ValueError("obstacle_density must be in [0.0, 0.85).")
        if n_packages < 1:
            raise ValueError("n_packages must be at least 1.")
        if n_delivery_zones < 1:
            raise ValueError("n_delivery_zones must be at least 1.")

        self.width = int(width)
        self.height = int(height)
        self.obstacle_density = float(obstacle_density)
        self.explicit_n_obstacles = int(n_obstacles) if n_obstacles is not None else None
        self.n_packages = int(n_packages)
        self.n_delivery_zones = int(n_delivery_zones)
        self._rng = np.random.default_rng(seed)

        self.obstacles: Set[Position] = set()
        self.delivery_zones: Set[Position] = set()
        self.packages: Dict[int, Position] = {}

        # Snapshot of initial layout for deterministic episode resets without regeneration
        self._initial_obstacles: Set[Position] = set()
        self._initial_delivery_zones: Set[Position] = set()
        self._initial_packages: Dict[int, Position] = {}
        self._initial_robot_starts: List[Position] = []

    def in_bounds(self, pos: Position) -> bool:
        """Check whether position lies within grid boundaries."""
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def is_blocked(self, pos: Position, occupied: Optional[Set[Position]] = None) -> bool:
        """Check whether position is out of bounds, an obstacle, or dynamically occupied."""
        if not self.in_bounds(pos):
            return True
        if pos in self.obstacles:
            return True
        if occupied is not None and pos in occupied:
            return True
        return False

    def valid_actions(
        self,
        pos: Position,
        occupied: Optional[Set[Position]] = None,
        include_wait: bool = False,
    ) -> List[str]:
        """Return all collision-free actions from pos."""
        candidates = ALL_ACTIONS if include_wait else MOVEMENT_ACTIONS
        valid: List[str] = []
        for action in candidates:
            if action == "WAIT":
                valid.append(action)
                continue
            nxt = add_pos(pos, ACTION_DELTAS[action])
            if not self.is_blocked(nxt, occupied=occupied):
                valid.append(action)
        return valid

    def local_obstacle_mask(
        self,
        pos: Position,
        occupied: Optional[Set[Position]] = None,
    ) -> Tuple[int, int, int, int]:
        """Return binary (UP, DOWN, LEFT, RIGHT) blockage flags around pos."""
        return tuple(
            1 if self.is_blocked(add_pos(pos, ACTION_DELTAS[a]), occupied=occupied) else 0
            for a in MOVEMENT_ACTIONS
        )  # type: ignore[return-value]

    def shortest_path_bfs(
        self,
        start: Position,
        goal: Position,
        extra_blocked: Optional[Set[Position]] = None,
    ) -> PathResult:
        """Find a shortest 4-connected path from start to goal avoiding obstacles."""
        if start == goal:
            return PathResult(found=True, path=[start])
        blocked = self.obstacles if not extra_blocked else (self.obstacles | extra_blocked)
        if not self.in_bounds(start) or not self.in_bounds(goal) or goal in blocked:
            return PathResult(found=False, path=[])

        queue: deque[Position] = deque([start])
        parent: Dict[Position, Optional[Position]] = {start: None}

        while queue:
            cur = queue.popleft()
            for action in MOVEMENT_ACTIONS:
                nxt = add_pos(cur, ACTION_DELTAS[action])
                if not self.in_bounds(nxt) or nxt in blocked or nxt in parent:
                    continue
                parent[nxt] = cur
                if nxt == goal:
                    path: List[Position] = [goal]
                    node: Optional[Position] = cur
                    while node is not None:
                        path.append(node)
                        node = parent[node]
                    path.reverse()
                    return PathResult(found=True, path=path)
                queue.append(nxt)

        return PathResult(found=False, path=[])

    def bfs_distance(
        self,
        start: Position,
        goal: Position,
        extra_blocked: Optional[Set[Position]] = None,
    ) -> int:
        """Return shortest-path step distance between start and goal, or -1 if unreachable."""
        return self.shortest_path_bfs(start, goal, extra_blocked=extra_blocked).distance

    def _default_delivery_zones(self) -> Set[Position]:
        """Select deterministic corner/edge delivery zones."""
        corners = [
            (self.width - 1, 0),
            (0, self.height - 1),
            (self.width - 1, self.height - 1),
            (0, 0),
        ]
        zones: Set[Position] = set()
        for corner in corners:
            if len(zones) >= self.n_delivery_zones:
                break
            zones.add(corner)
        if len(zones) < self.n_delivery_zones:
            for y in range(self.height):
                for x in range(self.width):
                    if len(zones) >= self.n_delivery_zones:
                        break
                    zones.add((x, y))
        return zones

    def _sample_positions(
        self,
        rng: np.random.Generator,
        count: int,
        forbidden: Set[Position],
    ) -> List[Position]:
        """Sample unique free cells excluding forbidden coordinates."""
        candidates = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in forbidden
        ]
        if count > len(candidates):
            raise ValueError(
                f"Cannot sample {count} positions; only {len(candidates)} free cells remain."
            )
        if count == 0:
            return []
        indices = rng.choice(len(candidates), size=count, replace=False)
        return [candidates[int(i)] for i in indices]

    def _is_layout_solvable(self, robot_starts: Sequence[Position]) -> bool:
        """Verify all robots and packages can reach a delivery zone via BFS."""
        if not self.delivery_zones:
            return False
        anchor = next(iter(self.delivery_zones))
        visited: Set[Position] = {anchor}
        queue: deque[Position] = deque([anchor])
        while queue:
            cur = queue.popleft()
            for action in MOVEMENT_ACTIONS:
                nxt = add_pos(cur, ACTION_DELTAS[action])
                if self.in_bounds(nxt) and nxt not in self.obstacles and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        for dz in self.delivery_zones:
            if dz not in visited:
                return False
        for pos in robot_starts:
            if pos not in visited:
                return False
        for pos in self.packages.values():
            if pos not in visited:
                return False
        return True

    def generate_layout(
        self,
        n_robots: int = 1,
        rng: Optional[np.random.Generator] = None,
        ensure_solvable: bool = True,
        max_retries: int = 50,
    ) -> List[Position]:
        """Generate a warehouse layout and return robot starting positions."""
        gen = rng or self._rng
        total_cells = self.width * self.height
        required_non_obstacles = self.n_delivery_zones + n_robots + self.n_packages
        if required_non_obstacles > total_cells:
            raise ValueError("Grid too small for requested delivery zones, robots, and packages.")

        if self.explicit_n_obstacles is not None:
            target_obstacles = self.explicit_n_obstacles
        else:
            target_obstacles = int(round(total_cells * self.obstacle_density))
        max_obstacles = max(0, total_cells - required_non_obstacles)
        n_obs = min(target_obstacles, max_obstacles)

        best_state: Optional[Tuple[Set[Position], Set[Position], Dict[int, Position], List[Position]]] = None

        attempts = max_retries if ensure_solvable else 1
        for attempt in range(attempts):
            # Gradually relax obstacle count only if extreme clutter blocks all retries
            effective_obs = n_obs if attempt < max_retries - 5 else max(0, n_obs - (attempt - (max_retries - 5)))
            delivery_zones = self._default_delivery_zones()
            forbidden = set(delivery_zones)

            robot_starts = self._sample_positions(gen, n_robots, forbidden)
            forbidden.update(robot_starts)

            packages_list = self._sample_positions(gen, self.n_packages, forbidden)
            packages = {pid: pos for pid, pos in enumerate(packages_list, start=1)}
            forbidden.update(packages_list)

            obstacles = set(self._sample_positions(gen, effective_obs, forbidden))

            self.delivery_zones = delivery_zones
            self.obstacles = obstacles
            self.packages = packages
            best_state = (obstacles, delivery_zones, packages, robot_starts)

            if not ensure_solvable or self._is_layout_solvable(robot_starts):
                break

        if best_state is not None:
            self.obstacles, self.delivery_zones, self.packages, robot_starts = best_state
        else:
            robot_starts = []

        self._initial_obstacles = set(self.obstacles)
        self._initial_delivery_zones = set(self.delivery_zones)
        self._initial_packages = dict(self.packages)
        self._initial_robot_starts = list(robot_starts)
        return list(robot_starts)

    def restore_initial_layout(self) -> List[Position]:
        """Restore the initial obstacles, delivery zones, packages, and robot starts."""
        self.obstacles = set(self._initial_obstacles)
        self.delivery_zones = set(self._initial_delivery_zones)
        self.packages = dict(self._initial_packages)
        return list(self._initial_robot_starts)

    def nearest_delivery_zone(self, pos: Position, use_bfs: bool = False) -> Optional[Position]:
        """Return the closest delivery zone to pos."""
        if not self.delivery_zones:
            return None
        if not use_bfs:
            return min(self.delivery_zones, key=lambda dz: manhattan_distance(pos, dz))
        best_dz: Optional[Position] = None
        best_dist = 10**9
        for dz in self.delivery_zones:
            d = self.bfs_distance(pos, dz)
            if 0 <= d < best_dist:
                best_dist = d
                best_dz = dz
        return best_dz or min(self.delivery_zones, key=lambda dz: manhattan_distance(pos, dz))

    def nearest_package(
        self,
        pos: Position,
        available_packages: Optional[Dict[int, Position]] = None,
        use_bfs: bool = False,
    ) -> Optional[Tuple[int, Position]]:
        """Return (package_id, position) of the nearest unpicked package."""
        pkgs = self.packages if available_packages is None else available_packages
        if not pkgs:
            return None
        if not use_bfs:
            pid = min(pkgs.keys(), key=lambda k: (manhattan_distance(pos, pkgs[k]), k))
            return pid, pkgs[pid]
        best_pid: Optional[int] = None
        best_dist = 10**9
        for pid, ppos in sorted(pkgs.items()):
            d = self.bfs_distance(pos, ppos)
            if 0 <= d < best_dist:
                best_dist = d
                best_pid = pid
        if best_pid is not None:
            return best_pid, pkgs[best_pid]
        pid = min(pkgs.keys(), key=lambda k: (manhattan_distance(pos, pkgs[k]), k))
        return pid, pkgs[pid]

    def summary_stats(self) -> Dict[str, float]:
        """Return structural metrics about the grid layout."""
        total_cells = self.width * self.height
        return {
            "width": self.width,
            "height": self.height,
            "total_cells": total_cells,
            "n_obstacles": len(self.obstacles),
            "actual_obstacle_density": len(self.obstacles) / max(1, total_cells),
            "n_packages": len(self._initial_packages),
            "n_delivery_zones": len(self.delivery_zones),
        }


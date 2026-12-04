from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .utils import (
    ACTION_DELTAS,
    ALL_ACTIONS,
    Position,
    add_pos,
    in_bounds,
    rng_from_seed,
    sample_unique_positions,
)


@dataclass
class StepOutcome:
    step: int
    action: str
    moved: bool
    collision: bool
    picked_up: bool
    delivered: bool
    reward: float
    total_reward: float
    robot_pos: Position
    carrying: bool
    carrying_package_id: Optional[int]
    target: Optional[Position]
    remaining_packages: int
    delivered_packages: int
    done: bool
    event: str


class WarehouseEnvironment:
    """
    Grid-world warehouse environment.

    Entities:
    - Robot: one agent-controlled robot
    - Obstacles: blocked cells
    - Packages: collectible items that must be delivered to a delivery zone
    - Delivery zones: one or more goal cells
    """

    def __init__(
        self,
        width: int,
        height: int,
        n_obstacles: int,
        n_packages: int,
        max_steps: int,
        seed: Optional[int] = None,
        step_penalty: float = -0.10,
        pickup_reward: float = 6.0,
        delivery_reward: float = 18.0,
        collision_penalty: float = -2.5,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.n_obstacles = int(n_obstacles)
        self.n_packages = int(n_packages)
        self.max_steps = int(max_steps)
        self.seed = seed

        self.step_penalty = float(step_penalty)
        self.pickup_reward = float(pickup_reward)
        self.delivery_reward = float(delivery_reward)
        self.collision_penalty = float(collision_penalty)

        self._rng = rng_from_seed(seed)

        # dynamic state
        self.step_count = 0
        self.total_reward = 0.0
        self.collision_count = 0
        self.last_action: str = "—"
        self.last_event: str = "Initialized"

        self.robot_pos: Position = (0, 0)
        self.obstacles: Set[Position] = set()
        self.delivery_zones: Set[Position] = set()
        self.packages_pos: Dict[int, Position] = {}
        self.picked_packages: Set[int] = set()
        self.delivered_packages: Set[int] = set()
        self.carrying_package_id: Optional[int] = None
        self.trail: List[Position] = []

        self.reset(generate_new_layout=True)

    # ---------------------------
    # Layout + State
    # ---------------------------
    def reset(self, generate_new_layout: bool = False) -> None:
        self.step_count = 0
        self.total_reward = 0.0
        self.collision_count = 0
        self.last_action = "—"
        self.last_event = "Reset"
        self.carrying_package_id = None
        self.trail = []
        self.picked_packages = set()
        self.delivered_packages = set()

        if generate_new_layout:
            self._generate_layout()
        else:
            # keep layout but respawn robot/packages to initial layout positions
            # (simpler: regenerate layout deterministically with same seed offset)
            self._generate_layout()

        self.trail.append(self.robot_pos)

    def _generate_layout(self) -> None:
        if self.width <= 2 or self.height <= 2:
            raise ValueError("Grid is too small. Use at least 3x3.")
        if self.n_packages < 1:
            raise ValueError("Number of packages must be at least 1.")

        # One delivery zone by default (top-right corner is visually nice)
        delivery = (self.width - 1, 0)
        self.delivery_zones = {delivery}

        forbidden = set(self.delivery_zones)
        # Ensure robot doesn't start on delivery for clearer gameplay
        robot = sample_unique_positions(self._rng, self.width, self.height, 1, forbidden=forbidden)[0]
        forbidden.add(robot)

        # obstacles
        max_obstacles = max(0, self.width * self.height - len(forbidden) - self.n_packages - 1)
        n_obstacles = min(self.n_obstacles, max_obstacles)
        obstacles = set(sample_unique_positions(self._rng, self.width, self.height, n_obstacles, forbidden=forbidden))
        forbidden |= obstacles

        # packages
        packages = sample_unique_positions(self._rng, self.width, self.height, self.n_packages, forbidden=forbidden)
        self.packages_pos = {i: p for i, p in enumerate(packages, start=1)}

        self.robot_pos = robot
        self.obstacles = obstacles

    # ---------------------------
    # Queries
    # ---------------------------
    def valid_actions(self) -> List[str]:
        actions: List[str] = []
        for a in ALL_ACTIONS:
            nxt = add_pos(self.robot_pos, ACTION_DELTAS[a])
            if not in_bounds(nxt, self.width, self.height):
                continue
            if nxt in self.obstacles:
                continue
            actions.append(a)
        return actions or list(ALL_ACTIONS)

    def remaining_packages(self) -> int:
        return self.n_packages - len(self.delivered_packages)

    def delivered_count(self) -> int:
        return len(self.delivered_packages)

    def carrying(self) -> bool:
        return self.carrying_package_id is not None

    def package_positions_remaining(self) -> Dict[int, Position]:
        out: Dict[int, Position] = {}
        for pid, pos in self.packages_pos.items():
            if pid in self.delivered_packages:
                continue
            if pid in self.picked_packages:
                continue
            out[pid] = pos
        return out

    def current_target(self) -> Optional[Position]:
        if self.carrying():
            # target = nearest delivery zone (usually 1)
            return next(iter(self.delivery_zones))
        remaining = self.package_positions_remaining()
        if not remaining:
            return next(iter(self.delivery_zones))
        # nearest package by manhattan
        robot = self.robot_pos
        pid = min(remaining.keys(), key=lambda k: abs(remaining[k][0] - robot[0]) + abs(remaining[k][1] - robot[1]))
        return remaining[pid]

    def is_done(self) -> bool:
        return self.step_count >= self.max_steps or self.remaining_packages() == 0

    # ---------------------------
    # Step transition
    # ---------------------------
    def step(self, action: str) -> StepOutcome:
        if self.is_done():
            return self._outcome(
                action=action,
                moved=False,
                collision=False,
                picked_up=False,
                delivered=False,
                reward=0.0,
                event="Episode already finished",
            )

        if action not in ALL_ACTIONS:
            action = "UP"

        self.step_count += 1
        self.last_action = action

        moved = False
        collision = False
        picked_up = False
        delivered = False
        reward = self.step_penalty
        event_parts: List[str] = []

        nxt = add_pos(self.robot_pos, ACTION_DELTAS[action])
        if not in_bounds(nxt, self.width, self.height) or (nxt in self.obstacles):
            collision = True
            self.collision_count += 1
            reward += self.collision_penalty
            event_parts.append("Collision")
        else:
            self.robot_pos = nxt
            moved = True
            self.trail.append(self.robot_pos)

        # pickup
        if not self.carrying():
            for pid, pos in self.packages_pos.items():
                if pid in self.delivered_packages or pid in self.picked_packages:
                    continue
                if pos == self.robot_pos:
                    self.picked_packages.add(pid)
                    self.carrying_package_id = pid
                    picked_up = True
                    reward += self.pickup_reward
                    event_parts.append(f"Picked P{pid}")
                    break

        # delivery
        if self.carrying() and (self.robot_pos in self.delivery_zones):
            pid = int(self.carrying_package_id)  # not None here
            self.delivered_packages.add(pid)
            self.carrying_package_id = None
            delivered = True
            reward += self.delivery_reward
            event_parts.append(f"Delivered P{pid}")

        self.total_reward += float(reward)
        done = self.is_done()

        if not event_parts:
            event_parts.append("Moved" if moved else "Bumped")
        if done:
            if self.remaining_packages() == 0:
                event_parts.append("All delivered")
            else:
                event_parts.append("Max steps reached")

        self.last_event = " · ".join(event_parts)
        return self._outcome(
            action=action,
            moved=moved,
            collision=collision,
            picked_up=picked_up,
            delivered=delivered,
            reward=reward,
            event=self.last_event,
        )

    def _outcome(
        self,
        action: str,
        moved: bool,
        collision: bool,
        picked_up: bool,
        delivered: bool,
        reward: float,
        event: str,
    ) -> StepOutcome:
        return StepOutcome(
            step=self.step_count,
            action=action,
            moved=moved,
            collision=collision,
            picked_up=picked_up,
            delivered=delivered,
            reward=float(reward),
            total_reward=float(self.total_reward),
            robot_pos=self.robot_pos,
            carrying=self.carrying(),
            carrying_package_id=self.carrying_package_id,
            target=self.current_target(),
            remaining_packages=self.remaining_packages(),
            delivered_packages=self.delivered_count(),
            done=self.is_done(),
            event=event,
        )


"""Robot state model and per-robot telemetry tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .grid import Position


@dataclass
class Robot:
    """Represents an autonomous warehouse robot operating on the grid."""

    robot_id: int
    pos: Position
    start_pos: Position = (0, 0)
    carrying_package_id: Optional[int] = None
    total_reward: float = 0.0
    raw_reward: float = 0.0
    steps_taken: int = 0
    collisions: int = 0
    wall_collisions: int = 0
    robot_collisions: int = 0
    pickups: int = 0
    deliveries: int = 0
    distance_traveled: int = 0
    trail: List[Position] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.start_pos == (0, 0) and self.pos != (0, 0):
            self.start_pos = self.pos
        if not self.trail:
            self.trail = [self.pos]

    @property
    def is_carrying(self) -> bool:
        """Return True if the robot is currently carrying a package."""
        return self.carrying_package_id is not None

    def reset(self, pos: Optional[Position] = None) -> None:
        """Reset per-episode counters and reposition the robot."""
        if pos is not None:
            self.pos = pos
            self.start_pos = pos
        else:
            self.pos = self.start_pos
        self.carrying_package_id = None
        self.total_reward = 0.0
        self.raw_reward = 0.0
        self.steps_taken = 0
        self.collisions = 0
        self.wall_collisions = 0
        self.robot_collisions = 0
        self.pickups = 0
        self.deliveries = 0
        self.distance_traveled = 0
        self.trail = [self.pos]


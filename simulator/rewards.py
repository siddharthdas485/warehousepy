"""Reward configuration and step-level reward computation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class RewardConfig:
    """Configurable reward structure for warehouse navigation tasks."""

    step_penalty: float = -0.1
    wait_penalty: float = -0.15
    wall_collision_penalty: float = -2.0
    robot_collision_penalty: float = -3.0
    pickup_reward: float = 6.0
    delivery_reward: float = 18.0
    completion_bonus: float = 10.0
    shaping_scale: float = 0.4

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "RewardConfig":
        """Create RewardConfig from a dictionary, falling back to defaults."""
        if not data:
            return cls()
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: float(v) for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, float]:
        """Serialize reward parameters to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed decomposition of a single step's reward signal."""

    step: float
    collision: float
    pickup: float
    delivery: float
    shaping: float
    completion: float

    @property
    def raw_total(self) -> float:
        """Task reward excluding potential-based shaping."""
        return self.step + self.collision + self.pickup + self.delivery + self.completion

    @property
    def shaped_total(self) -> float:
        """Full reward including potential-based distance shaping."""
        return self.raw_total + self.shaping


class RewardCalculator:
    """Computes raw task rewards and potential-based shaping rewards."""

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.config = config or RewardConfig()

    def compute(
        self,
        waited: bool = False,
        wall_collision: bool = False,
        robot_collision: bool = False,
        picked_up: bool = False,
        delivered: bool = False,
        episode_completed: bool = False,
        prev_target_dist: Optional[int] = None,
        new_target_dist: Optional[int] = None,
    ) -> RewardBreakdown:
        """Calculate step reward components."""
        step_r = self.config.wait_penalty if waited else self.config.step_penalty

        collision_r = 0.0
        if wall_collision:
            collision_r += self.config.wall_collision_penalty
        if robot_collision:
            collision_r += self.config.robot_collision_penalty

        pickup_r = self.config.pickup_reward if picked_up else 0.0
        delivery_r = self.config.delivery_reward if delivered else 0.0
        completion_r = self.config.completion_bonus if episode_completed else 0.0

        # Potential-based shaping only on pure transit steps (when target didn't switch)
        shaping_r = 0.0
        if (
            self.config.shaping_scale != 0.0
            and not picked_up
            and not delivered
            and prev_target_dist is not None
            and new_target_dist is not None
        ):
            shaping_r = self.config.shaping_scale * float(prev_target_dist - new_target_dist)

        return RewardBreakdown(
            step=step_r,
            collision=collision_r,
            pickup=pickup_r,
            delivery=delivery_r,
            shaping=shaping_r,
            completion=completion_r,
        )


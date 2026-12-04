from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .environment import StepOutcome


def efficiency_score(
    delivered: int,
    steps: int,
    collisions: int,
    total_reward: float,
) -> float:
    """
    Simple, explainable score for a hackathon dashboard:
    - Reward matters (already encodes step/collision/delivery)
    - But we also add a visible efficiency component for comparisons.
    """
    if steps <= 0:
        return 0.0
    delivery_rate = delivered / max(1, steps)
    collision_rate = collisions / max(1, steps)
    score = (delivery_rate * 100.0) + (total_reward / max(1.0, steps)) * 5.0 - (collision_rate * 120.0)
    return float(max(-999.0, min(999.0, score)))


def ai_style_message(delivered: int, total_packages: int, collisions: int, steps: int) -> str:
    if total_packages <= 0:
        return "Simulation completed."
    completion = delivered / total_packages
    collision_rate = collisions / max(1, steps)

    if completion >= 1.0 and collision_rate < 0.05:
        return "The robot performed efficiently with minimal collisions and excellent task completion."
    if completion >= 1.0 and collision_rate >= 0.05:
        return "All packages were delivered, but collisions indicate the strategy can improve its obstacle handling."
    if completion >= 0.7:
        return "Good throughput overall. Better path planning could boost completion and reduce wasted steps."
    if completion >= 0.3:
        return "Partial completion achieved. The strategy needs better target prioritization and collision avoidance."
    return "Low completion. Consider smarter navigation and obstacle-aware planning to improve performance."


@dataclass
class MetricsTracker:
    total_packages: int
    agent_name: str
    records: List[Dict[str, Any]]

    def __init__(self, total_packages: int, agent_name: str) -> None:
        self.total_packages = int(total_packages)
        self.agent_name = str(agent_name)
        self.records = []

    def log(self, outcome: StepOutcome) -> None:
        self.records.append(
            {
                "step": int(outcome.step),
                "action": outcome.action,
                "reward": float(outcome.reward),
                "total_reward": float(outcome.total_reward),
                "collisions": int(outcome.collision),
                "collision_count": None,  # filled by app (optional)
                "picked_up": int(outcome.picked_up),
                "delivered": int(outcome.delivered),
                "delivered_packages": int(outcome.delivered_packages),
                "remaining_packages": int(outcome.remaining_packages),
                "robot_x": int(outcome.robot_pos[0]),
                "robot_y": int(outcome.robot_pos[1]),
                "carrying": int(outcome.carrying),
                "carrying_package_id": outcome.carrying_package_id,
                "target_x": None if outcome.target is None else int(outcome.target[0]),
                "target_y": None if outcome.target is None else int(outcome.target[1]),
                "done": int(outcome.done),
                "event": outcome.event,
                "agent": self.agent_name,
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame(
                columns=[
                    "step",
                    "action",
                    "reward",
                    "total_reward",
                    "delivered_packages",
                    "remaining_packages",
                    "event",
                    "agent",
                ]
            )
        df = pd.DataFrame(self.records)
        df["collision_count"] = df["collisions"].cumsum()
        df["deliveries_cum"] = df["delivered"].cumsum()
        df["reward_smooth"] = df["reward"].rolling(window=10, min_periods=1).mean()
        return df

    def summary(self, steps: int, delivered: int, collisions: int, total_reward: float) -> Dict[str, Any]:
        score = efficiency_score(delivered, steps, collisions, total_reward)
        completion_pct = 100.0 * (delivered / max(1, self.total_packages))
        msg = ai_style_message(delivered, self.total_packages, collisions, steps)
        return {
            "steps": int(steps),
            "delivered": int(delivered),
            "total_packages": int(self.total_packages),
            "collisions": int(collisions),
            "total_reward": float(total_reward),
            "efficiency_score": float(score),
            "completion_pct": float(completion_pct),
            "ai_message": msg,
            "agent": self.agent_name,
        }


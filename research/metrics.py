"""Research-grade episode metrics, confidence intervals, and hypothesis testing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
import yaml

from simulator.simulation import EpisodeResult


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML experiment configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def episode_to_metrics(
    result: EpisodeResult,
    agent_name: str,
    experiment: str,
    episode_idx: int,
    seed: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert an EpisodeResult into a flat dictionary of research metrics."""
    steps = max(1, int(result.steps))
    delivery_rate = float(result.delivered_packages) / max(1, int(result.total_packages))
    throughput = float(result.delivered_packages) / float(steps)
    collision_rate = float(result.total_collisions) / float(steps)
    robot_collision_rate = float(result.robot_collisions) / float(steps)

    # Path efficiency: ratio of estimated BFS lower bound to actual distance/steps, clipped to [0, 1]
    if result.success and result.total_distance > 0 and result.bfs_baseline_steps > 0:
        path_efficiency = min(1.0, float(result.bfs_baseline_steps) / float(result.total_distance))
    elif result.success and result.total_distance == 0:
        path_efficiency = 1.0
    else:
        path_efficiency = 0.0

    row: Dict[str, Any] = {
        "experiment": experiment,
        "agent": agent_name,
        "episode": int(episode_idx),
        "seed": int(seed),
        "n_robots": int(result.n_robots),
        "grid_width": int(result.grid_width),
        "grid_height": int(result.grid_height),
        "obstacle_density": float(result.obstacle_density),
        "steps": int(result.steps),
        "success": int(result.success),
        "delivered_packages": int(result.delivered_packages),
        "total_packages": int(result.total_packages),
        "delivery_rate": float(delivery_rate),
        "throughput_per_100_steps": float(throughput * 100.0),
        "total_reward": float(result.total_reward),
        "raw_reward": float(result.raw_reward),
        "total_collisions": int(result.total_collisions),
        "wall_collisions": int(result.wall_collisions),
        "robot_collisions": int(result.robot_collisions),
        "collision_rate": float(collision_rate),
        "robot_collision_rate": float(robot_collision_rate),
        "total_distance": int(result.total_distance),
        "bfs_baseline_steps": int(result.bfs_baseline_steps),
        "path_efficiency": float(path_efficiency),
    }
    if extra:
        row.update(extra)
    return row


def confidence_interval_95(values: Sequence[float]) -> float:
    """Compute half-width of the 95% Student-t confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 2:
        return 0.0
    sem = float(np.std(arr, ddof=1) / np.sqrt(n))
    if sem == 0.0:
        return 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * sem


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute pooled-SD Cohen's d effect size for (a - b)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return 0.0
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    pooled_var = ((len(x) - 1) * vx + (len(y) - 1) * vy) / (len(x) + len(y) - 2)
    if pooled_var <= 1e-12:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / np.sqrt(pooled_var))


def summarize_dataframe(
    df: pd.DataFrame,
    group_cols: List[str],
    metric_cols: Iterable[str],
) -> pd.DataFrame:
    """Aggregate metrics by group_cols with mean, std, 95% CI, median, and IQR."""
    rows: List[Dict[str, Any]] = []
    for keys, group in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        entry: Dict[str, Any] = dict(zip(group_cols, keys))
        entry["n"] = int(len(group))
        for col in metric_cols:
            if col not in group.columns:
                continue
            vals = group[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                continue
            q75, q25 = np.percentile(vals, [75, 25])
            entry[f"{col}_mean"] = float(np.mean(vals))
            entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            entry[f"{col}_ci95"] = confidence_interval_95(vals)
            entry[f"{col}_median"] = float(np.median(vals))
            entry[f"{col}_iqr"] = float(q75 - q25)
        rows.append(entry)
    return pd.DataFrame(rows)


def pairwise_significance_tests(
    df: pd.DataFrame,
    metric: str,
    reference_agent: str = "Q-Learning",
    agent_col: str = "agent",
) -> pd.DataFrame:
    """Run Welch's t-test and Mann-Whitney U test comparing reference_agent vs each baseline."""
    ref_vals = df.loc[df[agent_col] == reference_agent, metric].dropna().to_numpy(dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    if len(ref_vals) < 2:
        return pd.DataFrame(rows)

    for other_agent in df[agent_col].unique():
        if other_agent == reference_agent:
            continue
        other_vals = df.loc[df[agent_col] == other_agent, metric].dropna().to_numpy(dtype=np.float64)
        if len(other_vals) < 2:
            continue

        if np.allclose(ref_vals, other_vals) or (
            float(np.std(ref_vals)) < 1e-12 and float(np.std(other_vals)) < 1e-12
        ):
            t_stat, t_p = 0.0, 1.0
            u_stat, u_p = 0.0, 1.0
        else:
            t_res = stats.ttest_ind(ref_vals, other_vals, equal_var=False)
            t_stat = float(t_res.statistic)
            t_p = float(t_res.pvalue)
            u_res = stats.mannwhitneyu(ref_vals, other_vals, alternative="two-sided")
            u_stat = float(u_res.statistic)
            u_p = float(u_res.pvalue)

        rows.append(
            {
                "metric": metric,
                "agent_a": reference_agent,
                "agent_b": str(other_agent),
                "mean_a": float(np.mean(ref_vals)),
                "mean_b": float(np.mean(other_vals)),
                "diff_a_minus_b": float(np.mean(ref_vals) - np.mean(other_vals)),
                "cohens_d": cohens_d(ref_vals, other_vals),
                "welch_t_stat": t_stat,
                "welch_p_value": t_p,
                "mannwhitney_u": u_stat,
                "mannwhitney_p_value": u_p,
                "significant_0_05": bool(u_p < 0.05),
            }
        )
    return pd.DataFrame(rows)

"""Publication-quality figure generation for WarehousePy research results."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.metrics import confidence_interval_95

AGENT_COLORS: Dict[str, str] = {
    "Random": "#64748B",
    "Greedy": "#D97706",
    "Q-Learning": "#0284C7",
}

AGENT_ORDER: List[str] = ["Random", "Greedy", "Q-Learning"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _ordered_agents(df: pd.DataFrame) -> List[str]:
    present = list(df["agent"].unique())
    ordered = [a for a in AGENT_ORDER if a in present]
    for a in present:
        if a not in ordered:
            ordered.append(a)
    return ordered


def plot_single_robot(df: pd.DataFrame, out_path: Path) -> Path:
    """Create 2x2 comparison figure for single-robot policy benchmarks."""
    agents = _ordered_agents(df)
    metrics = [
        ("delivery_rate", "Delivery Completion Rate", "Fraction Delivered"),
        ("raw_reward", "Episode Task Reward", "Cumulative Raw Reward"),
        ("steps", "Episode Makespan", "Steps to Finish"),
        ("total_collisions", "Collision Count", "Collisions per Episode"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    for ax, (col, title, ylabel) in zip(axes.flat, metrics):
        means = []
        cis = []
        colors = []
        for agent in agents:
            vals = df.loc[df["agent"] == agent, col].dropna().to_numpy(dtype=np.float64)
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
            cis.append(confidence_interval_95(vals) if len(vals) > 1 else 0.0)
            colors.append(AGENT_COLORS.get(agent, "#475569"))

        x = np.arange(len(agents))
        bars = ax.bar(x, means, yerr=cis, capsize=5, color=colors, edgecolor="#1E293B", linewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(agents)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

        y_tops = [m + c if m >= 0 else m - c for m, c in zip(means, cis)]
        y_min = min(0.0, min(y_tops))
        y_max = max(0.0, max(y_tops))
        span = max(1e-6, y_max - y_min)
        if col == "delivery_rate":
            ax.set_ylim(0.0, 1.18)
        else:
            ax.set_ylim(y_min - (0.16 * span if y_min < 0 else 0.0), y_max + 0.16 * span)

        for bar, mean_v, ci_v in zip(bars, means, cis):
            if mean_v >= 0:
                anchor_y = mean_v + ci_v
                offset = (0, 4)
                va = "bottom"
            else:
                anchor_y = mean_v - ci_v
                offset = (0, -4)
                va = "top"
            ax.annotate(
                f"{mean_v:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, anchor_y),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8.5,
            )

    fig.suptitle("Single-Robot Warehouse Navigation Policy Comparison (Mean ± 95% CI)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multi_robot(df: pd.DataFrame, out_path: Path) -> Path:
    """Create 1x3 scaling figure across robot fleet sizes."""
    agents = _ordered_agents(df)
    metrics = [
        ("throughput_per_100_steps", "Fleet Throughput", "Deliveries / 100 Steps"),
        ("steps", "Episode Makespan", "Steps"),
        ("robot_collisions", "Inter-Robot Conflicts", "Robot Collisions / Episode"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    robot_counts = sorted(df["n_robots"].unique())

    for ax, (col, title, ylabel) in zip(axes, metrics):
        for agent in agents:
            means = []
            cis = []
            for n_r in robot_counts:
                vals = df.loc[(df["agent"] == agent) & (df["n_robots"] == n_r), col].dropna().to_numpy(dtype=np.float64)
                means.append(float(np.mean(vals)) if len(vals) else 0.0)
                cis.append(confidence_interval_95(vals) if len(vals) > 1 else 0.0)
            means_arr = np.asarray(means)
            cis_arr = np.asarray(cis)
            color = AGENT_COLORS.get(agent, "#475569")
            ax.plot(robot_counts, means_arr, marker="o", linewidth=2.0, label=agent, color=color)
            ax.fill_between(robot_counts, means_arr - cis_arr, means_arr + cis_arr, alpha=0.15, color=color)

        ax.set_xticks(robot_counts)
        ax.set_xlabel("Number of Robots")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=True)

    fig.suptitle("Multi-Robot Fleet Scaling Performance (Mean ± 95% CI)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_obstacle_density(df: pd.DataFrame, out_path: Path) -> Path:
    """Create 1x3 robustness figure across obstacle densities."""
    agents = _ordered_agents(df)
    metrics = [
        ("delivery_rate", "Task Completion vs. Clutter", "Delivery Rate"),
        ("raw_reward", "Task Reward vs. Clutter", "Cumulative Raw Reward"),
        ("total_collisions", "Collisions vs. Clutter", "Collisions / Episode"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    densities = sorted(df["obstacle_density"].unique())
    density_pct = [d * 100.0 for d in densities]

    for ax, (col, title, ylabel) in zip(axes, metrics):
        for agent in agents:
            means = []
            cis = []
            for d in densities:
                vals = (
                    df.loc[(df["agent"] == agent) & (np.isclose(df["obstacle_density"], d)), col]
                    .dropna()
                    .to_numpy(dtype=np.float64)
                )
                means.append(float(np.mean(vals)) if len(vals) else 0.0)
                cis.append(confidence_interval_95(vals) if len(vals) > 1 else 0.0)
            means_arr = np.asarray(means)
            cis_arr = np.asarray(cis)
            color = AGENT_COLORS.get(agent, "#475569")
            ax.plot(density_pct, means_arr, marker="s", linewidth=2.0, label=agent, color=color)
            ax.fill_between(density_pct, means_arr - cis_arr, means_arr + cis_arr, alpha=0.15, color=color)

        ax.set_xlabel("Obstacle Density (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if col == "delivery_rate":
            ax.set_ylim(-0.02, 1.08)
        ax.legend(frameon=True)

    fig.suptitle("Policy Robustness Across Warehouse Obstacle Densities (Mean ± 95% CI)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_convergence(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Q-learning multi-seed training and greedy evaluation convergence curves."""
    grouped = df.groupby("episode", as_index=False).agg(
        train_reward_mean=("train_reward", "mean"),
        train_reward_std=("train_reward", "std"),
        train_coll_mean=("train_collisions", "mean"),
        train_coll_std=("train_collisions", "std"),
        epsilon_mean=("epsilon", "mean"),
    )

    eval_df = df.dropna(subset=["eval_delivery_rate"])
    eval_grouped = eval_df.groupby("episode", as_index=False).agg(
        eval_delivery_mean=("eval_delivery_rate", "mean"),
        eval_delivery_std=("eval_delivery_rate", "std"),
        eval_reward_mean=("eval_raw_reward", "mean"),
        eval_reward_std=("eval_raw_reward", "std"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel 1: Training & Eval Reward
    ax0 = axes[0]
    ep = grouped["episode"]
    tr_m = grouped["train_reward_mean"].rolling(window=10, min_periods=1).mean()
    tr_s = grouped["train_reward_std"].fillna(0.0).rolling(window=10, min_periods=1).mean()
    ax0.plot(ep, tr_m, color="#0284C7", linewidth=1.8, label="Train Reward (10-ep MA)")
    ax0.fill_between(ep, tr_m - tr_s, tr_m + tr_s, color="#0284C7", alpha=0.15)
    if not eval_grouped.empty:
        ax0.plot(
            eval_grouped["episode"],
            eval_grouped["eval_reward_mean"],
            color="#0F766E",
            marker="o",
            markersize=4,
            linewidth=1.8,
            label="Greedy Eval Raw Reward",
        )
    ax0.set_title("Reward Convergence")
    ax0.set_xlabel("Training Episode")
    ax0.set_ylabel("Episode Reward")
    ax0.legend(frameon=True)

    # Panel 2: Evaluation Delivery Rate
    ax1 = axes[1]
    if not eval_grouped.empty:
        ev_ep = eval_grouped["episode"]
        ev_m = eval_grouped["eval_delivery_mean"]
        ev_s = eval_grouped["eval_delivery_std"].fillna(0.0)
        ax1.plot(ev_ep, ev_m, color="#16A34A", marker="o", markersize=4, linewidth=2.0, label="Eval Delivery Rate")
        ax1.fill_between(ev_ep, np.clip(ev_m - ev_s, 0, 1), np.clip(ev_m + ev_s, 0, 1), color="#16A34A", alpha=0.18)
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_title("Greedy Policy Delivery Rate")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Delivery Rate")
    ax1.legend(frameon=True)

    # Panel 3: Collisions & Epsilon Decay
    ax2 = axes[2]
    cm = grouped["train_coll_mean"].rolling(window=10, min_periods=1).mean()
    l1 = ax2.plot(ep, cm, color="#DC2626", linewidth=1.8, label="Train Collisions (10-ep MA)")
    ax2.set_xlabel("Training Episode")
    ax2.set_ylabel("Collisions / Episode", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_title("Collision Reduction & Exploration")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    l2 = ax2_r.plot(ep, grouped["epsilon_mean"], color="#7C3AED", linestyle="--", linewidth=1.5, label="Epsilon")
    ax2_r.set_ylabel("Epsilon", color="#7C3AED")
    ax2_r.tick_params(axis="y", labelcolor="#7C3AED")
    ax2_r.set_ylim(0.0, 1.05)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper right", frameon=True)

    fig.suptitle("Q-Learning Training Dynamics Across Multiple Seeds", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_hyperparameter_sensitivity(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot heatmap of evaluation raw reward over (alpha, gamma) grid."""
    pivot = df.pivot_table(index="alpha", columns="gamma", values="eval_raw_reward", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.grid(False)
    vals = pivot.to_numpy(dtype=np.float64)
    im = ax.imshow(vals, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([f"{r:.2f}" for r in pivot.index])
    ax.set_xlabel("Discount Factor (γ)")
    ax.set_ylabel("Learning Rate (α)")
    ax.set_title("Q-Learning Hyperparameter Sensitivity (Mean Eval Raw Reward)")

    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    thresh = vmin + 0.55 * (vmax - vmin) if vmax > vmin else vmax
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            text_color = "white" if vals[i, j] >= thresh else "#0F172A"
            ax.text(j, i, f"{vals[i, j]:.1f}", ha="center", va="center", color=text_color, fontweight="bold")

    fig.colorbar(im, ax=ax, label="Eval Raw Reward")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    raw_dir: Path = Path("results/raw"),
    figures_dir: Path = Path("results/figures"),
) -> List[Path]:
    """Generate all available research figures from raw experiment CSVs."""
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    single_path = raw_dir / "single_robot_results.csv"
    if single_path.exists():
        generated.append(plot_single_robot(pd.read_csv(single_path), figures_dir / "fig1_single_robot_comparison.png"))

    multi_path = raw_dir / "multi_robot_results.csv"
    if multi_path.exists():
        generated.append(plot_multi_robot(pd.read_csv(multi_path), figures_dir / "fig2_multi_robot_scaling.png"))

    obs_path = raw_dir / "obstacle_density_results.csv"
    if obs_path.exists():
        generated.append(plot_obstacle_density(pd.read_csv(obs_path), figures_dir / "fig3_obstacle_density.png"))

    curves_path = raw_dir / "training_curves.csv"
    if curves_path.exists():
        generated.append(
            plot_training_convergence(pd.read_csv(curves_path), figures_dir / "fig4_training_convergence.png")
        )

    sens_path = raw_dir / "hyperparameter_sensitivity.csv"
    if sens_path.exists():
        generated.append(
            plot_hyperparameter_sensitivity(
                pd.read_csv(sens_path), figures_dir / "fig5_hyperparameter_sensitivity.png"
            )
        )

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate WarehousePy research figures.")
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    figs = generate_all_figures(raw_dir=args.raw_dir, figures_dir=args.figures_dir)
    print(f"Generated {len(figs)} figures in {args.figures_dir}")


if __name__ == "__main__":
    main()

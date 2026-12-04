"""Statistical post-processing and paper-ready summary table generation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd

from research.metrics import pairwise_significance_tests, summarize_dataframe

CORE_METRICS = [
    "delivery_rate",
    "success",
    "raw_reward",
    "total_reward",
    "steps",
    "total_collisions",
    "collision_rate",
    "throughput_per_100_steps",
    "path_efficiency",
]


def _format_mean_std(df: pd.DataFrame, group_cols: List[str], metrics: List[str]) -> str:
    """Format a summary DataFrame as a clean Markdown table with mean ± std."""
    headers = group_cols + [m for m in metrics if f"{m}_mean" in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells: List[str] = []
        for col in group_cols:
            val = row[col]
            cells.append(f"{val:.2f}" if isinstance(val, float) else str(val))
        for m in metrics:
            if f"{m}_mean" not in df.columns:
                continue
            mean_v = float(row[f"{m}_mean"])
            std_v = float(row[f"{m}_std"])
            cells.append(f"{mean_v:.3f} ± {std_v:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def analyze_all(
    raw_dir: Path = Path("results/raw"),
    processed_dir: Path = Path("results/processed"),
) -> Dict[str, pd.DataFrame]:
    """Load raw CSV outputs, compute summary stats & tests, and export tables."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, pd.DataFrame] = {}
    md_sections: List[str] = ["# WarehousePy Experimental Summary Tables\n"]

    # 1. Single-robot comparison + significance tests
    single_path = raw_dir / "single_robot_results.csv"
    if single_path.exists():
        df_single = pd.read_csv(single_path)
        summary_single = summarize_dataframe(df_single, ["agent"], CORE_METRICS)
        summary_single.to_csv(processed_dir / "single_robot_summary.csv", index=False)
        outputs["single_robot_summary"] = summary_single

        test_frames = []
        for metric in ["raw_reward", "delivery_rate", "steps", "total_collisions", "path_efficiency"]:
            if metric in df_single.columns:
                tf = pairwise_significance_tests(df_single, metric=metric, reference_agent="Q-Learning")
                if not tf.empty:
                    test_frames.append(tf)
        if test_frames:
            df_tests = pd.concat(test_frames, ignore_index=True)
            df_tests.to_csv(processed_dir / "statistical_tests.csv", index=False)
            outputs["statistical_tests"] = df_tests

        md_sections.append("## 1. Single-Robot Policy Comparison\n")
        md_sections.append(
            _format_mean_std(
                summary_single,
                ["agent"],
                ["delivery_rate", "raw_reward", "steps", "total_collisions", "path_efficiency"],
            )
        )
        md_sections.append("")

        if "statistical_tests" in outputs:
            md_sections.append("### Statistical Hypothesis Tests (Reference: Q-Learning)\n")
            tdf = outputs["statistical_tests"]
            md_sections.append(
                "| Metric | Baseline | Diff (QL - Base) | Cohen's d | Mann-Whitney p | Welch t p |"
            )
            md_sections.append("| --- | --- | --- | --- | --- | --- |")
            for _, r in tdf.iterrows():
                md_sections.append(
                    f"| {r['metric']} | {r['agent_b']} | {r['diff_a_minus_b']:.3f} | "
                    f"{r['cohens_d']:.3f} | {r['mannwhitney_p_value']:.4e} | {r['welch_p_value']:.4e} |"
                )
            md_sections.append("")

    # 2. Multi-robot scaling
    multi_path = raw_dir / "multi_robot_results.csv"
    if multi_path.exists():
        df_multi = pd.read_csv(multi_path)
        multi_metrics = CORE_METRICS + ["robot_collisions", "packages_per_robot"]
        summary_multi = summarize_dataframe(df_multi, ["n_robots", "agent"], multi_metrics)
        summary_multi.to_csv(processed_dir / "multi_robot_summary.csv", index=False)
        outputs["multi_robot_summary"] = summary_multi

        md_sections.append("## 2. Multi-Robot Fleet Scaling\n")
        md_sections.append(
            _format_mean_std(
                summary_multi,
                ["n_robots", "agent"],
                ["delivery_rate", "throughput_per_100_steps", "steps", "robot_collisions"],
            )
        )
        md_sections.append("")

    # 3. Obstacle density sweep
    obs_path = raw_dir / "obstacle_density_results.csv"
    if obs_path.exists():
        df_obs = pd.read_csv(obs_path)
        summary_obs = summarize_dataframe(df_obs, ["obstacle_density", "agent"], CORE_METRICS)
        summary_obs.to_csv(processed_dir / "obstacle_density_summary.csv", index=False)
        outputs["obstacle_density_summary"] = summary_obs

        md_sections.append("## 3. Obstacle Density Robustness\n")
        md_sections.append(
            _format_mean_std(
                summary_obs,
                ["obstacle_density", "agent"],
                ["delivery_rate", "raw_reward", "total_collisions", "steps"],
            )
        )
        md_sections.append("")

    # 4. Training convergence & hyperparameter sensitivity
    curves_path = raw_dir / "training_curves.csv"
    if curves_path.exists():
        df_curves = pd.read_csv(curves_path)
        summary_curves = summarize_dataframe(
            df_curves,
            ["episode"],
            [
                "train_reward",
                "train_raw_reward",
                "train_delivery_rate",
                "train_collisions",
                "mean_td_error",
                "epsilon",
                "eval_reward",
                "eval_delivery_rate",
                "eval_collisions",
            ],
        )
        summary_curves.to_csv(processed_dir / "training_summary.csv", index=False)
        outputs["training_summary"] = summary_curves

    sens_path = raw_dir / "hyperparameter_sensitivity.csv"
    if sens_path.exists():
        df_sens = pd.read_csv(sens_path)
        summary_sens = summarize_dataframe(
            df_sens,
            ["alpha", "gamma"],
            ["eval_reward", "eval_raw_reward", "eval_delivery_rate", "eval_collisions", "eval_steps"],
        )
        summary_sens.to_csv(processed_dir / "hyperparameter_summary.csv", index=False)
        outputs["hyperparameter_summary"] = summary_sens

        md_sections.append("## 4. Q-Learning Hyperparameter Sensitivity\n")
        md_sections.append(
            _format_mean_std(
                summary_sens,
                ["alpha", "gamma"],
                ["eval_delivery_rate", "eval_raw_reward", "eval_collisions", "eval_steps"],
            )
        )
        md_sections.append("")

    (processed_dir / "paper_tables.md").write_text("\n".join(md_sections), encoding="utf-8")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze raw WarehousePy experiment results.")
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("results/processed"))
    args = parser.parse_args()
    outputs = analyze_all(raw_dir=args.raw_dir, processed_dir=args.processed_dir)
    print(f"Generated {len(outputs)} processed summary tables in {args.processed_dir}")


if __name__ == "__main__":
    main()


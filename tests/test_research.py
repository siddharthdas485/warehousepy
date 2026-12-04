"""Integration tests for research metrics, statistical analysis, and pipeline execution."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from research.metrics import cohens_d, confidence_interval_95, load_config, pairwise_significance_tests
from research.run_experiments import apply_quick_overrides, run_suite


def test_statistical_helpers() -> None:
    a = [10.0, 12.0, 11.0, 13.0, 14.0]
    b = [4.0, 5.0, 6.0, 4.5, 5.5]
    assert confidence_interval_95(a) > 0.0
    assert cohens_d(a, b) > 2.0

    df = pd.DataFrame(
        {
            "agent": ["Q-Learning"] * 5 + ["Random"] * 5,
            "raw_reward": a + b,
        }
    )
    tests_df = pairwise_significance_tests(df, metric="raw_reward", reference_agent="Q-Learning")
    assert len(tests_df) == 1
    assert bool(tests_df.iloc[0]["significant_0_05"]) is True
    assert float(tests_df.iloc[0]["mannwhitney_p_value"]) < 0.05


def test_quick_research_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "research" / "configs" / "experiment_config.yaml"
    config = apply_quick_overrides(load_config(cfg_path))

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    fig_dir = tmp_path / "figures"

    timings = run_suite(
        config=config,
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        figures_dir=fig_dir,
        run_analysis=True,
        run_visualization=True,
    )

    assert set(timings.keys()) == {
        "single_robot",
        "multi_robot",
        "obstacle_density",
        "training_analysis",
        "analysis",
        "visualization",
    }

    expected_raw = [
        "single_robot_results.csv",
        "multi_robot_results.csv",
        "obstacle_density_results.csv",
        "training_curves.csv",
        "hyperparameter_sensitivity.csv",
    ]
    for fname in expected_raw:
        fpath = raw_dir / fname
        assert fpath.exists(), f"Missing {fname}"
        assert len(pd.read_csv(fpath)) > 0

    expected_proc = [
        "single_robot_summary.csv",
        "statistical_tests.csv",
        "multi_robot_summary.csv",
        "obstacle_density_summary.csv",
        "training_summary.csv",
        "hyperparameter_summary.csv",
        "paper_tables.md",
    ]
    for fname in expected_proc:
        assert (proc_dir / fname).exists(), f"Missing {fname}"

    expected_figs = [
        "fig1_single_robot_comparison.png",
        "fig2_multi_robot_scaling.png",
        "fig3_obstacle_density.png",
        "fig4_training_convergence.png",
        "fig5_hyperparameter_sensitivity.png",
    ]
    for fname in expected_figs:
        fpath = fig_dir / fname
        assert fpath.exists(), f"Missing {fname}"
        assert fpath.stat().st_size > 1000


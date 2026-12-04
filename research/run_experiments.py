"""Main CLI runner for executing WarehousePy research experiments."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.analyze_results import analyze_all
from research.experiments import multi_robot, obstacle_density, single_robot, training_analysis
from research.metrics import load_config
from research.visualize_results import generate_all_figures

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "experiment_config.yaml"

AVAILABLE_EXPERIMENTS = (
    "single_robot",
    "multi_robot",
    "obstacle_density",
    "training_analysis",
)


def apply_quick_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return a reduced-scale copy of config for fast smoke tests."""
    cfg = copy.deepcopy(config)
    cfg.setdefault("qlearning", {})["training_episodes"] = 40
    cfg["qlearning"]["eval_interval"] = 10
    cfg["qlearning"]["eval_episodes"] = 3

    exps = cfg.setdefault("experiments", {})
    exps.setdefault("single_robot", {})["n_episodes"] = 4
    exps.setdefault("multi_robot", {})["n_episodes"] = 3
    exps["multi_robot"]["robot_counts"] = [1, 2]
    exps.setdefault("obstacle_density", {})["n_episodes"] = 3
    exps["obstacle_density"]["densities"] = [0.0, 0.15, 0.30]
    exps.setdefault("training_analysis", {})["n_seeds"] = 2
    exps["training_analysis"]["training_episodes"] = 40
    exps["training_analysis"]["eval_interval"] = 10
    exps["training_analysis"]["eval_episodes"] = 3
    exps["training_analysis"]["learning_rates"] = [0.1, 0.2]
    exps["training_analysis"]["gammas"] = [0.9, 0.95]
    exps["training_analysis"]["sensitivity_episodes"] = 25
    return cfg


def run_suite(
    config: Dict[str, Any],
    experiments: Optional[List[str]] = None,
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    run_analysis: bool = True,
    run_visualization: bool = True,
) -> Dict[str, float]:
    """Run selected experiments and optionally execute analysis and figure generation."""
    selected = experiments or list(AVAILABLE_EXPERIMENTS)
    timings: Dict[str, float] = {}

    raw_out = raw_dir or Path(config.get("paths", {}).get("raw_dir", "results/raw"))
    proc_out = processed_dir or Path(config.get("paths", {}).get("processed_dir", "results/processed"))
    fig_out = figures_dir or Path(config.get("paths", {}).get("figures_dir", "results/figures"))

    for exp_name in selected:
        t0 = time.perf_counter()
        if exp_name == "single_robot":
            df = single_robot.run(config, output_dir=raw_out)
            print(f"[single_robot] Completed {len(df)} episodes.")
        elif exp_name == "multi_robot":
            df = multi_robot.run(config, output_dir=raw_out)
            print(f"[multi_robot] Completed {len(df)} episodes.")
        elif exp_name == "obstacle_density":
            df = obstacle_density.run(config, output_dir=raw_out)
            print(f"[obstacle_density] Completed {len(df)} episodes.")
        elif exp_name == "training_analysis":
            curves_df, sens_df = training_analysis.run(config, output_dir=raw_out)
            print(
                f"[training_analysis] Completed {len(curves_df)} curve steps "
                f"and {len(sens_df)} sensitivity trials."
            )
        else:
            raise ValueError(f"Unknown experiment: {exp_name!r}")
        timings[exp_name] = time.perf_counter() - t0

    if run_analysis:
        t0 = time.perf_counter()
        analyze_all(raw_dir=raw_out, processed_dir=proc_out)
        timings["analysis"] = time.perf_counter() - t0
        print(f"[analysis] Saved processed tables to {proc_out}")

    if run_visualization:
        t0 = time.perf_counter()
        generate_all_figures(raw_dir=raw_out, figures_dir=fig_out)
        timings["visualization"] = time.perf_counter() - t0
        print(f"[visualization] Saved figures to {fig_out}")

    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WarehousePy research benchmarks.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to experiment_config.yaml",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(AVAILABLE_EXPERIMENTS),
        default=list(AVAILABLE_EXPERIMENTS),
        help="Subset of experiments to run",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast reduced-scale benchmark for verification",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip statistical post-processing",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip publication figure generation",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.quick:
        config = apply_quick_overrides(config)

    timings = run_suite(
        config=config,
        experiments=args.experiments,
        run_analysis=not args.skip_analysis,
        run_visualization=not args.skip_figures,
    )
    print("Run timings (seconds):")
    for stage, elapsed in timings.items():
        print(f"  - {stage}: {elapsed:.2f}s")


if __name__ == "__main__":
    main()


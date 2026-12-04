"""Interactive localhost dashboard for WarehousePy simulation and research results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import GreedyAgent, QLearningAgent, RandomAgent
from simulator.rewards import RewardConfig
from simulator.simulation import WarehouseSimulation

ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "results" / "raw"
PROCESSED_DIR = ROOT_DIR / "results" / "processed"
FIGURES_DIR = ROOT_DIR / "results" / "figures"

st.set_page_config(
    page_title="WarehousePy | Research & Simulation Dashboard",
    page_icon="🤖",
    layout="wide",
)


def _render_grid_figure(sim: WarehouseSimulation) -> go.Figure:
    """Render current WarehouseSimulation state as an interactive Plotly grid."""
    w, h = sim.grid.width, sim.grid.height
    fig = go.Figure()

    # Grid cell background
    z = [[0 for _ in range(w)] for _ in range(h)]
    for ox, oy in sim.grid.obstacles:
        z[oy][ox] = 1
    for dx, dy in sim.grid.delivery_zones:
        z[dy][dx] = 2

    fig.add_trace(
        go.Heatmap(
            z=z,
            colorscale=[
                [0.0, "#0F172A"],
                [0.45, "#0F172A"],
                [0.5, "#334155"],
                [0.9, "#334155"],
                [1.0, "#065F46"],
            ],
            showscale=False,
            xgap=2,
            ygap=2,
            hoverinfo="skip",
        )
    )

    # Delivery zones markers
    if sim.grid.delivery_zones:
        dz_x = [p[0] for p in sim.grid.delivery_zones]
        dz_y = [p[1] for p in sim.grid.delivery_zones]
        fig.add_trace(
            go.Scatter(
                x=dz_x,
                y=dz_y,
                mode="markers+text",
                text=["DROP" for _ in dz_x],
                textposition="middle center",
                textfont=dict(color="#A7F3D0", size=10),
                marker=dict(symbol="square", size=24, color="rgba(16, 185, 129, 0.25)", line=dict(color="#34D399", width=2)),
                name="Delivery Zone",
            )
        )

    # Remaining packages
    if sim.grid.packages:
        px_list = [p[0] for p in sim.grid.packages.values()]
        py_list = [p[1] for p in sim.grid.packages.values()]
        labels = [f"P{pid}" for pid in sim.grid.packages.keys()]
        fig.add_trace(
            go.Scatter(
                x=px_list,
                y=py_list,
                mode="markers+text",
                text=labels,
                textposition="top center",
                textfont=dict(color="#FDE68A", size=10),
                marker=dict(symbol="diamond", size=16, color="#F59E0B", line=dict(color="#FEF3C7", width=1.5)),
                name="Packages",
            )
        )

    # Robot trails and positions
    robot_palette = ["#38BDF8", "#A78BFA", "#F472B6", "#4ADE80"]
    for robot in sim.robots:
        color = robot_palette[robot.robot_id % len(robot_palette)]
        if len(robot.trail) > 1:
            fig.add_trace(
                go.Scatter(
                    x=[p[0] for p in robot.trail],
                    y=[p[1] for p in robot.trail],
                    mode="lines",
                    line=dict(color=color, width=2, dash="dot"),
                    opacity=0.6,
                    name=f"Robot {robot.robot_id} Trail",
                    showlegend=False,
                )
            )
        carrying_tag = f"R{robot.robot_id}*" if robot.is_carrying else f"R{robot.robot_id}"
        fig.add_trace(
            go.Scatter(
                x=[robot.pos[0]],
                y=[robot.pos[1]],
                mode="markers+text",
                text=[carrying_tag],
                textposition="middle center",
                textfont=dict(color="#0F172A", size=11, family="Arial Black"),
                marker=dict(
                    symbol="circle",
                    size=24,
                    color=color,
                    line=dict(color="#FACC15" if robot.is_carrying else "#FFFFFF", width=2.5),
                ),
                name=f"Robot {robot.robot_id}" + (" (carrying)" if robot.is_carrying else ""),
            )
        )

    fig.update_layout(
        height=480,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        xaxis=dict(range=[-0.5, w - 0.5], dtick=1, showgrid=False, zeroline=False, color="#94A3B8"),
        yaxis=dict(range=[h - 0.5, -0.5], dtick=1, showgrid=False, zeroline=False, color="#94A3B8", scaleanchor="x"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#E2E8F0")),
    )
    return fig


def _ensure_sim_state() -> None:
    if "sim" not in st.session_state:
        st.session_state.sim = WarehouseSimulation(width=10, height=10, n_robots=1, n_packages=5, obstacle_density=0.15, seed=42)
        st.session_state.agent_choice = "Greedy"
        st.session_state.agent_obj = GreedyAgent(mode="manhattan", seed=42)


def _init_simulation(width: int, height: int, n_robots: int, n_packages: int, density: float, seed: int, agent_name: str) -> None:
    sim = WarehouseSimulation(
        width=width,
        height=height,
        n_robots=n_robots,
        n_packages=n_packages,
        obstacle_density=density,
        max_steps=200,
        reward_config=RewardConfig(),
        seed=seed,
        include_wait_action=(n_robots > 1),
    )
    if agent_name == "Random":
        agent = RandomAgent(seed=seed)
    elif agent_name == "Greedy":
        agent = GreedyAgent(mode="manhattan", seed=seed)
    else:
        agent = QLearningAgent(alpha=0.05, gamma=0.90, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.99, include_wait_action=(n_robots > 1), seed=seed)
        agent.train(
            sim_factory=lambda s: WarehouseSimulation(
                width=width,
                height=height,
                n_robots=n_robots,
                n_packages=n_packages,
                obstacle_density=density,
                max_steps=200,
                seed=s,
                include_wait_action=(n_robots > 1),
            ),
            n_episodes=150,
            eval_interval=0,
            base_seed=seed + 1000,
        )
    st.session_state.sim = sim
    st.session_state.agent_choice = agent_name
    st.session_state.agent_obj = agent


def main() -> None:
    _ensure_sim_state()
    st.title("WarehousePy — Autonomous Warehouse Simulator & Research Suite")
    st.caption("Single- & Multi-Robot Grid Navigation | Random, Greedy, and Tabular Q-Learning | Empirical Research Results")

    tab_sim, tab_results, tab_figures = st.tabs(
        ["Interactive Simulator", "Research Tables & Statistics", "Publication Figures"]
    )

    with tab_sim:
        with st.sidebar:
            st.header("Simulation Controls")
            agent_name = st.selectbox("Agent Policy", ["Greedy", "Q-Learning", "Random"], index=0)
            width = st.slider("Grid Width", 6, 16, 10)
            height = st.slider("Grid Height", 6, 16, 10)
            n_robots = st.slider("Robots", 1, 4, 1)
            n_packages = st.slider("Packages", 1, 10, 5)
            density = st.slider("Obstacle Density", 0.0, 0.35, 0.15, step=0.05)
            seed = st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1)

            if st.button("Initialize / Reset Environment", use_container_width=True, type="primary"):
                with st.spinner("Initializing simulation..."):
                    _init_simulation(width, height, n_robots, n_packages, density, int(seed), agent_name)

        sim: WarehouseSimulation = st.session_state.sim
        agent = st.session_state.agent_obj

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Active Policy", st.session_state.agent_choice)
        c2.metric("Step", f"{sim.step_count} / {sim.max_steps}")
        c3.metric("Delivered", f"{sim.delivered_count} / {sim.total_packages}")
        c4.metric("Collisions", f"{sim.total_collisions}")
        c5.metric("Raw Reward", f"{sim.raw_reward:.2f}")

        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("Step 1x", disabled=sim.is_done(), use_container_width=True):
            actions = [agent.select_action(sim, robot_id=i) for i in range(sim.n_robots)]
            sim.step(actions)
            st.rerun()
        if b2.button("Run Episode", disabled=sim.is_done(), use_container_width=True):
            sim.run_episode(agent)
            st.rerun()

        st.plotly_chart(_render_grid_figure(sim), use_container_width=True)

        robot_rows: List[Dict[str, object]] = [
            {
                "Robot ID": r.robot_id,
                "Position": str(r.pos),
                "Carrying": f"P{r.carrying_package_id}" if r.is_carrying else "Empty",
                "Deliveries": r.deliveries,
                "Collisions": r.collisions,
                "Raw Reward": round(r.raw_reward, 2),
            }
            for r in sim.robots
        ]
        st.dataframe(pd.DataFrame(robot_rows), use_container_width=True, hide_index=True)

    with tab_results:
        st.subheader("Processed Statistical Tables (`results/processed/paper_tables.md`)")
        tables_md = PROCESSED_DIR / "paper_tables.md"
        if tables_md.exists():
            st.markdown(tables_md.read_text(encoding="utf-8"))
        else:
            st.warning("No processed tables found yet. Run `python -m research.run_experiments`.")

        tests_csv = PROCESSED_DIR / "statistical_tests.csv"
        if tests_csv.exists():
            st.subheader("Pairwise Hypothesis Tests (Q-Learning vs. Baselines)")
            st.dataframe(pd.read_csv(tests_csv), use_container_width=True, hide_index=True)

    with tab_figures:
        st.subheader("Publication-Ready Figures (`results/figures/`)")
        figure_files = sorted(FIGURES_DIR.glob("*.png"))
        if not figure_files:
            st.warning("No figures found yet. Run `python -m research.visualize_results`.")
        else:
            for fig_path in figure_files:
                st.markdown(f"#### `{fig_path.name}`")
                st.image(str(fig_path), use_container_width=True)


if __name__ == "__main__":
    main()

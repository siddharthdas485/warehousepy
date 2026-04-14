"""
WarehouseAI — Robot Navigation Simulator
==========================================
A polished Streamlit dashboard for a grid-based AI warehouse robot simulator.
"""

import time
import random
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulator.grid import Direction, WarehouseGrid
from simulator.rewards import Rewards
from simulator.robot import StepLog
from simulator.simulation import Simulation, SimulationResult
from agents import RandomAgent, GreedyAgent, QLearningAgent

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG & CUSTOM CSS
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="WarehouseAI — Multi-Agent Simulator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* ── Global Dark Theme ── */
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    h1, h2, h3 { color: #f0f6fc !important; }
    
    .grid-container {
        background: #161b22; border: 2px solid #00ff88;
        border-radius: 16px; padding: 24px; text-align: center;
        font-size: 1.5rem; line-height: 1.8; letter-spacing: 4px;
        box-shadow: 0 0 30px rgba(0, 255, 136, 0.08); margin: 8px 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_session_state() -> None:
    defaults = {
        "grid": None,
        "simulation": None,
        "result": None,
        "running": False,
        "action_log": [],
        "reward_history": [],
        "current_step": 0,
        "comparison_runs": [],
        "grid_seed": random.randint(0, 99999),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

def create_grid(size: int, num_obstacles: int, num_robots: int, num_packages: int, seed: Optional[int] = None) -> WarehouseGrid:
    grid = WarehouseGrid(size=size, num_obstacles=num_obstacles, num_robots=num_robots, num_packages=num_packages)
    grid.randomize(seed=seed)
    return grid

def get_agent(algorithm: str) -> Any:
    agents = {"Random Agent": RandomAgent, "Greedy (BFS)": GreedyAgent, "Q-Learning Agent": QLearningAgent}
    return agents[algorithm]()

def get_speed_delay(speed: str) -> float:
    return {"Slow": 0.5, "Medium": 0.2, "Fast": 0.05}[speed]

def render_grid(grid: WarehouseGrid, sim=None) -> str:
    # Build emoji string
    if sim:
        grid_str = sim.get_current_grid_string()
    else:
        grid_str = grid.to_emoji_string()
    return f'<div class="grid-container"><pre style="margin:0;line-height:1.6;">{grid_str}</pre></div>'


def main() -> None:
    st.title("🤖 WarehouseAI — Multi-Agent Simulator")

    with st.sidebar:
        st.markdown("## ⚙️ Control Panel")
        grid_size = st.slider("📐 Grid Size", min_value=5, max_value=20, value=12, step=1)
        num_obstacles = st.slider("🧱 Obstacles", min_value=0, max_value=grid_size*2, value=10, step=1)
        num_robots = st.slider("🤖 Robots", min_value=1, max_value=10, value=4, step=1)
        num_packages = st.slider("📦 Packages", min_value=1, max_value=20, value=4, step=1)
        max_steps = st.slider("🔢 Max Steps", min_value=20, max_value=500, value=150, step=10)
        algorithm = st.selectbox("🧠 Algorithm", ["Random Agent", "Greedy (BFS)", "Q-Learning Agent"], index=1)
        speed = st.select_slider("⚡ Animation Speed", ["Slow", "Medium", "Fast"], value="Medium")
        run_btn = st.button("▶️ Run", type="primary", use_container_width=True)
        reset_btn = st.button("🔄 Reset", use_container_width=True)
        randomize_btn = st.button("🎲 Randomize Layout", use_container_width=True)

    if randomize_btn:
        st.session_state.grid_seed = random.randint(0, 99999)
        st.session_state.result = None

    if reset_btn:
        st.session_state.result = None
        st.session_state.running = False

    grid = create_grid(grid_size, num_obstacles, num_robots, num_packages, seed=st.session_state.grid_seed)

    grid_col, metrics_col = st.columns([3, 1])

    with grid_col:
        grid_placeholder = st.empty()
    with metrics_col:
        status_placeholder = st.empty()
        metrics_placeholder = st.empty()

    if not run_btn:
        grid_placeholder.markdown(render_grid(grid), unsafe_allow_html=True)
        status_placeholder.markdown("### Ready")

    if run_btn:
        agent = get_agent(algorithm)
        rewards = Rewards.default()
        
        if algorithm == "Q-Learning Agent":
            with st.spinner("Training..."):
                agent.train(lambda: create_grid(grid_size, num_obstacles, num_robots, num_packages), rewards, num_episodes=200)
                agent.reset()
                
        sim = Simulation(grid, rewards, max_steps, algorithm)
        delay = get_speed_delay(speed)

        while not sim.is_finished:
            directions = []
            for robot in sim.robots:
                directions.append(agent.decide(sim._get_agent_state(robot)))
            sim.step(directions)
            
            grid_placeholder.markdown(render_grid(grid, sim), unsafe_allow_html=True)
            
            with metrics_placeholder.container():
                st.metric("Global Steps", sim.global_step)
                st.metric("Total Reward", sum(r.total_reward for r in sim.robots))
                
            status_placeholder.markdown(f"### Running... ({len(sim.grid.package_positions)} pkgs left)")
            time.sleep(delay)

        st.session_state.result = sim.get_result()
        if sim.is_success:
            status_placeholder.markdown("### 🎉 Delivered!")
        else:
            status_placeholder.markdown("### ⚠️ Max Steps Reached")

    if st.session_state.result:
        st.success(st.session_state.result.message)

if __name__ == "__main__":
    main()

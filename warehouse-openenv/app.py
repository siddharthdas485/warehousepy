from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

from simulator import AgentType, MetricsTracker, WarehouseEnvironment, WarehouseRenderer, create_agent


APP_TITLE = "Smart Warehouse Simulator"
APP_SUBTITLE = "AI-powered warehouse operations dashboard — simulation, telemetry, and strategy analytics."


def _inject_css() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Orbitron:wght@500;700;800&display=swap');

          :root {
            --bg: #070B1A;
            --bg2: #0C1430;
            --panel: rgba(12, 20, 46, 0.90);
            --panel2: rgba(16, 30, 63, 0.72);
            --border: rgba(110, 231, 255, 0.20);
            --text: rgba(237,245,255,0.95);
            --muted: rgba(176,196,230,0.72);
            --accent: #6EE7FF;
            --accent2: #9D7BFF;
            --good: #55F2A1;
            --warn: #FFD166;
            --bad: #FF5C7A;
            --shadow: 0 22px 70px rgba(0,0,0,0.52);
            --glow: 0 0 0 1px rgba(110,231,255,0.12), 0 0 36px rgba(110,231,255,0.16);
          }

          .stApp {
            font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
            background:
                        radial-gradient(1200px 720px at 15% -15%, rgba(110,231,255,0.22), transparent 60%),
                        radial-gradient(1000px 600px at 92% 8%, rgba(157,123,255,0.19), transparent 60%),
                        radial-gradient(900px 500px at 70% 95%, rgba(85,242,161,0.12), transparent 62%),
                        var(--bg);
            color: var(--text);
          }

          /* Sidebar */
          section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(10,18,40,0.98), rgba(8,12,28,0.98));
            border-right: 1px solid rgba(110,231,255,0.18);
            box-shadow: inset -1px 0 0 rgba(157,123,255,0.12);
          }
          section[data-testid="stSidebar"] .stMarkdown, section[data-testid="stSidebar"] label {
            color: var(--text) !important;
          }

          .block-container { padding-top: 1.1rem; padding-bottom: 2.4rem; max-width: 1400px; }
          h2, h3 {
            letter-spacing: 0.03em;
          }
          h2 {
            font-family: 'Orbitron', 'Inter', sans-serif;
            font-weight: 700 !important;
          }

          /* Card system */
          .card {
            position: relative;
            background: linear-gradient(160deg, rgba(18,32,70,0.92), rgba(10,18,42,0.78));
            border: 1px solid rgba(110,231,255,0.16);
            box-shadow: var(--shadow);
            border-radius: 16px;
            padding: 13px 14px 12px 14px;
            backdrop-filter: blur(6px);
          }
          .card::before {
            content: "";
            position: absolute;
            left: 10px;
            right: 10px;
            top: 0;
            height: 1px;
            background: linear-gradient(90deg, rgba(110,231,255,0), rgba(110,231,255,0.8), rgba(157,123,255,0.5), rgba(110,231,255,0));
          }
          .card .kicker {
            color: var(--muted);
            font-size: 11px;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            font-weight: 600;
          }
          .card .value {
            font-size: 26px;
            font-weight: 800;
            margin-top: 6px;
            font-family: 'Orbitron', 'Inter', sans-serif;
          }
          .card .sub { color: var(--muted); margin-top: 4px; font-size: 12.5px; }

          .pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 10px;
            border-radius: 999px;
            border: 1px solid rgba(110,231,255,0.24);
            background: linear-gradient(180deg, rgba(24,40,82,0.70), rgba(15,25,54,0.62));
            color: var(--text);
            font-size: 12px;
            box-shadow: var(--glow);
          }
          .dot { width: 10px; height: 10px; border-radius: 999px; display: inline-block; }

          /* Buttons */
          div.stButton > button {
            border-radius: 12px !important;
            border: 1px solid rgba(110,231,255,0.30) !important;
            background: linear-gradient(90deg, rgba(30,69,122,0.88), rgba(72,56,138,0.90)) !important;
            color: var(--text) !important;
            padding: 0.56rem 0.90rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.01em;
            box-shadow: 0 8px 24px rgba(8,14,34,0.52), 0 0 18px rgba(110,231,255,0.2);
          }
          div.stButton > button:hover {
            border-color: rgba(110,231,255,0.72) !important;
            box-shadow: 0 10px 28px rgba(8,14,34,0.58), 0 0 22px rgba(110,231,255,0.30);
            transform: translateY(-1px);
          }

          .stSelectbox > div > div,
          .stNumberInput input,
          .stTextInput input,
          .stSlider [data-baseweb="slider"],
          [data-testid="stSidebar"] .stCheckbox > label {
            color: var(--text) !important;
          }

          [data-testid="stSidebar"] [data-baseweb="select"] > div,
          [data-testid="stSidebar"] .stNumberInput input {
            background: rgba(16,30,63,0.68) !important;
            border: 1px solid rgba(110,231,255,0.22) !important;
            border-radius: 10px !important;
          }

          .status-banner {
            border-radius: 16px;
            border: 1px solid rgba(110,231,255,0.20);
            background: linear-gradient(90deg, rgba(18,32,70,0.86), rgba(20,14,58,0.82));
            box-shadow: var(--shadow);
            padding: 12px 14px;
          }

          .stDataFrame {
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(110,231,255,0.18);
          }

          [data-testid="stNotificationContentInfo"] {
            background: rgba(10,18,42,0.88);
            border: 1px solid rgba(110,231,255,0.22);
          }

          .section-title {
            font-family: 'Orbitron', 'Inter', sans-serif;
            font-weight: 700;
            letter-spacing: 0.08em;
            font-size: 0.95rem;
            color: rgba(225,236,255,0.92);
            margin-bottom: 8px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _card(kicker: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="card">
          <div class="kicker">{kicker}</div>
          <div class="value">{value}</div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _legend() -> None:
    st.markdown(
        """
        <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:8px;">
          <span class="pill"><span class="dot" style="background:#6EE7FF"></span>Robot</span>
          <span class="pill"><span class="dot" style="background:#A6FF96"></span>Package</span>
          <span class="pill"><span class="dot" style="background:#FFD166"></span>Delivery zone</span>
          <span class="pill"><span class="dot" style="background:#FF5C7A"></span>Obstacle</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_figure(fig, title: str, color: str = "#6EE7FF", height: int = 320) -> None:
    fig.update_traces(line=dict(color=color, width=3), marker=dict(size=7, color=color))
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=56, b=8),
        paper_bgcolor="rgba(10,18,42,0.78)",
        plot_bgcolor="rgba(13,24,54,0.88)",
        font=dict(color="rgba(235,244,255,0.92)", family="Inter, ui-sans-serif, system-ui"),
        title_font=dict(size=15, family="Orbitron, Inter, sans-serif"),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(110,231,255,0.12)",
            zeroline=False,
            title=None,
            tickfont=dict(color="rgba(190,210,236,0.80)"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(110,231,255,0.12)",
            zeroline=False,
            title=None,
            tickfont=dict(color="rgba(190,210,236,0.80)"),
        ),
    )


def _default_config() -> Dict[str, Any]:
    return {
        "width": 12,
        "height": 10,
        "n_obstacles": 18,
        "n_packages": 6,
        "max_steps": 220,
        "speed": 0.08,
        "show_trail": True,
        "auto_run": False,
        "agent_type": AgentType.SMART_RULE.value,
        "seed": 7,
    }


def _ensure_state() -> None:
    if "config" not in st.session_state:
        st.session_state.config = _default_config()
    if "env" not in st.session_state:
        st.session_state.env = None
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "metrics" not in st.session_state:
        st.session_state.metrics = None
    if "renderer" not in st.session_state:
        st.session_state.renderer = WarehouseRenderer()
    if "leaderboard" not in st.session_state:
        st.session_state.leaderboard = []  # list[dict]


def _make_env_and_agent(cfg: Dict[str, Any]) -> Tuple[WarehouseEnvironment, Any, MetricsTracker]:
    env = WarehouseEnvironment(
        width=cfg["width"],
        height=cfg["height"],
        n_obstacles=cfg["n_obstacles"],
        n_packages=cfg["n_packages"],
        max_steps=cfg["max_steps"],
        seed=cfg["seed"],
    )
    atype = AgentType(cfg["agent_type"])
    agent = create_agent(atype, seed=cfg["seed"])
    metrics = MetricsTracker(total_packages=env.n_packages, agent_name=agent.name)
    return env, agent, metrics


def _step_once() -> None:
    env: WarehouseEnvironment = st.session_state.env
    agent = st.session_state.agent
    metrics: MetricsTracker = st.session_state.metrics

    if env is None or agent is None or metrics is None:
        st.warning("Initialize the warehouse first.")
        return

    if env.is_done():
        return

    action = agent.select_action(env)
    outcome = env.step(action)
    metrics.log(outcome)

    # persist a run entry when the episode ends
    if outcome.done:
        _record_leaderboard_entry()


def _record_leaderboard_entry() -> None:
    env: WarehouseEnvironment = st.session_state.env
    metrics: MetricsTracker = st.session_state.metrics
    if env is None or metrics is None:
        return

    summary = metrics.summary(
        steps=env.step_count,
        delivered=env.delivered_count(),
        collisions=env.collision_count,
        total_reward=env.total_reward,
    )
    st.session_state.leaderboard = (st.session_state.leaderboard or []) + [summary]
    # keep top entries by efficiency score
    st.session_state.leaderboard = sorted(
        st.session_state.leaderboard,
        key=lambda r: (r["efficiency_score"], r["total_reward"]),
        reverse=True,
    )[:8]


def _run_full_simulation() -> None:
    env: WarehouseEnvironment = st.session_state.env
    if env is None:
        st.warning("Initialize the warehouse first.")
        return

    progress = st.progress(0, text="Running simulation…")
    max_steps = max(1, env.max_steps)
    while not env.is_done():
        _step_once()
        progress.progress(min(1.0, env.step_count / max_steps))
        # a tiny sleep keeps UI responsive in some environments
        time.sleep(0.005)
    progress.empty()


def _reset_episode(keep_layout: bool = True) -> None:
    env: WarehouseEnvironment = st.session_state.env
    if env is None:
        return
    env.reset(generate_new_layout=not keep_layout)
    st.session_state.metrics = MetricsTracker(total_packages=env.n_packages, agent_name=st.session_state.agent.name)


def _sidebar_controls() -> None:
    cfg = st.session_state.config

    st.sidebar.markdown("## WAREHOUSE AI")
    st.sidebar.caption("Control Center • Layout • Agent • Execution")

    cfg["width"] = st.sidebar.slider("Grid width", 6, 24, int(cfg["width"]))
    cfg["height"] = st.sidebar.slider("Grid height", 6, 20, int(cfg["height"]))

    max_cells = cfg["width"] * cfg["height"]
    cfg["n_packages"] = st.sidebar.slider("Packages", 1, min(30, max(2, max_cells // 6)), int(cfg["n_packages"]))
    cfg["n_obstacles"] = st.sidebar.slider("Obstacles", 0, min(80, max(0, max_cells - cfg["n_packages"] - 2)), int(cfg["n_obstacles"]))
    cfg["max_steps"] = st.sidebar.slider("Max steps", 40, 1200, int(cfg["max_steps"]))

    cfg["speed"] = st.sidebar.slider("Simulation speed (seconds/step)", 0.00, 0.40, float(cfg["speed"]), 0.01)
    cfg["auto_run"] = st.sidebar.checkbox("Auto-run", value=bool(cfg["auto_run"]))
    cfg["show_trail"] = st.sidebar.checkbox("Show path trail", value=bool(cfg["show_trail"]))

    cfg["agent_type"] = st.sidebar.selectbox(
        "Agent type",
        options=[t.value for t in AgentType],
        index=[t.value for t in AgentType].index(cfg["agent_type"]),
    )
    cfg["seed"] = st.sidebar.number_input("Layout seed", min_value=0, max_value=10_000_000, value=int(cfg["seed"]), step=1)

    st.sidebar.divider()

    c1, c2 = st.sidebar.columns(2)
    with c1:
        if st.button("Initialize Warehouse", use_container_width=True):
            env, agent, metrics = _make_env_and_agent(cfg)
            st.session_state.env = env
            st.session_state.agent = agent
            st.session_state.metrics = metrics
            st.rerun()
    with c2:
        if st.button("Generate New Layout", use_container_width=True):
            cfg["seed"] = int(time.time()) % 10_000_000
            env, agent, metrics = _make_env_and_agent(cfg)
            st.session_state.env = env
            st.session_state.agent = agent
            st.session_state.metrics = metrics
            st.rerun()

    c3, c4 = st.sidebar.columns(2)
    with c3:
        if st.button("Step Once", use_container_width=True):
            _step_once()
            st.rerun()
    with c4:
        if st.button("Run Full Simulation", use_container_width=True):
            _run_full_simulation()
            st.rerun()

    c5, c6 = st.sidebar.columns(2)
    with c5:
        if st.button("Reset", use_container_width=True):
            _reset_episode(keep_layout=True)
            st.rerun()
    with c6:
        if st.button("Reset + New Layout", use_container_width=True):
            _reset_episode(keep_layout=False)
            st.rerun()

    st.session_state.config = cfg


def _top_header() -> None:
    left, right = st.columns([0.75, 0.25], vertical_alignment="center")
    with left:
        st.markdown("## WAREHOUSE AI | Neural Simulator")
        st.caption("Autonomous operations cockpit with real-time telemetry and strategic execution analytics.")
    with right:
        st.markdown(
            """
            <div class="status-banner" style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
              <span style="font-size:11px; color:rgba(189,211,239,0.8); letter-spacing:0.11em; text-transform:uppercase;">Status</span>
              <span class="pill"><span class="dot" style="background:#55F2A1"></span>Connected - API Online</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _metric_cards() -> None:
    env: Optional[WarehouseEnvironment] = st.session_state.env
    agent = st.session_state.agent

    if env is None:
        top = st.columns(3)
        bottom = st.columns(3)
        with top[0]:
            _card("Total Steps", "—", "Initialize to begin")
        with top[1]:
            _card("Packages Delivered", "—")
        with top[2]:
            _card("Total Reward", "—")
        with bottom[0]:
            _card("Robot Status", "—")
        with bottom[1]:
            _card("Remaining Packages", "—")
        with bottom[2]:
            _card("Collision Count", "—")
        return

    robot_status = "Carrying" if env.carrying() else "Searching"
    if env.is_done():
        robot_status = "Completed" if env.remaining_packages() == 0 else "Stopped"

    top = st.columns(3)
    bottom = st.columns(3)
    with top[0]:
        _card("Total Steps", f"{env.step_count}", f"Max: {env.max_steps}")
    with top[1]:
        _card("Packages Delivered", f"{env.delivered_count()}", f"Total: {env.n_packages}")
    with top[2]:
        _card("Total Reward", f"{env.total_reward:,.2f}", f"Agent: {agent.name if agent else '—'}")
    with bottom[0]:
        _card("Robot Status", robot_status, f"Last: {env.last_action} · {env.last_event}")
    with bottom[1]:
        _card("Remaining Packages", f"{env.remaining_packages()}", "Goal: 0 remaining")
    with bottom[2]:
        _card("Collision Count", f"{env.collision_count}", "Avoid obstacles")


def _live_status_panel() -> None:
    env: Optional[WarehouseEnvironment] = st.session_state.env
    metrics: Optional[MetricsTracker] = st.session_state.metrics
    if env is None or metrics is None:
        st.info("Use the sidebar to initialize the warehouse.")
        return

    completion = 100.0 * (env.delivered_count() / max(1, env.n_packages))
    target = env.current_target()
    st.markdown("### Live Status")
    c1, c2, c3 = st.columns([0.33, 0.33, 0.34])
    with c1:
        _card("Robot Position", f"({env.robot_pos[0]}, {env.robot_pos[1]})", f"Carrying: {'Yes' if env.carrying() else 'No'}")
    with c2:
        _card("Current Target", "Delivery" if env.carrying() else "Package", f"{target if target is not None else '—'}")
    with c3:
        _card("Simulation State", "Done" if env.is_done() else "Running", f"Completion: {completion:.1f}%")


def _analytics() -> None:
    env: Optional[WarehouseEnvironment] = st.session_state.env
    metrics: Optional[MetricsTracker] = st.session_state.metrics
    if env is None or metrics is None:
        return

    df = metrics.to_dataframe()
    if df.empty:
        st.markdown("### Analytics")
        st.caption("Analytics will appear after at least one step.")
        return

    st.markdown('<div class="section-title">ANALYTICS DASHBOARD</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(df, x="step", y="total_reward")
        _style_figure(fig, title="Total Reward Trajectory", color="#6EE7FF", height=320)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.line(df, x="step", y="deliveries_cum", line_shape="hv")
        _style_figure(fig, title="Delivery Progress", color="#FF78B7", height=320)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4, c5 = st.columns(3)
    with c3:
        fig = px.line(df, x="step", y="collision_count")
        _style_figure(fig, title="Collision Trend", color="#FF5C7A", height=280)
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        fig = px.line(df, x="step", y="remaining_packages")
        _style_figure(fig, title="Remaining Packages", color="#55F2A1", height=280)
        st.plotly_chart(fig, use_container_width=True)
    with c5:
        # efficiency score snapshot at the end / current
        score = float(
            metrics.summary(
                steps=env.step_count,
                delivered=env.delivered_count(),
                collisions=env.collision_count,
                total_reward=env.total_reward,
            )["efficiency_score"]
        )
        fig = px.bar(pd.DataFrame([{"metric": "Efficiency Score", "value": score}]), x="metric", y="value")
        fig.update_traces(marker=dict(color="#9D7BFF", line=dict(color="#D0C6FF", width=1.2)))
        fig.update_layout(
            title="Efficiency Score",
            height=280,
            margin=dict(l=10, r=10, t=56, b=8),
            paper_bgcolor="rgba(10,18,42,0.78)",
            plot_bgcolor="rgba(13,24,54,0.88)",
            font=dict(color="rgba(235,244,255,0.92)", family="Inter, ui-sans-serif, system-ui"),
            title_font=dict(size=15, family="Orbitron, Inter, sans-serif"),
            xaxis=dict(showgrid=False, zeroline=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="rgba(110,231,255,0.12)", zeroline=False, title=None),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">ACTION LOG</div>', unsafe_allow_html=True)
    show_n = st.slider("Rows", 10, 250, 50)
    cols = ["step", "action", "reward", "total_reward", "delivered_packages", "remaining_packages", "collision_count", "event"]
    st.dataframe(df[cols].tail(show_n), use_container_width=True, hide_index=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download metrics as CSV", data=csv, file_name="warehouse_metrics.csv", mime="text/csv")


def _end_summary_panel() -> None:
    env: Optional[WarehouseEnvironment] = st.session_state.env
    metrics: Optional[MetricsTracker] = st.session_state.metrics
    if env is None or metrics is None or not env.is_done():
        return

    summary = metrics.summary(
        steps=env.step_count,
        delivered=env.delivered_count(),
        collisions=env.collision_count,
        total_reward=env.total_reward,
    )

    st.markdown("### Summary (End of Run)")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _card("Total steps", str(summary["steps"]))
    with c2:
        _card("Total reward", f"{summary['total_reward']:.2f}")
    with c3:
        _card("Delivered", f"{summary['delivered']}/{summary['total_packages']}")
    with c4:
        _card("Collisions", str(summary["collisions"]))
    with c5:
        _card("Efficiency score", f"{summary['efficiency_score']:.1f}")

    st.markdown(
        f"""
        <div class="card" style="margin-top:10px;">
          <div class="kicker">AI Performance Insight</div>
          <div style="font-size:15px; margin-top:6px; color: rgba(255,255,255,0.86);">
            {summary["ai_message"]}
          </div>
          <div class="sub" style="margin-top:10px;">Completion: {summary["completion_pct"]:.1f}% · Agent: {summary["agent"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _about_sections() -> None:
    with st.expander("About this simulator", expanded=False):
        st.markdown(
            """
            This simulator mimics a simplified warehouse operations environment:
            a robot navigates a grid, picks packages, avoids obstacles, and delivers to a drop zone.

            It’s designed as a clean foundation for adding:
            reinforcement learning, multiple robots, task scheduling, battery dynamics, and heatmaps.
            """
        )
    with st.expander("How it works", expanded=False):
        st.markdown(
            """
            - The **environment** enforces valid movement, collisions, pickup, delivery, rewards, and end conditions.
            - The **agent** selects an action each step (Random, Greedy, or Smart Rule-Based shortest-path planning).
            - The **metrics tracker** logs telemetry per step and powers analytics charts and exports.
            - The **renderer** builds a Plotly “warehouse map” with a premium dark theme.
            """
        )


def _leaderboard() -> None:
    rows = st.session_state.leaderboard or []
    if not rows:
        return
    st.markdown('<div class="section-title">MINI LEADERBOARD | BEST RUNS</div>', unsafe_allow_html=True)
    df = pd.DataFrame(rows)[
        ["agent", "efficiency_score", "total_reward", "steps", "delivered", "total_packages", "collisions", "completion_pct"]
    ].copy()
    df.rename(columns={"completion_pct": "completion_%"}, inplace=True)
    st.dataframe(df, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")
    _ensure_state()
    _inject_css()

    _sidebar_controls()

    _top_header()
    _metric_cards()

    st.markdown('<div class="section-title">GRID TOPOLOGY MAP</div>', unsafe_allow_html=True)
    _legend()

    env: Optional[WarehouseEnvironment] = st.session_state.env
    if env is None:
        st.info("Initialize a warehouse layout from the sidebar to start the simulation.")
        _about_sections()
        return

    fig = st.session_state.renderer.figure(
        env,
        show_trail=bool(st.session_state.config["show_trail"]),
        height_px=540,
    )
    st.plotly_chart(fig, use_container_width=True)

    _live_status_panel()
    _end_summary_panel()
    _leaderboard()
    _analytics()
    _about_sections()

    # Auto-run: one step per app rerun (smooth + session-safe)
    if bool(st.session_state.config["auto_run"]) and (not env.is_done()):
        _step_once()
        time.sleep(float(st.session_state.config["speed"]))
        st.rerun()


if __name__ == "__main__":
    main()


# Smart Warehouse Simulator (Streamlit)

A production-quality, hackathon-ready **Smart Warehouse Simulator** dashboard built with **Python + Streamlit**.  
It simulates an autonomous warehouse robot that navigates a grid, **avoids obstacles**, **picks packages**, and **delivers** them to delivery zones while tracking real-time analytics.

## Features

- Premium dark-mode dashboard UI (SaaS-style)
- Grid-based warehouse simulation with:
  - Robot movement (up/down/left/right)
  - Obstacles (collision penalties)
  - Packages (pickup + delivery rewards)
  - Delivery zones
- Multiple agent strategies:
  - Random Agent
  - Greedy Agent (nearest target)
  - Smart Rule-Based Agent (shortest-path planning)
- Real-time visualization with Plotly
- Analytics:
  - Reward over time
  - Deliveries over time
  - Collision trend
  - Remaining packages
  - Efficiency score
- Live status panel (position, carrying state, target, completion)
- End-of-run summary + AI-style performance message
- Step-by-step action table
- Download metrics as CSV
- Lightweight “mini leaderboard” across completed runs

## Folder Structure

```
warehouse-openenv/
├── app.py
├── requirements.txt
├── README.md
├── simulator/
│   ├── __init__.py
│   ├── environment.py
│   ├── agent.py
│   ├── renderer.py
│   ├── metrics.py
│   └── utils.py
└── assets/
```

## Installation

Create a virtual environment (recommended) and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

From the `warehouse-openenv/` folder:

```bash
streamlit run app.py
```

## Startup-Grade Frontend (React + Tailwind)

A new premium frontend has been scaffolded in `frontend/` and connects to a FastAPI bridge (`api_server.py`) with endpoints:

- `POST /initialize`
- `POST /step`
- `POST /reset`
- `POST /run_full`
- `GET /status`

Run backend API:

```bash
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Run frontend (after installing Node.js 18+):

```bash
cd frontend
npm install
npm run dev
```

Frontend defaults to `http://localhost:5173` and API defaults to `http://localhost:8000`.

## How It Works (High Level)

- `simulator.environment.WarehouseEnvironment` holds the grid layout, robot state, packages, rewards, and step transitions.
- `simulator.agent.*` classes choose actions given the environment state.
- `simulator.renderer` produces a modern Plotly-based grid visualization (robot, obstacles, packages, delivery zone, optional trail).
- `simulator.metrics.MetricsTracker` records per-step telemetry and creates analytics-friendly DataFrames.
- `app.py` orchestrates UI + session state + stepping / autorun + charts.

## Future Improvements

Designed for extensibility:

- Reinforcement Learning agent plug-in (DQN/PPO)
- Multiple robots + coordination
- Task scheduling and prioritization
- Battery/charging dynamics
- Heatmaps for traffic and congestion
- Real warehouse import/export formats


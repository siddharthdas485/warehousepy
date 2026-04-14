# 🤖 WarehouseAI — Robot Navigation Simulator

A **hackathon-winning** AI warehouse robot simulator where intelligent agents navigate a 2D grid to pick up and deliver packages. Features a stunning Streamlit dashboard, REST API, and standalone web frontend.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **3 AI Agents** | Random, Greedy (BFS), and Q-Learning with trainable Q-table |
| **Animated Grid** | Real-time emoji grid visualization with path trailing |
| **Live Metrics** | Step-by-step reward tracking, delta indicators, status badges |
| **Reward Chart** | Dynamic Plotly/Canvas line chart of cumulative rewards |
| **Action Log** | Color-coded step log with full action history |
| **Performance Comparison** | Side-by-side bar chart comparing algorithm runs |
| **CSV Export** | Download complete action logs for analysis |
| **REST API** | FastAPI backend with interactive Swagger docs |
| **Docker Ready** | Multi-service Docker Compose setup |
| **Full Test Suite** | 40+ pytest tests across all components |

---

## 🏗️ Architecture

```
warehouse/
├── app.py                    # 🖥️  Streamlit dashboard
├── simulator/                # ⚙️  Core simulation engine
│   ├── grid.py               #     2D grid with obstacles
│   ├── robot.py              #     Robot with movement & rewards
│   ├── rewards.py            #     Reward/penalty system
│   └── simulation.py         #     Orchestrator
├── agents/                   # 🧠 AI agents
│   ├── base_agent.py         #     Abstract base
│   ├── random_agent.py       #     Random baseline
│   ├── greedy_agent.py       #     BFS pathfinding
│   └── qlearning_agent.py    #     Reinforcement learning
├── api/                      # 🌐 FastAPI REST API
│   ├── main.py               #     App entry point
│   ├── routes.py             #     API endpoints
│   └── models.py             #     Pydantic schemas
├── frontend/                 # 🎨 Static web frontend
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/                    # 🧪 Test suite
│   ├── test_grid.py
│   ├── test_agents.py
│   ├── test_simulation.py
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/warehouse-ai.git
cd warehouse-ai

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Run the FastAPI Backend

```bash
uvicorn api.main:app --reload --port 8000
```

- API Docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Web Frontend: [http://localhost:8000](http://localhost:8000)

### Run Tests

```bash
python -m pytest tests/ -v
```

---

## 🐳 Docker

```bash
# Build and run both services
docker-compose up --build

# Or build single image
docker build -t warehouseai .
docker run -p 8501:8501 -p 8000:8000 warehouseai
```

| Service | URL |
|---------|-----|
| Streamlit | [http://localhost:8501](http://localhost:8501) |
| FastAPI | [http://localhost:8000](http://localhost:8000) |
| API Docs | [http://localhost:8000/docs](http://localhost:8000/docs) |

---

## 🎮 How It Works

### Grid Layout

| Symbol | Meaning |
|--------|---------|
| 🤖 | Robot |
| 📦 | Package (not picked up) |
| 🎯 | Delivery destination |
| 🚚 | Robot carrying package |
| 🧱 | Obstacle |
| 🟩 | Visited cell |
| 🟦 | Final path |
| ⬛ | Empty cell |

### Reward System

| Event | Reward |
|-------|--------|
| Pick up package | +10 |
| Deliver package | +20 |
| Each step taken | -1 |
| Hit a wall | -5 |
| Hit an obstacle | -5 |
| Invalid move | -10 |

### AI Agents

**1. Random Agent** — Baseline agent that picks a random direction each step.

**2. Greedy (BFS)** — Uses Breadth-First Search to find the shortest obstacle-free path to the package, then to the destination. Always succeeds if a path exists.

**3. Q-Learning Agent** — Reinforcement learning agent that learns optimal navigation policy through exploration. Trains over 500 episodes before inference. Uses:
- Epsilon-greedy exploration (ε decays from 1.0 → 0.01)
- Bellman equation for Q-value updates
- State encoding: robot position + relative target position + package status

---

## 🌐 API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `GET` | `/api/algorithms` | List available algorithms |
| `POST` | `/api/simulate` | Run a complete simulation |
| `POST` | `/api/reset` | Reset with new grid layout |
| `GET` | `/api/grid` | Get current grid state |
| `POST` | `/api/step` | Execute one simulation step |

### Example: Run Simulation

```bash
curl -X POST http://localhost:8000/api/simulate \
  -H "Content-Type: application/json" \
  -d '{
    "grid_size": 16,
    "num_obstacles": 20,
    "num_robots": 4,
    "num_packages": 10,
    "max_steps": 200,
    "algorithm": "Greedy (BFS)"
  }'
```

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_grid.py -v

# Run with coverage
python -m pytest tests/ --cov=simulator --cov=agents --cov=api -v
```

---

## 📁 Environment Variables

Copy `.env.example` to `.env` and configure:

```env
API_HOST=0.0.0.0
API_PORT=8000
STREAMLIT_PORT=8501
QLEARNING_EPISODES=500
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License.

---

<p align="center">
  Built with ❤️ using Python, Streamlit, FastAPI
</p>

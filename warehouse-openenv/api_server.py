from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from simulator import AgentType, MetricsTracker, WarehouseEnvironment, create_agent


class SimulationConfig(BaseModel):
    width: int = 12
    height: int = 10
    n_obstacles: int = 18
    n_packages: int = 6
    max_steps: int = 220
    seed: int = 7
    agent_type: str = AgentType.SMART_RULE.value


class StepRequest(BaseModel):
    action: Optional[str] = None


class ResetRequest(BaseModel):
    new_layout: bool = False


class SimulationSession:
    def __init__(self) -> None:
        self.config = SimulationConfig()
        self.env: Optional[WarehouseEnvironment] = None
        self.agent = None
        self.metrics: Optional[MetricsTracker] = None

    def initialize(self, config: SimulationConfig) -> Dict[str, Any]:
        self.config = config
        self.env = WarehouseEnvironment(
            width=config.width,
            height=config.height,
            n_obstacles=config.n_obstacles,
            n_packages=config.n_packages,
            max_steps=config.max_steps,
            seed=config.seed,
        )
        agent_enum = _agent_name_to_enum(config.agent_type)
        self.agent = create_agent(agent_enum, seed=config.seed)
        self.metrics = MetricsTracker(total_packages=self.env.n_packages, agent_name=self.agent.name)
        return self.status()

    def ensure_initialized(self) -> None:
        if self.env is None or self.agent is None or self.metrics is None:
            self.initialize(self.config)

    def step(self, action: Optional[str] = None) -> Dict[str, Any]:
        self.ensure_initialized()
        assert self.env is not None
        assert self.agent is not None
        assert self.metrics is not None

        if self.env.is_done():
            return self.status()

        selected_action = action or self.agent.select_action(self.env)
        outcome = self.env.step(selected_action)
        self.metrics.log(outcome)
        return self.status(last_outcome=asdict(outcome))

    def run_full(self) -> Dict[str, Any]:
        self.ensure_initialized()
        assert self.env is not None
        while not self.env.is_done():
            self.step()
        return self.status()

    def reset(self, new_layout: bool = False) -> Dict[str, Any]:
        self.ensure_initialized()
        assert self.env is not None
        assert self.agent is not None

        if new_layout:
            self.config.seed = (self.config.seed + 97) % 10_000_000
            self.initialize(self.config)
        else:
            self.env.reset(generate_new_layout=False)
            self.metrics = MetricsTracker(total_packages=self.env.n_packages, agent_name=self.agent.name)
        return self.status()

    def _grid_entities(self) -> Dict[str, Any]:
        assert self.env is not None
        packages = [
            {"id": pid, "x": pos[0], "y": pos[1]}
            for pid, pos in self.env.package_positions_remaining().items()
        ]
        return {
            "robot": {"x": self.env.robot_pos[0], "y": self.env.robot_pos[1], "carrying": self.env.carrying()},
            "delivery_zones": [{"x": p[0], "y": p[1]} for p in sorted(self.env.delivery_zones)],
            "obstacles": [{"x": p[0], "y": p[1]} for p in sorted(self.env.obstacles)],
            "packages": packages,
            "trail": [{"x": p[0], "y": p[1]} for p in self.env.trail[-300:]],
        }

    def status(self, last_outcome: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.ensure_initialized()
        assert self.env is not None
        assert self.metrics is not None

        summary = self.metrics.summary(
            steps=self.env.step_count,
            delivered=self.env.delivered_count(),
            collisions=self.env.collision_count,
            total_reward=self.env.total_reward,
        )
        metrics_df = self.metrics.to_dataframe()
        history = [] if metrics_df.empty else metrics_df.to_dict(orient="records")
        return {
            "config": self.config.model_dump(),
            "status": {
                "done": self.env.is_done(),
                "step_count": self.env.step_count,
                "max_steps": self.env.max_steps,
                "total_reward": self.env.total_reward,
                "remaining_packages": self.env.remaining_packages(),
                "delivered_packages": self.env.delivered_count(),
                "collision_count": self.env.collision_count,
                "last_action": self.env.last_action,
                "last_event": self.env.last_event,
                "target": self.env.current_target(),
            },
            "summary": summary,
            "entities": self._grid_entities(),
            "history": history,
            "last_outcome": last_outcome,
        }


def _agent_name_to_enum(agent_type: str) -> AgentType:
    normalized = (agent_type or "").strip().lower()
    if "manual" in normalized:
        return AgentType.RANDOM
    if "astar" in normalized or "a*" in normalized:
        return AgentType.GREEDY
    if normalized in {AgentType.RANDOM.value.lower(), "random"}:
        return AgentType.RANDOM
    if normalized in {AgentType.GREEDY.value.lower(), "greedy"}:
        return AgentType.GREEDY
    return AgentType.SMART_RULE


app = FastAPI(title="Warehouse AI API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
session = SimulationSession()


@app.get("/status")
def get_status() -> Dict[str, Any]:
    return session.status()


@app.post("/initialize")
def initialize(config: SimulationConfig) -> Dict[str, Any]:
    try:
        return session.initialize(config)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/step")
def step(req: StepRequest = StepRequest()) -> Dict[str, Any]:
    return session.step(req.action)


@app.post("/run_full")
def run_full() -> Dict[str, Any]:
    return session.run_full()


@app.post("/reset")
def reset(req: ResetRequest = ResetRequest()) -> Dict[str, Any]:
    return session.reset(new_layout=req.new_layout)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)

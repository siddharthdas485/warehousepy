from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import plotly.graph_objects as go

from .environment import WarehouseEnvironment
from .utils import Position


@dataclass
class RenderTheme:
    bg: str = "#070B1A"
    panel: str = "#0B1738"
    grid: str = "#12244F"
    grid_line: str = "rgba(110,231,255,0.12)"
    robot: str = "#6EE7FF"
    obstacle: str = "#FF5C7A"
    package: str = "#55F2A1"
    delivery: str = "#FFD166"
    trail: str = "rgba(157,123,255,0.45)"
    text: str = "rgba(235,244,255,0.92)"


class WarehouseRenderer:
    def __init__(self, theme: Optional[RenderTheme] = None) -> None:
        self.theme = theme or RenderTheme()

    def figure(
        self,
        env: WarehouseEnvironment,
        show_trail: bool = True,
        max_trail: int = 150,
        height_px: int = 520,
    ) -> go.Figure:
        w, h = env.width, env.height

        # base grid heatmap (just a subtle background for crisp cell boundaries)
        z = np.zeros((h, w), dtype=float)
        base = go.Heatmap(
            z=z,
            colorscale=[[0, self.theme.grid], [1, self.theme.grid]],
            showscale=False,
            hoverinfo="skip",
            xgap=2,
            ygap=2,
        )

        fig = go.Figure(data=[base])

        # axis setup to look like a warehouse map
        fig.update_xaxes(
            range=[-0.5, w - 0.5],
            showgrid=True,
            gridcolor=self.theme.grid_line,
            zeroline=False,
            tickmode="array",
            tickvals=list(range(w)),
            ticktext=[str(i) for i in range(w)],
            color="rgba(255,255,255,0.35)",
            tickfont=dict(size=10),
        )
        fig.update_yaxes(
            range=[h - 0.5, -0.5],
            showgrid=True,
            gridcolor=self.theme.grid_line,
            zeroline=False,
            tickmode="array",
            tickvals=list(range(h)),
            ticktext=[str(i) for i in range(h)],
            color="rgba(255,255,255,0.35)",
            tickfont=dict(size=10),
            scaleanchor="x",
            scaleratio=1,
        )

        fig.update_layout(
            height=height_px,
            margin=dict(l=10, r=10, t=14, b=10),
            paper_bgcolor=self.theme.bg,
            plot_bgcolor=self.theme.bg,
            font=dict(color=self.theme.text, family="Inter, ui-sans-serif, system-ui"),
            showlegend=False,
        )

        # helper to add a cell marker centered at (x, y)
        def add_points(points: List[Position], color: str, size: int, symbol: str, name: str) -> None:
            if not points:
                return
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    marker=dict(size=size, color=color, symbol=symbol, line=dict(width=0)),
                    hovertemplate=f"<b>{name}</b><br>x=%{{x}}<br>y=%{{y}}<extra></extra>",
                )
            )

        # obstacles
        add_points(sorted(list(env.obstacles)), self.theme.obstacle, size=14, symbol="x", name="Obstacle")

        # packages remaining (not picked/delivered)
        remaining = env.package_positions_remaining()
        add_points(list(remaining.values()), self.theme.package, size=14, symbol="diamond", name="Package")

        # delivery zones
        add_points(sorted(list(env.delivery_zones)), self.theme.delivery, size=16, symbol="square", name="Delivery Zone")

        # trail
        if show_trail and env.trail:
            trail = env.trail[-max_trail:]
            fig.add_trace(
                go.Scatter(
                    x=[p[0] for p in trail],
                    y=[p[1] for p in trail],
                    mode="lines",
                    line=dict(color=self.theme.trail, width=4),
                    hoverinfo="skip",
                )
            )

        # robot (draw last so it sits on top)
        rx, ry = env.robot_pos
        fig.add_trace(
            go.Scatter(
                x=[rx],
                y=[ry],
                mode="markers+text",
                marker=dict(size=20, color=self.theme.robot, symbol="circle", line=dict(color="rgba(220,245,255,0.8)", width=1)),
                text=["R"],
                textfont=dict(color=self.theme.bg, size=14, family="Inter"),
                textposition="middle center",
                hovertemplate="<b>Robot</b><br>x=%{x}<br>y=%{y}<extra></extra>",
            )
        )

        return fig


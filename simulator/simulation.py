"""Single- and multi-robot warehouse simulation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple, Union

import numpy as np

from .grid import ACTION_DELTAS, ALL_ACTIONS, MOVEMENT_ACTIONS, Position, WarehouseGrid, add_pos, manhattan_distance
from .rewards import RewardBreakdown, RewardCalculator, RewardConfig
from .robot import Robot


class AgentProtocol(Protocol):
    """Minimal agent interface accepted by WarehouseSimulation.run_episode."""

    name: str

    def select_action(self, sim: "WarehouseSimulation", robot_id: int = 0) -> str: ...


@dataclass
class RobotStepInfo:
    """Per-robot outcome within a single simulation tick."""

    robot_id: int
    action: str
    prev_pos: Position
    new_pos: Position
    moved: bool
    wall_collision: bool
    robot_collision: bool
    picked_up_id: Optional[int]
    delivered_id: Optional[int]
    carrying: bool
    target: Optional[Position]
    reward: float
    raw_reward: float
    breakdown: RewardBreakdown


@dataclass
class SimulationStepResult:
    """Aggregated outcome of one simulation time step across all robots."""

    step: int
    robot_steps: List[RobotStepInfo]
    total_reward: float
    raw_reward: float
    collisions: int
    wall_collisions: int
    robot_collisions: int
    pickups: int
    deliveries: int
    remaining_packages: int
    delivered_packages: int
    done: bool
    success: bool


@dataclass
class EpisodeResult:
    """Summary metrics and optional trace produced by a full episode rollout."""

    steps: int
    success: bool
    delivered_packages: int
    total_packages: int
    remaining_packages: int
    total_reward: float
    raw_reward: float
    total_collisions: int
    wall_collisions: int
    robot_collisions: int
    total_pickups: int
    total_distance: int
    n_robots: int
    grid_width: int
    grid_height: int
    obstacle_density: float
    bfs_baseline_steps: int
    step_history: List[SimulationStepResult] = field(default_factory=list)


class WarehouseSimulation:
    """Discrete-time warehouse simulator supporting single- and multi-robot fleets."""

    def __init__(
        self,
        width: int = 10,
        height: int = 10,
        n_robots: int = 1,
        n_packages: int = 5,
        obstacle_density: float = 0.15,
        n_obstacles: Optional[int] = None,
        n_delivery_zones: int = 1,
        max_steps: int = 200,
        reward_config: Optional[RewardConfig] = None,
        seed: Optional[int] = None,
        ensure_solvable: bool = True,
        include_wait_action: bool = False,
    ) -> None:
        if n_robots < 1:
            raise ValueError("n_robots must be at least 1.")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.n_robots = int(n_robots)
        self.max_steps = int(max_steps)
        self.ensure_solvable = bool(ensure_solvable)
        self.include_wait_action = bool(include_wait_action)
        self.seed = seed
        self._rng = np.random.default_rng(seed)

        self.grid = WarehouseGrid(
            width=width,
            height=height,
            obstacle_density=obstacle_density,
            n_obstacles=n_obstacles,
            n_packages=n_packages,
            n_delivery_zones=n_delivery_zones,
            seed=seed,
        )
        self.reward_config = reward_config or RewardConfig()
        self.reward_calculator = RewardCalculator(self.reward_config)

        self.robots: List[Robot] = []
        self.delivered_packages: Set[int] = set()
        self.picked_packages: Set[int] = set()
        self.step_count: int = 0
        self.total_reward: float = 0.0
        self.raw_reward: float = 0.0
        self.total_collisions: int = 0
        self.wall_collisions: int = 0
        self.robot_collisions: int = 0
        self.last_actions: Dict[int, str] = {}

        self.reset(regenerate_layout=True)

    @property
    def available_actions(self) -> Tuple[str, ...]:
        """Return valid action vocabulary for this simulation instance."""
        return ALL_ACTIONS if self.include_wait_action else MOVEMENT_ACTIONS

    @property
    def total_packages(self) -> int:
        """Total number of packages spawned in the current episode."""
        return self.grid.n_packages

    @property
    def remaining_packages(self) -> int:
        """Count of packages not yet delivered."""
        return self.total_packages - len(self.delivered_packages)

    @property
    def delivered_count(self) -> int:
        """Count of packages delivered so far."""
        return len(self.delivered_packages)

    def is_done(self) -> bool:
        """Return True if all packages are delivered or max_steps is reached."""
        return self.remaining_packages == 0 or self.step_count >= self.max_steps

    def is_success(self) -> bool:
        """Return True if all packages have been delivered."""
        return self.remaining_packages == 0

    def reset(
        self,
        regenerate_layout: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        """Reset simulation state, optionally generating a new warehouse layout."""
        if seed is not None:
            self.seed = seed
            self._rng = np.random.default_rng(seed)

        if regenerate_layout or not self.robots:
            starts = self.grid.generate_layout(
                n_robots=self.n_robots,
                rng=self._rng,
                ensure_solvable=self.ensure_solvable,
            )
        else:
            starts = self.grid.restore_initial_layout()

        self.robots = [Robot(robot_id=i, pos=starts[i], start_pos=starts[i]) for i in range(self.n_robots)]
        self.delivered_packages = set()
        self.picked_packages = set()
        self.step_count = 0
        self.total_reward = 0.0
        self.raw_reward = 0.0
        self.total_collisions = 0
        self.wall_collisions = 0
        self.robot_collisions = 0
        self.last_actions = {i: "NONE" for i in range(self.n_robots)}

    def unpicked_packages(self) -> Dict[int, Position]:
        """Return map of package_id -> position for packages still waiting on the floor."""
        return dict(self.grid.packages)

    def other_robot_positions(self, robot_id: int) -> Set[Position]:
        """Return current positions of all robots except robot_id."""
        return {r.pos for r in self.robots if r.robot_id != robot_id}

    def get_target_for_robot(self, robot_id: int, use_bfs: bool = False) -> Optional[Position]:
        """Return the current navigation target for robot_id (delivery zone or nearest package)."""
        robot = self.robots[robot_id]
        if robot.is_carrying:
            return self.grid.nearest_delivery_zone(robot.pos, use_bfs=use_bfs)
        unpicked = self.unpicked_packages()
        if unpicked:
            nearest = self.grid.nearest_package(robot.pos, available_packages=unpicked, use_bfs=use_bfs)
            return nearest[1] if nearest is not None else None
        return self.grid.nearest_delivery_zone(robot.pos, use_bfs=use_bfs)

    def valid_actions_for_robot(self, robot_id: int, avoid_other_robots: bool = True) -> List[str]:
        """Return collision-free actions for robot_id."""
        robot = self.robots[robot_id]
        occupied = self.other_robot_positions(robot_id) if avoid_other_robots else None
        valid = self.grid.valid_actions(
            robot.pos,
            occupied=occupied,
            include_wait=self.include_wait_action,
        )
        return valid or list(self.available_actions)

    def get_observation(self, robot_id: int = 0) -> Dict[str, Any]:
        """Return structured observation dictionary for a given robot."""
        robot = self.robots[robot_id]
        target = self.get_target_for_robot(robot_id, use_bfs=False)
        occupied = self.other_robot_positions(robot_id)
        local_obstacles = self.grid.local_obstacle_mask(robot.pos, occupied=occupied)
        dx = 0 if target is None else target[0] - robot.pos[0]
        dy = 0 if target is None else target[1] - robot.pos[1]
        return {
            "robot_id": robot_id,
            "pos": robot.pos,
            "carrying": robot.is_carrying,
            "target": target,
            "dx": dx,
            "dy": dy,
            "local_obstacles": local_obstacles,
            "last_action": self.last_actions.get(robot_id, "NONE"),
            "remaining_packages": self.remaining_packages,
        }

    def estimate_bfs_baseline_steps(self) -> int:
        """Estimate single-robot shortest-path lower bound to deliver initial packages."""
        if not self.robots:
            return 0
        pos = self.robots[0].start_pos
        remaining = dict(self.grid._initial_packages)
        total = 0
        while remaining:
            pid = min(
                remaining.keys(),
                key=lambda k: (
                    self.grid.bfs_distance(pos, remaining[k])
                    if self.grid.bfs_distance(pos, remaining[k]) >= 0
                    else 10**6
                ),
            )
            pkg_pos = remaining.pop(pid)
            d1 = self.grid.bfs_distance(pos, pkg_pos)
            dz = self.grid.nearest_delivery_zone(pkg_pos, use_bfs=True)
            d2 = self.grid.bfs_distance(pkg_pos, dz) if dz is not None else 0
            total += max(0, d1) + max(0, d2)
            if dz is not None:
                pos = dz
        return max(1, total)

    def _normalize_actions(
        self, actions: Union[str, Sequence[str], Dict[int, str]]
    ) -> List[str]:
        """Normalize single action, list of actions, or dict mapping into ordered list."""
        if isinstance(actions, str):
            if self.n_robots != 1:
                raise ValueError("Single string action is only valid when n_robots == 1.")
            act_list = [actions]
        elif isinstance(actions, dict):
            act_list = [actions.get(i, "WAIT" if self.include_wait_action else "UP") for i in range(self.n_robots)]
        else:
            act_list = list(actions)
            if len(act_list) != self.n_robots:
                raise ValueError(f"Expected {self.n_robots} actions, got {len(act_list)}.")

        normalized: List[str] = []
        for a in act_list:
            normalized.append(a if a in ALL_ACTIONS else "UP")
        return normalized

    def step(
        self, actions: Union[str, Sequence[str], Dict[int, str]]
    ) -> SimulationStepResult:
        """Advance the simulation by one discrete time step."""
        if self.is_done():
            empty_steps = [
                RobotStepInfo(
                    robot_id=r.robot_id,
                    action="WAIT",
                    prev_pos=r.pos,
                    new_pos=r.pos,
                    moved=False,
                    wall_collision=False,
                    robot_collision=False,
                    picked_up_id=None,
                    delivered_id=None,
                    carrying=r.is_carrying,
                    target=self.get_target_for_robot(r.robot_id),
                    reward=0.0,
                    raw_reward=0.0,
                    breakdown=RewardBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                )
                for r in self.robots
            ]
            return SimulationStepResult(
                step=self.step_count,
                robot_steps=empty_steps,
                total_reward=0.0,
                raw_reward=0.0,
                collisions=0,
                wall_collisions=0,
                robot_collisions=0,
                pickups=0,
                deliveries=0,
                remaining_packages=self.remaining_packages,
                delivered_packages=self.delivered_count,
                done=True,
                success=self.is_success(),
            )

        act_list = self._normalize_actions(actions)
        self.step_count += 1

        prev_positions = [r.pos for r in self.robots]
        prev_targets = [self.get_target_for_robot(r.robot_id) for r in self.robots]
        prev_dists = [
            manhattan_distance(prev_positions[i], prev_targets[i]) if prev_targets[i] is not None else None
            for i in range(self.n_robots)
        ]

        # Phase 1: Propose target cells and detect static wall/obstacle collisions
        proposed: List[Position] = []
        wall_collisions_flags = [False] * self.n_robots
        waited_flags = [False] * self.n_robots

        for i, action in enumerate(act_list):
            self.last_actions[i] = action
            if action == "WAIT":
                waited_flags[i] = True
                proposed.append(prev_positions[i])
                continue
            nxt = add_pos(prev_positions[i], ACTION_DELTAS[action])
            if not self.grid.in_bounds(nxt) or nxt in self.grid.obstacles:
                wall_collisions_flags[i] = True
                proposed.append(prev_positions[i])
            else:
                proposed.append(nxt)

        # Phase 2: Multi-robot conflict detection (vertex + edge swap + stationary collision)
        robot_collision_flags = [False] * self.n_robots
        if self.n_robots > 1:
            # Iterative conflict resolution: colliding robots remain at prev_positions
            changed = True
            while changed:
                changed = False
                # Vertex conflicts: two robots targeting the same cell
                cell_claims: Dict[Position, List[int]] = {}
                for i, pos in enumerate(proposed):
                    cell_claims.setdefault(pos, []).append(i)
                for pos, claimants in cell_claims.items():
                    if len(claimants) > 1:
                        for i in claimants:
                            if proposed[i] != prev_positions[i]:
                                proposed[i] = prev_positions[i]
                                robot_collision_flags[i] = True
                                changed = True
                            elif len(claimants) > 1:
                                # Robot waiting or blocked in place was bumped into
                                if any(proposed[j] != prev_positions[j] for j in claimants if j != i):
                                    robot_collision_flags[i] = True

                # Edge-swap conflicts: robot i moves A->B while robot j moves B->A
                for i in range(self.n_robots):
                    for j in range(i + 1, self.n_robots):
                        if (
                            proposed[i] != prev_positions[i]
                            and proposed[j] != prev_positions[j]
                            and proposed[i] == prev_positions[j]
                            and proposed[j] == prev_positions[i]
                        ):
                            proposed[i] = prev_positions[i]
                            proposed[j] = prev_positions[j]
                            robot_collision_flags[i] = True
                            robot_collision_flags[j] = True
                            changed = True

        # Phase 3: Apply movement, pickups, deliveries, and rewards
        step_infos: List[RobotStepInfo] = []
        step_total_reward = 0.0
        step_raw_reward = 0.0
        step_collisions = 0
        step_wall_collisions = 0
        step_robot_collisions = 0
        step_pickups = 0
        step_deliveries = 0

        # Track whether episode completes on this step (only award completion bonus once)
        pickups_this_step: List[Optional[int]] = [None] * self.n_robots
        deliveries_this_step: List[Optional[int]] = [None] * self.n_robots

        for i, robot in enumerate(self.robots):
            new_pos = proposed[i]
            moved = new_pos != prev_positions[i]
            robot.pos = new_pos
            robot.steps_taken += 1
            if moved:
                robot.distance_traveled += 1
                robot.trail.append(new_pos)

            if wall_collisions_flags[i]:
                robot.wall_collisions += 1
                robot.collisions += 1
                self.wall_collisions += 1
                self.total_collisions += 1
                step_wall_collisions += 1
                step_collisions += 1
            if robot_collision_flags[i]:
                robot.robot_collisions += 1
                robot.collisions += 1
                self.robot_collisions += 1
                self.total_collisions += 1
                step_robot_collisions += 1
                step_collisions += 1

            # Pickup check
            if not robot.is_carrying:
                for pid, ppos in sorted(self.grid.packages.items()):
                    if ppos == robot.pos:
                        del self.grid.packages[pid]
                        self.picked_packages.add(pid)
                        robot.carrying_package_id = pid
                        robot.pickups += 1
                        pickups_this_step[i] = pid
                        step_pickups += 1
                        break

            # Delivery check
            if robot.is_carrying and robot.pos in self.grid.delivery_zones:
                pid = int(robot.carrying_package_id)  # type: ignore[arg-type]
                robot.carrying_package_id = None
                self.delivered_packages.add(pid)
                robot.deliveries += 1
                deliveries_this_step[i] = pid
                step_deliveries += 1

        episode_completed_now = self.is_success()
        completion_bonus_awarded = False

        for i, robot in enumerate(self.robots):
            picked = pickups_this_step[i] is not None
            delivered = deliveries_this_step[i] is not None
            give_completion = episode_completed_now and delivered and not completion_bonus_awarded
            if give_completion:
                completion_bonus_awarded = True

            new_target = self.get_target_for_robot(i)
            new_dist = manhattan_distance(robot.pos, new_target) if new_target is not None else None

            breakdown = self.reward_calculator.compute(
                waited=waited_flags[i],
                wall_collision=wall_collisions_flags[i],
                robot_collision=robot_collision_flags[i],
                picked_up=picked,
                delivered=delivered,
                episode_completed=give_completion,
                prev_target_dist=prev_dists[i],
                new_target_dist=new_dist,
            )

            robot.total_reward += breakdown.shaped_total
            robot.raw_reward += breakdown.raw_total
            step_total_reward += breakdown.shaped_total
            step_raw_reward += breakdown.raw_total

            step_infos.append(
                RobotStepInfo(
                    robot_id=i,
                    action=act_list[i],
                    prev_pos=prev_positions[i],
                    new_pos=robot.pos,
                    moved=robot.pos != prev_positions[i],
                    wall_collision=wall_collisions_flags[i],
                    robot_collision=robot_collision_flags[i],
                    picked_up_id=pickups_this_step[i],
                    delivered_id=deliveries_this_step[i],
                    carrying=robot.is_carrying,
                    target=new_target,
                    reward=breakdown.shaped_total,
                    raw_reward=breakdown.raw_total,
                    breakdown=breakdown,
                )
            )

        self.total_reward += step_total_reward
        self.raw_reward += step_raw_reward
        done = self.is_done()

        return SimulationStepResult(
            step=self.step_count,
            robot_steps=step_infos,
            total_reward=step_total_reward,
            raw_reward=step_raw_reward,
            collisions=step_collisions,
            wall_collisions=step_wall_collisions,
            robot_collisions=step_robot_collisions,
            pickups=step_pickups,
            deliveries=step_deliveries,
            remaining_packages=self.remaining_packages,
            delivered_packages=self.delivered_count,
            done=done,
            success=self.is_success(),
        )

    def run_episode(
        self,
        agents: Union[AgentProtocol, Sequence[AgentProtocol]],
        max_steps: Optional[int] = None,
        record_history: bool = False,
        bfs_baseline: Optional[int] = None,
    ) -> EpisodeResult:
        """Run a full episode to completion using one shared agent or per-robot agents."""
        limit = max_steps if max_steps is not None else self.max_steps
        history: List[SimulationStepResult] = []
        if bfs_baseline is None:
            bfs_baseline = self.estimate_bfs_baseline_steps()

        if isinstance(agents, (list, tuple)):
            agent_list = list(agents)
            if len(agent_list) != self.n_robots:
                raise ValueError(f"Expected {self.n_robots} agents, got {len(agent_list)}.")
        else:
            agent_list = [agents] * self.n_robots

        for agent in set(agent_list):
            reset_fn = getattr(agent, "reset", None)
            if callable(reset_fn):
                reset_fn()

        while not self.is_done() and self.step_count < limit:
            actions = [agent_list[i].select_action(self, robot_id=i) for i in range(self.n_robots)]
            step_res = self.step(actions)
            if record_history:
                history.append(step_res)

        total_pickups = sum(r.pickups for r in self.robots)
        total_distance = sum(r.distance_traveled for r in self.robots)

        return EpisodeResult(
            steps=self.step_count,
            success=self.is_success(),
            delivered_packages=self.delivered_count,
            total_packages=self.total_packages,
            remaining_packages=self.remaining_packages,
            total_reward=self.total_reward,
            raw_reward=self.raw_reward,
            total_collisions=self.total_collisions,
            wall_collisions=self.wall_collisions,
            robot_collisions=self.robot_collisions,
            total_pickups=total_pickups,
            total_distance=total_distance,
            n_robots=self.n_robots,
            grid_width=self.grid.width,
            grid_height=self.grid.height,
            obstacle_density=self.grid.obstacle_density,
            bfs_baseline_steps=bfs_baseline,
            step_history=history,
        )


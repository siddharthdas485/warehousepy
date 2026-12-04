"""Unit tests for the warehouse simulator package."""

from __future__ import annotations

import pytest

from simulator.grid import WarehouseGrid
from simulator.rewards import RewardCalculator, RewardConfig
from simulator.simulation import WarehouseSimulation


def test_grid_solvability_and_bounds() -> None:
    grid = WarehouseGrid(width=8, height=8, obstacle_density=0.25, n_packages=4, seed=123)
    starts = grid.generate_layout(n_robots=2, ensure_solvable=True)

    assert len(starts) == 2
    assert len(grid.packages) == 4
    assert len(grid.delivery_zones) == 1
    assert grid._is_layout_solvable(starts)

    for p in list(grid.packages.values()) + list(grid.delivery_zones) + starts:
        assert grid.in_bounds(p)
        assert p not in grid.obstacles


def test_deterministic_seeding_and_reset() -> None:
    sim_a = WarehouseSimulation(width=8, height=8, n_robots=1, n_packages=3, seed=99)
    sim_b = WarehouseSimulation(width=8, height=8, n_robots=1, n_packages=3, seed=99)

    assert sim_a.robots[0].pos == sim_b.robots[0].pos
    assert sim_a.grid.obstacles == sim_b.grid.obstacles
    assert sim_a.grid.packages == sim_b.grid.packages

    initial_pos = sim_a.robots[0].pos
    initial_pkgs = dict(sim_a.grid.packages)
    sim_a.step("RIGHT")
    sim_a.reset(regenerate_layout=False)

    assert sim_a.step_count == 0
    assert sim_a.robots[0].pos == initial_pos
    assert sim_a.grid.packages == initial_pkgs


def test_single_robot_pickup_delivery_and_wall_collision() -> None:
    cfg = RewardConfig(
        step_penalty=-0.1,
        wall_collision_penalty=-2.0,
        pickup_reward=5.0,
        delivery_reward=15.0,
        completion_bonus=10.0,
        shaping_scale=0.0,
    )
    sim = WarehouseSimulation(
        width=5,
        height=5,
        n_robots=1,
        n_packages=1,
        obstacle_density=0.0,
        max_steps=50,
        reward_config=cfg,
        seed=7,
    )
    # Deterministic custom layout: robot at (0,0), package at (1,0), delivery at (4,0)
    sim.grid.obstacles.clear()
    sim.grid.delivery_zones = {(4, 0)}
    sim.grid.packages = {1: (1, 0)}
    sim.robots[0].reset((0, 0))

    # Wall collision moving UP from y=0
    res_wall = sim.step("UP")
    assert res_wall.wall_collisions == 1
    assert res_wall.robot_steps[0].new_pos == (0, 0)
    assert pytest.approx(res_wall.raw_reward) == -2.1

    # Move RIGHT onto package (1,0) -> pickup
    res_pick = sim.step("RIGHT")
    assert res_pick.pickups == 1
    assert sim.robots[0].carrying_package_id == 1
    assert pytest.approx(res_pick.raw_reward) == 4.9

    # Move RIGHT x3 to (4,0) -> delivery + completion bonus
    sim.step("RIGHT")
    sim.step("RIGHT")
    res_deliv = sim.step("RIGHT")
    assert res_deliv.deliveries == 1
    assert res_deliv.done is True
    assert res_deliv.success is True
    assert pytest.approx(res_deliv.raw_reward) == -0.1 + 15.0 + 10.0


def test_multi_robot_vertex_and_edge_swap_collisions() -> None:
    sim = WarehouseSimulation(
        width=5,
        height=5,
        n_robots=2,
        n_packages=1,
        obstacle_density=0.0,
        max_steps=30,
        seed=11,
        include_wait_action=True,
    )
    sim.grid.obstacles.clear()
    sim.grid.packages = {1: (4, 4)}
    sim.grid.delivery_zones = {(4, 0)}

    # Vertex conflict: robot 0 at (1,1) -> RIGHT (2,1), robot 1 at (3,1) -> LEFT (2,1)
    sim.robots[0].reset((1, 1))
    sim.robots[1].reset((3, 1))
    res_vertex = sim.step(["RIGHT", "LEFT"])
    assert res_vertex.robot_collisions == 2
    assert sim.robots[0].pos == (1, 1)
    assert sim.robots[1].pos == (3, 1)

    # Edge-swap conflict: robot 0 at (1,1) -> RIGHT (2,1), robot 1 at (2,1) -> LEFT (1,1)
    sim.robots[0].reset((1, 1))
    sim.robots[1].reset((2, 1))
    res_swap = sim.step(["RIGHT", "LEFT"])
    assert res_swap.robot_collisions == 2
    assert sim.robots[0].pos == (1, 1)
    assert sim.robots[1].pos == (2, 1)


def test_reward_calculator_shaping_only_during_transit() -> None:
    calc = RewardCalculator(RewardConfig(step_penalty=-0.1, pickup_reward=6.0, shaping_scale=0.5))
    transit = calc.compute(prev_target_dist=5, new_target_dist=4)
    assert pytest.approx(transit.shaping) == 0.5
    assert pytest.approx(transit.raw_total) == -0.1
    assert pytest.approx(transit.shaped_total) == 0.4

    pickup = calc.compute(picked_up=True, prev_target_dist=1, new_target_dist=6)
    assert pytest.approx(pickup.shaping) == 0.0
    assert pytest.approx(pickup.raw_total) == 5.9


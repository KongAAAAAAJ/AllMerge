from __future__ import annotations

import numpy as np

from evaluation.comparative_planning.apollo_em.geometry import evaluate_polynomial, quintic_coefficients
from evaluation.comparative_planning.apollo_em.obstacle import ObstacleState
from evaluation.comparative_planning.apollo_em.planner import ApolloEMPlanner


class FakeLane:
    def __init__(self, center_y: float, length: float = 500.0, width: float = 4.0):
        self.center_y = float(center_y)
        self.length = float(length)
        self.width = float(width)

    def position(self, longitudinal, lateral):
        return np.asarray([float(longitudinal), self.center_y + float(lateral)])

    def local_coordinates(self, position):
        p = np.asarray(position, dtype=np.float64)
        return float(p[0]), float(p[1] - self.center_y)

    def heading_at(self, longitudinal):
        return 0.0

    def width_at(self, longitudinal):
        return self.width

    def is_reachable_from(self, position):
        return True


class FakeNetwork:
    def __init__(self):
        self.lanes = {
            ("road", "lane", 0): FakeLane(4.0),
            ("road", "lane", 1): FakeLane(0.0),
        }

    def get_lane(self, lane_index):
        return self.lanes[tuple(lane_index)]

    def lanes_dict(self):
        return self.lanes


class FakeRoad:
    def __init__(self):
        self.network = FakeNetwork()


class FakeVehicle:
    def __init__(self):
        self.position = np.asarray([10.0, 4.0])
        self.speed = 20.0
        self.heading = 0.0
        self.LENGTH = 12.0
        self.WIDTH = 2.5
        self.lane_index = ("road", "lane", 0)
        self.measured_acceleration = np.asarray([0.0, 0.0])
        self.body_vx_mps = 20.0
        self.body_vy_mps = 0.0
        self.yaw_rate_rad_s = 0.0


class FakeEnv:
    def __init__(self):
        self.road = FakeRoad()
        self.controlled_vehicles = [FakeVehicle()]
        self.background_vehicles = []


def test_quintic_polynomial_matches_endpoint_conditions():
    coeff = quintic_coefficients(2.0, 0.2, -0.1, 0.0, 0.0, 0.0, 30.0)
    assert np.isclose(evaluate_polynomial(coeff, 0.0, 0), 2.0)
    assert np.isclose(evaluate_polynomial(coeff, 0.0, 1), 0.2)
    assert np.isclose(evaluate_polynomial(coeff, 0.0, 2), -0.1)
    assert np.isclose(evaluate_polynomial(coeff, 30.0, 0), 0.0, atol=1e-7)
    assert np.isclose(evaluate_polynomial(coeff, 30.0, 1), 0.0, atol=1e-7)
    assert np.isclose(evaluate_polynomial(coeff, 30.0, 2), 0.0, atol=1e-7)


def test_apollo_em_generates_40_point_lane_change_trajectory():
    env = FakeEnv()
    ego = env.controlled_vehicles[0]
    target_lane_index = ("road", "lane", 1)
    plan = ApolloEMPlanner().plan(
        env=env,
        ego=ego,
        lane=env.road.network.get_lane(target_lane_index),
        target_lane_index=target_lane_index,
        obstacles=[],
    )
    assert plan["xy"].shape == (40, 2)
    assert plan["heading"].shape == (40,)
    assert plan["speed_mps"].shape == (40,)
    assert plan["accel_mps2"].shape == (40,)
    assert np.all(np.isfinite(plan["xy"]))
    assert np.all(np.diff(plan["time_s"]) > 0)
    assert plan["diagnostics"]["target_lane_change"] is True
    assert abs(float(plan["xy"][-1, 1])) < 0.5


def test_apollo_em_obstacle_is_included_in_st_speed_planning():
    env = FakeEnv()
    ego = env.controlled_vehicles[0]
    target_lane_index = ("road", "lane", 1)
    obstacle = ObstacleState(
        position=np.asarray([50.0, 0.0]),
        velocity=np.asarray([10.0, 0.0]),
        heading=0.0,
        length=12.0,
        width=2.5,
    )
    plan = ApolloEMPlanner().plan(
        env=env,
        ego=ego,
        lane=env.road.network.get_lane(target_lane_index),
        target_lane_index=target_lane_index,
        obstacles=[obstacle],
    )
    assert plan["xy"].shape == (40, 2)
    assert plan["diagnostics"]["speed_dp_status"] == "solved"
    assert np.all(np.isfinite(plan["speed_mps"]))
    assert np.all(plan["speed_mps"] >= 0.0)
    assert plan["diagnostics"]["speed_qp_solver"]


def test_apollo_em_uses_allmerge_lane_geometry_without_apollo_map_objects():
    env = FakeEnv()
    ego = env.controlled_vehicles[0]
    plan = ApolloEMPlanner().plan(
        env=env,
        ego=ego,
        lane=env.road.network.get_lane(("road", "lane", 1)),
        target_lane_index=("road", "lane", 1),
        obstacles=[],
    )
    assert plan["source"].startswith("Apollo-EM")
    assert np.all(np.diff(plan["path_u"]) > 0)


def test_allmerge_adapter_publishes_plan_on_vehicle_and_environment():
    from evaluation.comparative_planning.apollo_em.adapter import run_apollo_em_batch

    env = FakeEnv()
    plans = run_apollo_em_batch(
        env,
        {"lane index": [("road", "lane", 1)]},
        {
            "enabled": True,
            "config_yaml": "evaluation/comparative_planning/apollo_em/config.yaml",
        },
    )
    assert len(plans) == 1
    assert env.latest_apollo_em_plans is plans
    assert env.controlled_vehicles[0].latest_apollo_em_plan is plans[0]
    assert plans[0]["xy"].shape == (40, 2)
    assert env.apollo_em_config["tracking"]["lookahead_distance_m"] == 12.0


def test_apollo_runtime_records_latency_after_config_replacement(monkeypatch):
    from evaluation.comparative_planning.apollo_em import adapter

    env = FakeEnv()
    env.apollo_em_runtime = adapter.ApolloEMRuntime()
    previous = env.apollo_em_runtime
    assert previous.last_latency_ms is None
    ticks = iter([10.0, 10.125, 20.0, 20.250])
    monkeypatch.setattr(adapter.time, "perf_counter", lambda: next(ticks))
    actions = {"lane index": [("road", "lane", 1)]}
    plans = adapter.run_apollo_em_batch(env, actions, {"enabled": True})
    assert env.apollo_em_runtime is not previous
    assert len(plans) == 1
    assert env.apollo_em_runtime.last_latency_ms == 125.0
    assert np.all(np.isfinite(plans[0]["xy"]))
    runtime = env.apollo_em_runtime
    adapter.run_apollo_em_batch(env, actions, {"enabled": True})
    assert env.apollo_em_runtime is runtime
    assert runtime.last_latency_ms == 250.0


def test_apollo_reference_continues_across_mainline_segment_end():
    from highway_env.road.lane import StraightLane
    from highway_env.road.road import RoadNetwork
    from evaluation.comparative_planning.apollo_em.adapter import _continued_straight_reference

    network = RoadNetwork()
    first = StraightLane([0, 8], [320, 8], width=4)
    network.add_lane("b", "c", first)
    network.add_lane("c", "d", StraightLane([320, 8], [700, 8], width=4))
    lane = _continued_straight_reference(network, ("b", "c", 0), first)
    assert lane.length == 700
    assert first.length == 320
    assert np.allclose(lane.position(340, 0), [340, 8])
    env = FakeEnv()
    env.road.network = network
    ego = env.controlled_vehicles[0]
    ego.position = np.array([235.74302789, 8.01013875])
    ego.lane_index = ("b", "c", 0)
    ego.speed = 24.30274316224058
    path = ApolloEMPlanner().path_planner.plan(
        env=env, ego=ego, lane=lane, target_lane_index=ego.lane_index, obstacles=[])
    assert path["path_s"][-1] > 320
    assert path["path_length_m"] > 84.62318297


def test_apollo_reference_does_not_extend_into_turn_or_missing_road():
    from highway_env.road.lane import StraightLane
    from highway_env.road.road import RoadNetwork
    from evaluation.comparative_planning.apollo_em.adapter import _continued_straight_reference

    network = RoadNetwork()
    first = StraightLane([0, 0], [100, 0])
    network.add_lane("a", "b", first)
    assert _continued_straight_reference(network, ("a", "b", 0), first) is first
    network.add_lane("b", "c", StraightLane([100, 0], [150, 50]))
    assert _continued_straight_reference(network, ("a", "b", 0), first) is first

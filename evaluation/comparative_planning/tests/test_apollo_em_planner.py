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

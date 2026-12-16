from __future__ import annotations

import numpy as np
import pytest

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
        self.time = 0.0
        self.road = FakeRoad()
        self.controlled_vehicles = [FakeVehicle()]
        self.background_vehicles = []


def test_communicated_acceleration_is_shifted_and_reanchored():
    from evaluation.comparative_planning.apollo_em.adapter import ApolloEMRuntime
    runtime = ApolloEMRuntime()
    vehicle = FakeVehicle()
    vehicle.position = np.array([100., 4.])
    runtime._intent_vehicles = (vehicle,)
    runtime._intent_time = 1.
    runtime._intents = [dict(time=np.array([0., 1., 4.]), accel=np.array([0., -2., -2.]))]
    pred = runtime._predict_intents([vehicle], 2.)[id(vehicle)]
    # Historical t=1...4 is used for the first three seconds, then measured
    # zero acceleration continues the head vehicle's initialization reference.
    assert np.allclose(pred['xy'][0], vehicle.position)
    assert np.isclose(pred['speed'][30], 14.)
    assert np.isclose(pred['speed'][-1], 14.)
    assert np.isclose(pred['xy'][30, 0], 151.)
    assert np.isclose(pred['xy'][-1, 0], 165.)


def test_initial_following_prediction_brakes_and_stops():
    from evaluation.comparative_planning.apollo_em.adapter import ApolloEMRuntime
    runtime = ApolloEMRuntime()
    head, follower = FakeVehicle(), FakeVehicle()
    head.position = np.array([27., 4.]); head.speed = head.body_vx_mps = 0.
    follower.position = np.array([10., 4.]); follower.speed = follower.body_vx_mps = 2.
    pred = runtime._predict_intents([head, follower], 0.)[id(follower)]
    assert pred['speed'][1] < follower.speed
    assert np.all(pred['speed'] >= 0.)
    stopped = np.flatnonzero(pred['speed'] == 0.)
    assert len(stopped)
    assert np.allclose(pred['xy'][stopped[0]:], pred['xy'][stopped[0]])


def test_new_vehicle_set_discards_communicated_intent():
    from evaluation.comparative_planning.apollo_em.adapter import ApolloEMRuntime
    runtime = ApolloEMRuntime()
    old, new = FakeVehicle(), FakeVehicle()
    runtime._intent_vehicles = (old,)
    runtime._intents = [dict(time=np.array([0., 4.]), accel=np.array([-2., -2.]))]
    pred = runtime._predict_intents([new], 0.)[id(new)]
    assert not runtime._intents
    assert np.allclose(pred['speed'], new.speed)


def test_intent_trajectory_does_not_change_rear_safety_buffer():
    from dataclasses import replace
    from evaluation.comparative_planning.apollo_em.obstacle import build_st_boundaries
    lane = FakeLane(0.)
    t = np.array([0., 1.]); s = np.arange(101.)
    obstacle = ObstacleState(np.array([20., 0.]), np.zeros(2), 0., 8., 2.6,
                             source='controlled', trajectory_time=t,
                             trajectory_xy=np.array([[20., 0.], [20., 0.]]),
                             trajectory_heading=np.zeros(2))
    kwargs = dict(lane=lane,path_s=s,path_l=s*0,path_u=s,ego_length=8.,ego_width=2.6,times=t)
    intent = build_st_boundaries(obstacles=[obstacle], **kwargs)[0]
    planned = build_st_boundaries(obstacles=[replace(obstacle,planned_predecessor=True)], **kwargs)[0]
    assert np.allclose(intent['lower_s'], 10.)
    assert np.allclose(planned['lower_s'], 7.)


@pytest.mark.parametrize('speed', [0., .2, 7., 20.])
def test_emergency_brake_stops_exactly_and_reaches_tracker(speed):
    from evaluation.comparative_planning.apollo_em.errors import SpeedPlanningError
    from highway_env.vehicle.trajectory_tracking import track_world_trajectory
    env = FakeEnv(); ego = env.controlled_vehicles[0]
    ego.speed = speed
    ego.position[1] += .25
    plan = ApolloEMPlanner()._emergency_brake(env, ego, SpeedPlanningError('speed_dp', 'blocked'))
    assert plan['xy'].shape == (40, 2)
    assert np.allclose(plan['time_s'], np.arange(1, 41)*.1)
    duration = min(4., speed/4.)
    assert np.isclose(plan['path_u'][-1], speed*duration - 2*duration**2)
    assert np.all(plan['speed_mps'] >= 0.)
    assert np.allclose(plan['xy'][:, 1], ego.position[1])
    stopped = plan['time_s'] >= speed/4.
    assert np.all(plan['accel_mps2'][stopped] == 0.)
    if stopped.any():
        assert np.allclose(plan['xy'][stopped], plan['xy'][stopped][0])
    ego.trajectory_steering_control = lambda *args: 0.
    ego.speed_control = lambda target: target - speed
    action, _, _ = track_world_trajectory(ego, plan)
    assert action['acceleration'] == (-4. if speed > 0. else 0.)


@pytest.mark.parametrize('stage', ['speed_dp', 'speed_qp', 'st_corridor', 'final_speed', 'following_gap'])
def test_expected_speed_failures_return_braking_plan(monkeypatch, stage):
    from evaluation.comparative_planning.apollo_em.errors import SpeedPlanningError
    planner = ApolloEMPlanner(); env = FakeEnv(); ego = env.controlled_vehicles[0]
    def fail(*args, **kwargs):
        raise SpeedPlanningError(stage, 'test infeasibility')
    monkeypatch.setattr(planner, '_plan_speed', fail)
    plan = planner.plan(env=env,ego=ego,lane=env.road.network.get_lane(ego.lane_index),
                        target_lane_index=ego.lane_index,obstacles=[])
    assert plan['source'] == 'Apollo-EM-Emergency-Brake'
    assert plan['diagnostics']['fallback_stage'] == stage
    assert plan['diagnostics']['fallback_reason'] == 'test infeasibility'
    assert not plan['diagnostics']['speed_qp_solved']


@pytest.mark.parametrize('error', [RuntimeError('programming error'), ValueError('invalid input')])
def test_unexpected_speed_errors_propagate(monkeypatch, error):
    planner = ApolloEMPlanner(); env = FakeEnv(); ego = env.controlled_vehicles[0]
    def fail(**kwargs):
        raise error
    monkeypatch.setattr(planner.speed_dp, 'plan', fail)
    with pytest.raises(type(error), match=str(error)):
        planner.plan(env=env,ego=ego,lane=env.road.network.get_lane(ego.lane_index),
                     target_lane_index=ego.lane_index,obstacles=[])


def test_real_dp_overlap_returns_braking_plan():
    env = FakeEnv(); ego = env.controlled_vehicles[0]
    obstacle = ObstacleState(ego.position.copy(),np.zeros(2),0.,12.,2.5)
    plan = ApolloEMPlanner().plan(env=env,ego=ego,lane=env.road.network.get_lane(ego.lane_index),
                                 target_lane_index=ego.lane_index,obstacles=[obstacle])
    assert plan['diagnostics']['fallback_stage'] == 'speed_dp'
    assert 'DP ST infeasible' in plan['diagnostics']['fallback_reason']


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

"""Pre-TruckSim validation for the Apollo/TransFuser comparative planner ports."""
from __future__ import annotations

import importlib
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))


class FakeLane:
    def __init__(self, center_y):
        self.center_y = float(center_y)
        self.length = 500.0

    def position(self, longitudinal, lateral):
        return np.asarray([float(longitudinal), self.center_y + float(lateral)])

    def local_coordinates(self, position):
        p = np.asarray(position, dtype=np.float64)
        return float(p[0]), float(p[1] - self.center_y)

    def heading_at(self, longitudinal):
        return 0.0

    def width_at(self, longitudinal):
        return 4.0

    def is_reachable_from(self, position):
        return True


class FakeNetwork:
    def __init__(self):
        self._lanes = {
            ("road", "lane", 0): FakeLane(4.0),
            ("road", "lane", 1): FakeLane(0.0),
        }

    def get_lane(self, lane_index):
        return self._lanes[tuple(lane_index)]

    def lanes_dict(self):
        return self._lanes


class FakeRoad:
    def __init__(self):
        self.network = FakeNetwork()


class FakeEgo:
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
        self.controlled_vehicles = [FakeEgo()]
        self.background_vehicles = []


class FakeTrackerVehicle:
    def __init__(self):
        self.position = np.asarray([10.0, 4.0])
        self.heading = 0.0
        self.speed = 20.0
        self.calls = []

    def trajectory_steering_control(self, reference_position, reference_heading):
        self.calls.append("steering")
        return float(np.asarray(reference_position)[1] - self.position[1]) * 0.01

    def speed_control(self, target_speed):
        self.calls.append("speed")
        return 0.5 * (float(target_speed) - self.speed)


def synthetic_features(batch=3):
    rng = np.random.default_rng(20261208)
    return {
        "ego_state": rng.normal(0.0, 0.1, (batch, 14)).astype(np.float32),
        "agent_states": rng.normal(0.0, 0.1, (batch, 16, 11)).astype(np.float32),
        "agent_valid_mask": np.zeros((batch, 16), dtype=np.bool_),
        "map_polylines": rng.normal(0.0, 0.1, (batch, 8, 32, 10)).astype(np.float32),
        "map_valid_mask": np.zeros((batch, 8), dtype=np.bool_),
        "target_point": np.tile(np.asarray([[45.0, 1.5]], dtype=np.float32), (batch, 1)),
        "target_lane_polyline": rng.normal(0.0, 0.1, (batch, 32, 10)).astype(np.float32),
    }


def to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def main():
    from evaluation.comparative_planning.apollo_em.adapter import load_apollo_em_config
    from evaluation.comparative_planning.apollo_em.planner import ApolloEMPlanner
    from highway_env.planner.geometry import ego_to_world_point, ego_to_world_vector
    from highway_env.planner.transfuser_ar.runtime import TransFuserARRuntime
    from highway_env.vehicle.trajectory_tracking import track_world_trajectory

    config_path = ROOT / "evaluation" / "comparative_planning" / "config.yaml"
    eval_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))["evaluation"]
    assert tuple(eval_cfg["methods"]) == (
        "trace_k2_fuel", "trace_k2_vt_cpfm", "apollo_em", "transfuser_ar"
    )

    # Strictly load the real Smoke Train checkpoint and run a three-vehicle batch.
    ar_checkpoint = ROOT / eval_cfg["methods"]["transfuser_ar"]["checkpoint"]
    ar_runtime = TransFuserARRuntime(ar_checkpoint, device="cpu")
    ar_output = ar_runtime.infer(synthetic_features())
    assert tuple(ar_output["trajectory_dense"].shape) == (3, 40, 2)
    assert tuple(ar_output["trajectory_dense_velocity"].shape) == (3, 40, 2)
    assert np.isfinite(to_numpy(ar_output["trajectory_dense"])).all()

    # Run the adapted Apollo DP path / DP ST / QP spline ST planner.
    apollo_config = load_apollo_em_config(
        ROOT / eval_cfg["methods"]["apollo_em"]["config"]
    )
    apollo_planner = ApolloEMPlanner(apollo_config)
    fake_env = FakeEnv()
    apollo_plan = apollo_planner.plan(
        env=fake_env,
        ego=fake_env.controlled_vehicles[0],
        lane=fake_env.road.network.get_lane(("road", "lane", 1)),
        target_lane_index=("road", "lane", 1),
        obstacles=[],
    )
    assert apollo_plan["xy"].shape == (40, 2)
    assert apollo_plan["speed_mps"].shape == (40,)

    # Transform one AR prediction to world coordinates using the same adapter
    # used by MultiAgentAction, then pass both methods through one tracker.
    origin = np.asarray([10.0, 4.0], dtype=np.float32)
    origin_heading = 0.0
    local_xy = to_numpy(ar_output["trajectory_dense"])[0]
    local_velocity = to_numpy(ar_output["trajectory_dense_velocity"])[0]
    world_xy = ego_to_world_point(local_xy, origin, origin_heading)
    world_velocity = ego_to_world_vector(local_velocity, origin_heading)
    ar_speed = np.linalg.norm(world_velocity, axis=-1)
    ar_heading = np.arctan2(world_velocity[:, 1], world_velocity[:, 0])
    ar_heading[ar_speed < 1e-4] = origin_heading

    ar_plan = {
        "time_s": to_numpy(ar_output["trajectory_dense_time_s"]),
        "xy": world_xy,
        "heading": ar_heading,
        "speed_mps": ar_speed,
        "accel_mps2": np.zeros(40, dtype=np.float32),
        "source": "TransFuser-AR-GRU-Waypoint",
    }
    apollo_tracker_plan = {
        "time_s": np.asarray(apollo_plan["time_s"]),
        "xy": np.asarray(apollo_plan["xy"]),
        "heading": np.asarray(apollo_plan["heading"]),
        "speed_mps": np.asarray(apollo_plan["speed_mps"]),
        "accel_mps2": np.asarray(apollo_plan["accel_mps2"]),
        "source": apollo_plan["source"],
    }
    tracker_config = eval_cfg["trajectory_tracking"]
    for plan in (apollo_tracker_plan, ar_plan):
        vehicle = FakeTrackerVehicle()
        action, path, diagnostics = track_world_trajectory(
            vehicle, plan, tracker_config
        )
        assert np.isfinite(action["steering"])
        assert np.isfinite(action["acceleration"])
        assert path["source"] == plan["source"]
        assert diagnostics["lookahead_distance_m"] == tracker_config["lookahead_distance_m"]
        assert vehicle.calls == ["steering", "speed"]

    print("[PASS] Four-method comparative registry and runtime configuration")
    print(f"[PASS] TransFuser-AR checkpoint loaded: {ar_checkpoint}")
    print(f"[PASS] TransFuser-AR dense output: {tuple(ar_output['trajectory_dense'].shape)}")
    print("[PASS] Apollo EM adapted DP path / DP ST / QP spline ST: 40 points")
    print("[PASS] Apollo EM and TransFuser-AR share the same low-level tracker")
    print("[NOTE] This preflight does not initialize TruckSim; run the comparative runner smoke next.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "allmerge_trajectory_tracking_test",
    ROOT / "highway_env" / "vehicle" / "trajectory_tracking.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
track_world_trajectory = MODULE.track_world_trajectory


class FakeVehicle:
    position = np.asarray([0.0, 0.0])
    heading = 0.0
    speed = 10.0

    def trajectory_steering_control(self, position, heading):
        self.last_reference = (np.asarray(position).copy(), float(heading))
        return float(position[1]) * 0.01

    def speed_control(self, target_speed):
        self.last_target_speed = float(target_speed)
        return 0.5 * (float(target_speed) - self.speed)


def _plan(source):
    return {
        "time_s": np.asarray([0.1, 0.2, 0.3, 0.4]),
        "xy": np.asarray([
            [2.0, 0.0],
            [4.0, 0.2],
            [6.0, 0.4],
            [8.0, 0.6],
        ]),
        "heading": np.asarray([0.0, 0.02, 0.04, 0.06]),
        "speed_mps": np.asarray([10.0, 11.0, 12.0, 13.0]),
        "accel_mps2": np.zeros(4),
        "source": source,
    }


def test_apollo_and_transfuser_share_identical_tracking_commands():
    vehicle = FakeVehicle()
    config = {"lookahead_distance_m": 5.0, "speed_preview_s": 0.2}
    apollo_action, apollo_path, apollo_diag = track_world_trajectory(
        vehicle, _plan("Apollo-EM-DP-Path-DP-ST-QP-Spline-ST"), config
    )
    transfuser_action, transfuser_path, transfuser_diag = track_world_trajectory(
        vehicle, _plan("TransFuser-AR-GRU-Waypoint"), config
    )

    assert apollo_action == transfuser_action
    assert apollo_path["x"] == transfuser_path["x"]
    assert apollo_path["source"].startswith("Apollo-EM")
    assert transfuser_path["source"].startswith("TransFuser-AR")
    assert apollo_diag["reference_speed_mps"] == pytest.approx(11.0)
    assert transfuser_diag["reference_speed_mps"] == pytest.approx(11.0)
    assert vehicle.last_target_speed == pytest.approx(11.0)


@pytest.mark.parametrize("raw_target, cap, expected", [(11.0, -0.36, -0.36), (9.0, -0.36, -0.5)])
def test_apollo_pid_cap_is_only_an_upper_bound(raw_target, cap, expected):
    vehicle = FakeVehicle()
    plan = _plan("Apollo-EM-DP-Path-DP-ST-QP-Spline-ST")
    plan["speed_mps"][1] = raw_target
    plan["diagnostics"] = {"pid_accel_upper_mps2": cap}
    command, _, diag = track_world_trajectory(vehicle, plan)
    assert command["acceleration"] == pytest.approx(expected)
    assert diag["raw_tracker_accel_mps2"] == pytest.approx(0.5 * (raw_target - 10.0))
    assert diag["pid_accel_upper_mps2"] == cap
    assert diag["command_accel_mps2"] == pytest.approx(expected)


def test_pid_cap_does_not_change_leader_or_transfuser():
    vehicle = FakeVehicle()
    leader = _plan("Apollo-EM-DP-Path-DP-ST-QP-Spline-ST")
    leader["diagnostics"] = {"pid_accel_upper_mps2": None}
    ar = _plan("TransFuser-AR-GRU-Waypoint")
    ar["diagnostics"] = {"pid_accel_upper_mps2": -0.36}
    assert track_world_trajectory(vehicle, leader)[0]["acceleration"] == pytest.approx(0.5)
    assert track_world_trajectory(vehicle, ar)[0]["acceleration"] == pytest.approx(0.5)


def test_tracker_rejects_nonmonotonic_time_axis():
    vehicle = FakeVehicle()
    plan = _plan("Apollo-EM")
    plan["time_s"] = np.asarray([0.1, 0.2, 0.2, 0.4])
    with pytest.raises(ValueError, match="strictly increasing"):
        track_world_trajectory(vehicle, plan)


def test_tracker_rejects_mismatched_trajectory_shapes():
    vehicle = FakeVehicle()
    plan = _plan("TransFuser-AR")
    plan["speed_mps"] = np.asarray([10.0, 11.0])
    with pytest.raises(ValueError, match="dimensions do not match"):
        track_world_trajectory(vehicle, plan)

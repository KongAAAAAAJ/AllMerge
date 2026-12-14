"""Shared low-level tracker for trajectory-space comparative planners.

The tracker deliberately delegates steering and longitudinal actuation to the
existing FOLLOWVehicle primitives. Apollo EM and TransFuser-AR therefore use
the same Pure Pursuit geometry, speed controller and TruckSim actuator mapping.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np


def track_world_trajectory(vehicle, trajectory: Mapping, config=None):
    """Convert a time-parameterized world-frame plan into vehicle commands.

    Required trajectory fields:
      time_s: strictly increasing future timestamps [N]
      xy: future world positions [N,2]
      heading: world headings [N]
      speed_mps: nonnegative reference speeds [N]

    The returned action uses the same ``trajectory_steering_control`` and
    ``speed_control`` methods as the existing FOLLOWVehicle controller.
    """
    if not isinstance(trajectory, Mapping):
        raise TypeError("trajectory must be a mapping")
    cfg = dict(config or {})
    required = ("time_s", "xy", "heading", "speed_mps")
    missing = [key for key in required if key not in trajectory]
    if missing:
        raise KeyError(f"Trajectory is missing required fields: {missing}")

    time_s = np.asarray(trajectory["time_s"], dtype=np.float64).reshape(-1)
    xy = np.asarray(trajectory["xy"], dtype=np.float64)
    heading = np.asarray(trajectory["heading"], dtype=np.float64).reshape(-1)
    speed = np.asarray(trajectory["speed_mps"], dtype=np.float64).reshape(-1)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"trajectory xy must have shape [N,2], got {xy.shape}")
    n = xy.shape[0]
    if n < 2 or time_s.shape != (n,) or heading.shape != (n,) or speed.shape != (n,):
        raise ValueError("Trajectory time, position, heading and speed dimensions do not match")
    if not (np.isfinite(time_s).all() and np.isfinite(xy).all()
            and np.isfinite(heading).all() and np.isfinite(speed).all()):
        raise ValueError("Trajectory contains NaN or Inf")
    if np.any(np.diff(time_s) <= 0.0):
        raise ValueError("Trajectory time_s must be strictly increasing")
    if np.any(speed < -1e-6):
        raise ValueError("Trajectory reference speed must be nonnegative")

    lookahead_m = float(cfg.get("lookahead_distance_m", 12.0))
    speed_preview_s = float(cfg.get("speed_preview_s", 0.2))
    if not math.isfinite(lookahead_m) or lookahead_m <= 0.0:
        raise ValueError("lookahead_distance_m must be finite and positive")
    if not math.isfinite(speed_preview_s) or speed_preview_s < 0.0:
        raise ValueError("speed_preview_s must be finite and nonnegative")

    current_xy = np.asarray(vehicle.position, dtype=np.float64).reshape(2)
    path_with_origin = np.concatenate((current_xy[None, :], xy), axis=0)
    segment_lengths = np.linalg.norm(np.diff(path_with_origin, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    # Collapse duplicate arc coordinates before interpolation. This also
    # handles a planner that briefly emits stationary points at low speed.
    unique_arc, unique_indices = np.unique(arc, return_index=True)
    if unique_arc.size < 2 or unique_arc[-1] <= 1e-6:
        reference_position = xy[-1].copy()
        reference_heading = float(heading[-1])
    else:
        target_arc = min(lookahead_m, float(unique_arc[-1]))
        reference_position = np.asarray([
            np.interp(target_arc, unique_arc, path_with_origin[unique_indices, axis])
            for axis in range(2)
        ], dtype=np.float64)
        heading_with_origin = np.concatenate(([float(vehicle.heading)], heading))
        unwrapped_heading = np.unwrap(heading_with_origin)
        reference_heading = float(np.interp(
            target_arc, unique_arc, unwrapped_heading[unique_indices]
        ))
        reference_heading = math.atan2(math.sin(reference_heading), math.cos(reference_heading))

    target_speed = max(0.0, float(np.interp(
        min(speed_preview_s, float(time_s[-1])), time_s, speed
    )))
    steering = float(vehicle.trajectory_steering_control(
        reference_position, reference_heading
    ))
    raw_acceleration = float(vehicle.speed_control(target_speed))
    source = str(trajectory.get("source", "trajectory-space-planner"))
    # The Apollo follower plan already contains the minimum of nominal and PID
    # acceleration at the first control interval. Keep this cap at execution.
    pid_cap = (trajectory.get("diagnostics", {}).get("pid_accel_upper_mps2")
               if source.startswith("Apollo-EM") else None)
    acceleration = min(raw_acceleration, float(pid_cap)) if pid_cap is not None else raw_acceleration
    path = {
        "x": xy[:, 0].tolist(),
        "y": xy[:, 1].tolist(),
        "heading": heading.tolist(),
        "time_s": time_s.tolist(),
        "speed_mps": speed.tolist(),
        "accel_mps2": np.asarray(
            trajectory.get("accel_mps2", np.zeros(n)), dtype=np.float64
        ).reshape(-1).tolist(),
        "source": source,
        "diagnostics": dict(trajectory.get("diagnostics", {}) or {}),
    }
    diagnostics = {
        "lookahead_distance_m": lookahead_m,
        "speed_preview_s": speed_preview_s,
        "reference_speed_mps": target_speed,
        "reference_position_world": reference_position.tolist(),
        "reference_heading_rad": reference_heading,
        "raw_tracker_accel_mps2": raw_acceleration,
        "pid_accel_upper_mps2": pid_cap,
        "command_accel_mps2": acceleration,
    }
    return {"steering": steering, "acceleration": acceleration}, path, diagnostics

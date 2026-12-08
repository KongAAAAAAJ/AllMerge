"""Lightweight dynamic-obstacle snapshots and Frenet ST boundaries.

This replaces Apollo's Perception/Prediction/PathObstacle data plumbing while
retaining the obstacle occupancy concepts used by r3.0 DP path and ST search.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import project_to_lane


@dataclass(frozen=True)
class ObstacleState:
    position: np.ndarray
    velocity: np.ndarray
    heading: float
    length: float
    width: float
    source: str = "background"

    def position_at(self, time_s: float) -> np.ndarray:
        return self.position + self.velocity * float(time_s)


def _vehicle_velocity(vehicle) -> np.ndarray:
    speed = float(getattr(vehicle, "speed", 0.0))
    heading = float(getattr(vehicle, "heading", 0.0))
    # TruckSim exposes body-frame components. Convert them to world coordinates
    # when available; otherwise use the simulator's scalar speed and heading.
    vx_body = getattr(vehicle, "body_vx_mps", None)
    vy_body = getattr(vehicle, "body_vy_mps", None)
    if vx_body is not None and vy_body is not None:
        c, s = np.cos(heading), np.sin(heading)
        return np.asarray([c * float(vx_body) - s * float(vy_body),
                           s * float(vx_body) + c * float(vy_body)], dtype=np.float64)
    return np.asarray([speed * np.cos(heading), speed * np.sin(heading)], dtype=np.float64)


def snapshot_obstacles(env, ego) -> list[ObstacleState]:
    obstacles: list[ObstacleState] = []
    candidates = list(getattr(env, "controlled_vehicles", ())) + list(
        getattr(env, "background_vehicles", ())
    )
    for other in candidates:
        if other is ego:
            continue
        position = np.asarray(getattr(other, "position", [np.nan, np.nan]), dtype=np.float64).reshape(2)
        if not np.isfinite(position).all():
            continue
        obstacles.append(
            ObstacleState(
                position=position.copy(),
                velocity=_vehicle_velocity(other),
                heading=float(getattr(other, "heading", 0.0)),
                length=float(getattr(other, "LENGTH", 12.0)),
                width=float(getattr(other, "WIDTH", 2.5)),
                source="controlled" if other in getattr(env, "controlled_vehicles", ()) else "background",
            )
        )
    return obstacles


def project_obstacles(obstacles, lane, time_s: float = 0.0):
    projected = []
    for obstacle in obstacles:
        position = obstacle.position_at(time_s)
        try:
            s, l = project_to_lane(lane, position)
        except Exception:
            continue
        projected.append((obstacle, float(s), float(l)))
    return projected


def path_obstacle_cost(
    *,
    lane,
    s: float,
    l: float,
    ego_length: float,
    ego_width: float,
    obstacles: list[ObstacleState],
    time_s: float,
    collision_buffer: float = 0.5,
    risk_distance: float = 2.0,
) -> tuple[bool, float]:
    """Return (collision, soft risk cost) in the target reference-line frame."""
    collision = False
    risk_cost = 0.0
    for obstacle, obs_s, obs_l in project_obstacles(obstacles, lane, time_s):
        half_s = 0.5 * (float(ego_length) + obstacle.length) + collision_buffer
        half_l = 0.5 * (float(ego_width) + obstacle.width) + 0.25
        delta_s = abs(float(s) - obs_s)
        delta_l = abs(float(l) - obs_l)
        longitudinal_clearance = delta_s - half_s
        lateral_clearance = delta_l - half_l
        if longitudinal_clearance <= 0.0 and lateral_clearance <= 0.0:
            collision = True
            risk_cost += 1.0e8
            continue
        dx = max(0.0, longitudinal_clearance)
        dy = max(0.0, lateral_clearance)
        clearance = float(np.hypot(dx, dy))
        if clearance < risk_distance:
            z = np.clip((risk_distance - clearance) * 2.0, -40.0, 40.0)
            risk_cost += 20.0 / (1.0 + np.exp(-z))
    return collision, risk_cost


def build_st_boundaries(
    *,
    lane,
    path_s: np.ndarray,
    path_l: np.ndarray,
    path_u: np.ndarray,
    s0: float,
    ego_length: float,
    ego_width: float,
    obstacles: list[ObstacleState],
    times: np.ndarray,
    buffer_m: float = 2.0,
) -> list[dict]:
    """Build conservative Apollo-style ST occupancy bands for path-overlapping actors."""
    if len(path_s) < 2:
        return []
    boundaries = []
    for obstacle in obstacles:
        lower, upper, active = [], [], []
        for t in times:
            try:
                obs_s, obs_l = project_to_lane(lane, obstacle.position_at(float(t)))
            except Exception:
                continue
            if obs_s < s0 - 0.5 * (ego_length + obstacle.length):
                continue
            if obs_s < path_s[0] or obs_s > path_s[-1]:
                continue
            path_l_at_obs = float(np.interp(obs_s, path_s, path_l))
            lateral_gap = abs(path_l_at_obs - obs_l)
            lateral_overlap = lateral_gap <= 0.5 * (ego_width + obstacle.width) + 0.4
            if not lateral_overlap:
                continue
            center_u = float(np.interp(obs_s, path_s, path_u))
            half_gap = 0.5 * (ego_length + obstacle.length) + float(buffer_m)
            lower.append(max(0.0, center_u - half_gap))
            upper.append(max(0.0, center_u + half_gap))
            active.append(float(t))
        if active:
            boundaries.append({
                "time_s": np.asarray(active, dtype=np.float64),
                "lower_s": np.asarray(lower, dtype=np.float64),
                "upper_s": np.asarray(upper, dtype=np.float64),
                "source": obstacle.source,
            })
    return boundaries


def st_bounds_at(boundaries: list[dict], time_s: float, path_length: float):
    """Return the most restrictive lower/upper longitudinal bounds at time t."""
    lower = 0.0
    upper = float(path_length)
    for boundary in boundaries:
        times = boundary["time_s"]
        if time_s < times[0] - 1e-8 or time_s > times[-1] + 1e-8:
            continue
        lo = float(np.interp(time_s, times, boundary["lower_s"]))
        hi = float(np.interp(time_s, times, boundary["upper_s"]))
        # A conservative FOLLOW/STOP interpretation: do not enter the occupied
        # interval. Overtake is only possible when the lateral path is disjoint.
        upper = min(upper, lo)
        lower = max(lower, 0.0)
        if hi <= 0.0:
            upper = 0.0
    return lower, max(lower, upper)

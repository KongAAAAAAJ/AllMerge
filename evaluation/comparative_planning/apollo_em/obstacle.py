"""Lightweight dynamic-obstacle snapshots and Frenet ST boundaries.

This replaces Apollo's Perception/Prediction/PathObstacle data plumbing while
retaining the obstacle occupancy concepts used by r3.0 DP path and ST search.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import project_points
from .errors import SpeedPlanningError


@dataclass(frozen=True)
class ObstacleState:
    position: np.ndarray
    velocity: np.ndarray
    heading: float
    length: float
    width: float
    source: str = "background"

    trajectory_time: np.ndarray | None = None
    trajectory_xy: np.ndarray | None = None
    trajectory_heading: np.ndarray | None = None
    planned_predecessor: bool = False

    def positions_at(self, times):
        times = np.asarray(times, dtype=float)
        if self.trajectory_time is None:
            return self.position + times[..., None] * self.velocity
        return np.stack([np.interp(times, self.trajectory_time, self.trajectory_xy[:,i]) for i in range(2)], axis=-1)

    def position_at(self, time_s):
        return self.positions_at(time_s)

    def headings_at(self, times):
        if self.trajectory_time is None:
            return np.full_like(times, self.heading, dtype=float)
        return np.interp(times, self.trajectory_time, np.unwrap(self.trajectory_heading))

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
        obstacles.append(
            ObstacleState(
                position=position.copy(),
                velocity=_vehicle_velocity(other),
                heading=float(getattr(other, "heading", 0.0)),
                length=float(getattr(other, "LENGTH", 12.0)),
                width=float(getattr(other, "WIDTH", 2.5)),
                source="controlled" if any(other is v for v in env.controlled_vehicles) else "background",
            )
        )
    return obstacles


def projected_obstacle_arrays(obstacles, lane, times):
    return np.stack([project_points(lane, o.positions_at(times)) for o in obstacles], axis=1) if obstacles else np.empty((len(times),0,2))


def build_st_boundaries(*, lane, path_s, path_l, path_u, ego_length,
                        ego_width, obstacles, times, buffer_m=2.0, predecessor_gap_m=5.0):
    """Signed occupied ST intervals, including actors initially behind ego.

    Split disjoint lateral-overlap periods instead of interpolating across gaps.
    """
    boundaries = []
    for obstacle in obstacles:
        obs_s, obs_l = project_points(lane, obstacle.positions_at(times)).T
        ref_l = np.interp(obs_s, path_s, path_l)
        center_u = np.interp(obs_s, path_s, path_u)
        center_u += np.minimum(obs_s-path_s[0], 0.) + np.maximum(obs_s-path_s[-1], 0.)
        ref_heading = np.asarray([lane.heading_at(float(x)) for x in obs_s])
        angle = obstacle.headings_at(times)-ref_heading
        obs_half_s = (obstacle.length*np.abs(np.cos(angle)) + obstacle.width*np.abs(np.sin(angle)))/2
        obs_half_l = (obstacle.width*np.abs(np.cos(angle)) + obstacle.length*np.abs(np.sin(angle)))/2
        gap_buffer = max(buffer_m,predecessor_gap_m) if obstacle.planned_predecessor else buffer_m
        half_gap = ego_length/2 + obs_half_s + gap_buffer
        lo, hi = center_u-half_gap, center_u+half_gap
        active = (np.abs(ref_l-obs_l) <= ego_width/2+obs_half_l+0.4) & (hi >= 0.) & (lo <= path_u[-1])
        indices = np.flatnonzero(active)
        for run in np.split(indices, np.flatnonzero(np.diff(indices)>1)+1):
            if run.size:
                boundaries.append(dict(time_s=times[run], lower_s=lo[run], upper_s=hi[run], source=obstacle.source))
    return boundaries


def st_intervals_at(boundaries, time_s):
    return [(float(np.interp(time_s,b['time_s'],b['lower_s'])),
             float(np.interp(time_s,b['time_s'],b['upper_s'])), b['source'])
            for b in boundaries if b['time_s'][0]-1e-8 <= time_s <= b['time_s'][-1]+1e-8]


def st_corridor(boundaries, times, dp_time, dp_s, path_length):
    """One convex corridor from the DP-selected side of each occupied band."""
    lower = np.zeros(len(times)); upper = np.full(len(times), path_length, dtype=float)
    for b in boundaries:
        bt = b['time_s']; reference = np.interp(bt,dp_time,dp_s)
        below = np.all(reference <= b['lower_s']+1e-7)
        above = np.all(reference >= b['upper_s']-1e-7)
        if not (below or above):
            raise SpeedPlanningError('st_corridor', 'DP crosses an ST occupancy band')
        mask = (times >= bt[0]-1e-8) & (times <= bt[-1]+1e-8)
        if below:
            upper[mask] = np.minimum(upper[mask],np.interp(times[mask],bt,b['lower_s']))
        else:
            lower[mask] = np.maximum(lower[mask],np.interp(times[mask],bt,b['upper_s']))
    if np.any(lower > upper):
        raise SpeedPlanningError('st_corridor', 'Empty DP-selected ST corridor')
    return lower, upper

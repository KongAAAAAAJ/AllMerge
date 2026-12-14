"""Geometry primitives for the minimal Apollo EM planner port.

The routines follow Apollo r3.0's Frenet-frame DP path formulation and quintic
polynomial boundary conditions.  The environment-specific reference-line
operations are delegated to AllMerge lane objects.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def wrap_angle(angle: float) -> float:
    return float(math.atan2(math.sin(float(angle)), math.cos(float(angle))))


def clamp(value: float, lower: float, upper: float) -> float:
    return float(min(max(float(value), float(lower)), float(upper)))


def quintic_coefficients(
    start_l: float,
    start_dl: float,
    start_ddl: float,
    end_l: float,
    end_dl: float,
    end_ddl: float,
    length: float,
) -> np.ndarray:
    """Return [a0..a5] for a quintic satisfying endpoint l, dl and ddl."""
    length = float(length)
    if length <= 1e-6:
        raise ValueError("Quintic segment length must be positive")
    a0 = float(start_l)
    a1 = float(start_dl)
    a2 = 0.5 * float(start_ddl)
    matrix = np.asarray(
        [
            [length**3, length**4, length**5],
            [3 * length**2, 4 * length**3, 5 * length**4],
            [6 * length, 12 * length**2, 20 * length**3],
        ],
        dtype=np.float64,
    )
    rhs = np.asarray(
        [
            float(end_l) - a0 - a1 * length - a2 * length**2,
            float(end_dl) - a1 - 2 * a2 * length,
            float(end_ddl) - 2 * a2,
        ],
        dtype=np.float64,
    )
    tail = np.linalg.solve(matrix, rhs)
    return np.asarray([a0, a1, a2, *tail], dtype=np.float64)


def evaluate_polynomial(coefficients, x, derivative: int = 0):
    """Evaluate a power-basis polynomial or one of its derivatives."""
    coeff = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    values = np.asarray(x, dtype=np.float64)
    if derivative < 0:
        raise ValueError("derivative must be non-negative")
    if derivative >= coeff.size:
        result = np.zeros_like(values, dtype=np.float64)
    else:
        derived = coeff.copy()
        for _ in range(derivative):
            derived = np.asarray([i * derived[i] for i in range(1, len(derived))])
        result = np.polynomial.polynomial.polyval(values, derived)
    return float(result) if np.ndim(x) == 0 else result


def lane_curvature(lane, s: float, ds: float = 0.5) -> float:
    """Estimate reference-line curvature from the lane heading function."""
    lo = max(0.0, float(s) - ds)
    hi = min(float(lane.length), float(s) + ds)
    if hi - lo < 1e-6:
        return 0.0
    dtheta = wrap_angle(float(lane.heading_at(hi)) - float(lane.heading_at(lo)))
    return dtheta / (hi - lo)


def project_to_lane(lane, point) -> tuple[float, float]:
    s, l = lane.local_coordinates(np.asarray(point, dtype=np.float64))
    return float(s), float(l)


def frenet_to_world(lane, s: float, l: float) -> np.ndarray:
    return np.asarray(lane.position(float(s), float(l)), dtype=np.float64).reshape(2)


def frenet_heading(lane, s: float, l: float, dl: float) -> float:
    kappa = lane_curvature(lane, s)
    denominator = 1.0 - kappa * float(l)
    return wrap_angle(float(lane.heading_at(float(s))) + math.atan2(float(dl), denominator))


def project_points(lane, points):
    """Vectorized versions of AllMerge Straight/Sine/Circular local_coordinates."""
    points = np.asarray(points, dtype=float)
    kind = type(lane).__name__
    if kind == "CircularLane":
        delta = points - lane.center
        angle = np.arctan2(delta[..., 1], delta[..., 0]) - lane.start_phase
        angle = (angle + np.pi) % (2 * np.pi) - np.pi
        return np.stack((lane.direction * angle * lane.radius,
                         lane.direction * (lane.radius - np.linalg.norm(delta, axis=-1))), axis=-1)
    if kind in ("StraightLane", "SineLane"):
        delta = points - lane.start
        s = delta @ lane.direction
        l = delta @ lane.direction_lateral
        if kind == "SineLane":
            l = l - lane.amplitude * np.sin(lane.pulsation * s + lane.phase)
        return np.stack((s, l), axis=-1)
    return np.asarray([lane.local_coordinates(p) for p in points.reshape(-1, 2)]).reshape(points.shape)


def points_on_drivable_road(env, points, margin=0.0):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    inside = np.zeros(len(points), dtype=bool)
    for lane in env.road.network.lanes_dict().values():
        s, l = project_points(lane, points).T
        if type(lane).__name__ in ("StraightLane", "SineLane", "CircularLane"):
            half = lane.width / 2
        else:
            half = np.asarray([lane.width_at(x) for x in s]) / 2
        inside |= (s >= 0) & (s <= lane.length) & (np.abs(l) <= np.maximum(0, half-margin))
        if inside.all():
            break
    return inside


def is_point_on_drivable_road(env, point, margin=0.0):
    return bool(points_on_drivable_road(env, [point], margin)[0])


def lane_positions(lane, s, l):
    s, l = np.broadcast_arrays(s, l)
    kind = type(lane).__name__
    if kind == "CircularLane":
        phi = lane.direction * s / lane.radius + lane.start_phase
        return lane.center + (lane.radius - l * lane.direction)[..., None] * np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    if kind in ("StraightLane", "SineLane"):
        if kind == "SineLane":
            l = l + lane.amplitude * np.sin(lane.pulsation * s + lane.phase)
        return lane.start + s[..., None] * lane.direction + l[..., None] * lane.direction_lateral
    return np.asarray([lane.position(float(a), float(b)) for a,b in zip(s.flat,l.flat)]).reshape(s.shape+(2,))

def cumulative_distance(xy: Iterable) -> np.ndarray:
    points = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    if len(points) == 1:
        return np.zeros(1, dtype=np.float64)
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))

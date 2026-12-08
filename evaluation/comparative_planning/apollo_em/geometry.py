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


def is_point_on_drivable_road(env, point, margin: float = 0.0) -> bool:
    """Check a point against the union of AllMerge lane surfaces."""
    p = np.asarray(point, dtype=np.float64).reshape(2)
    try:
        lanes = env.road.network.lanes_dict().values()
    except Exception:
        return True
    for lane in lanes:
        try:
            s, l = lane.local_coordinates(p)
            s, l = float(s), float(l)
            if 0.0 <= s <= float(lane.length):
                half = float(lane.width_at(s)) * 0.5
                if abs(l) <= max(0.0, half - float(margin)):
                    return True
        except Exception:
            continue
    return False


def cumulative_distance(xy: Iterable) -> np.ndarray:
    points = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    if len(points) == 1:
        return np.zeros(1, dtype=np.float64)
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))

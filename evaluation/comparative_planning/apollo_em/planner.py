"""Minimal Apollo EM path-speed planner assembled from three core algorithms."""
from __future__ import annotations

import numpy as np

from .geometry import cumulative_distance
from .path_dp import ApolloDpPathPlanner
from .speed_dp import ApolloDpSpeedPlanner
from .speed_qp import ApolloSplineQpSpeedPlanner


class ApolloEMPlanner:
    """AllMerge-facing planner preserving Apollo r3.0's DP/DP/QP core."""

    def __init__(self, config: dict | None = None):
        config = dict(config or {})
        self.horizon_s = float(config.get("planning_horizon_s", 4.0))
        self.output_dt_s = float(config.get("output_dt_s", 0.1))
        self.path_planner = ApolloDpPathPlanner(config.get("path", {}))
        self.speed_dp = ApolloDpSpeedPlanner(config.get("speed_dp", {}))
        self.speed_qp = ApolloSplineQpSpeedPlanner(config.get("speed_qp", {}))
        if self.horizon_s <= 0 or self.output_dt_s <= 0:
            raise ValueError("Apollo EM horizon and output dt must be positive")

    def plan(self, *, env, ego, lane, target_lane_index, obstacles) -> dict:
        path = self.path_planner.plan(
            env=env,
            ego=ego,
            lane=lane,
            target_lane_index=target_lane_index,
            obstacles=obstacles,
        )
        dp_speed = self.speed_dp.plan(
            env=env,
            ego=ego,
            lane=lane,
            path=path,
            obstacles=obstacles,
        )
        initial_accel = float(np.asarray(
            getattr(ego, "measured_acceleration", [0.0, 0.0]), dtype=np.float64
        ).reshape(-1)[0])
        qp_speed = self.speed_qp.plan(
            dp_speed=dp_speed,
            path_length=float(path["path_length_m"]),
            initial_speed=max(0.0, float(getattr(ego, "speed", 0.0))),
            initial_accel=initial_accel,
            boundaries=dp_speed["st_boundaries"],
        )

        time_grid = np.arange(
            self.output_dt_s,
            self.horizon_s + 0.5 * self.output_dt_s,
            self.output_dt_s,
            dtype=np.float64,
        )
        if time_grid.size != int(round(self.horizon_s / self.output_dt_s)):
            raise RuntimeError("Apollo EM output grid must be an integer number of samples")
        relative_s = np.interp(time_grid, qp_speed["time_s"], qp_speed["s_m"])
        speed = np.interp(time_grid, qp_speed["time_s"], qp_speed["speed_mps"])
        accel = np.interp(time_grid, qp_speed["time_s"], qp_speed["accel_mps2"])
        path_s = np.interp(relative_s, path["path_u"], path["path_s"])
        path_l = np.interp(relative_s, path["path_u"], path["path_l"])
        path_dl = np.interp(relative_s, path["path_u"], path["path_dl"])
        path_heading = np.interp(
            relative_s, path["path_u"], np.unwrap(np.asarray(path["heading"], dtype=np.float64))
        )
        path_heading = np.arctan2(np.sin(path_heading), np.cos(path_heading))
        xy = np.stack([
            np.asarray(lane.position(float(s), float(l)), dtype=np.float64).reshape(2)
            for s, l in zip(path_s, path_l)
        ], axis=0)
        # Recompute heading from the DP path reference; this is preferable to
        # finite-differencing the resampled XY points at very low speed.
        heading = path_heading.astype(np.float64, copy=True)
        if not np.isfinite(xy).all() or not np.isfinite(speed).all():
            raise RuntimeError("Apollo EM planner produced non-finite trajectory values")
        return {
            "time_s": time_grid,
            "xy": xy,
            "heading": heading,
            "speed_mps": np.maximum(speed, 0.0),
            "accel_mps2": accel,
            "path_s": path_s,
            "path_l": path_l,
            "path_u": relative_s,
            "source": "Apollo-EM-DP-Path-DP-ST-QP-Spline-ST",
            "diagnostics": {
                "path_dp": path["dp_path_cost"],
                "path_layers": path["sample_layers"],
                "path_nodes": path["sample_nodes"],
                "speed_dp_status": dp_speed["dp_status"],
                "speed_dp_fallback": bool(dp_speed["dp_fallback"]),
                "speed_dp_cost": dp_speed["dp_cost"],
                "speed_qp_solved": bool(qp_speed["qp_solved"]),
                "speed_qp_solver": qp_speed["qp_solver"],
                "speed_qp_fallback": qp_speed["qp_fallback"],
                "target_lane_change": bool(path["is_change_lane"]),
                "path_length_m": float(path["path_length_m"]),
            },
        }

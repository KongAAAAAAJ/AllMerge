"""Apollo r3.0-style DP speed search on an ST graph.

The time/longitudinal grid, predecessor backtracking, acceleration/jerk
feasibility and obstacle/speed/comfort costs follow Apollo's DpStGraph and
DpStCost.  ST boundaries are generated directly from AllMerge vehicle states.
"""
from __future__ import annotations

import math

import numpy as np

from .obstacle import build_st_boundaries, st_bounds_at


class ApolloDpSpeedPlanner:
    DEFAULTS = {
        "total_time_s": 4.0,
        "matrix_dimension_s": 150,
        "matrix_dimension_t": 9,
        "max_speed_mps": 33.0,
        "max_acceleration_mps2": 3.0,
        "max_deceleration_mps2": -4.0,
        "speed_weight": 0.0,
        "accel_weight": 10.0,
        "jerk_weight": 10.0,
        "obstacle_weight": 1.0,
        "default_obstacle_cost": 1.0e3,
        "default_speed_cost": 1.0e3,
        "exceed_speed_penalty": 10.0,
        "low_speed_penalty": 10.0,
        "accel_penalty": 1.0,
        "decel_penalty": 1.0,
        "positive_jerk_coeff": 1.0,
        "negative_jerk_coeff": 1.0,
        "obstacle_follow_time_s": 3.0,
        "obstacle_follow_buffer_m": 20.0,
        "st_boundary_buffer_m": 2.0,
    }

    def __init__(self, config: dict | None = None):
        self.config = dict(self.DEFAULTS)
        if config:
            self.config.update(config)

    def _accel_cost(self, accel: float, dt: float) -> float:
        cfg = self.config
        accel_sq = float(accel) ** 2
        if accel > 0.0:
            cost = float(cfg["accel_penalty"]) * accel_sq
        else:
            cost = float(cfg["decel_penalty"]) * accel_sq
        max_acc = float(cfg["max_acceleration_mps2"])
        max_dec = float(cfg["max_deceleration_mps2"])
        cost += accel_sq * float(cfg["decel_penalty"]) ** 2 / (
            1.0 + math.exp(float(np.clip(accel - max_dec, -40.0, 40.0)))
        )
        cost += accel_sq * float(cfg["accel_penalty"]) ** 2 / (
            1.0 + math.exp(float(np.clip(-(accel - max_acc), -40.0, 40.0)))
        )
        return cost * dt * float(cfg["accel_weight"])

    def _jerk_cost(self, jerk: float, dt: float) -> float:
        coeff = float(
            self.config["positive_jerk_coeff"] if jerk > 0.0
            else self.config["negative_jerk_coeff"]
        )
        return coeff * float(jerk) ** 2 * dt * float(self.config["jerk_weight"])

    def _speed_cost(self, speed: float, speed_limit: float, dt: float) -> float:
        speed_limit = max(float(speed_limit), 0.1)
        det_speed = (float(speed) - speed_limit) / speed_limit
        if det_speed > 0.0:
            return (
                float(self.config["exceed_speed_penalty"])
                * float(self.config["default_speed_cost"])
                * abs(float(speed) ** 2) * dt
            )
        if det_speed < 0.0:
            return (
                float(self.config["low_speed_penalty"])
                * float(self.config["default_speed_cost"])
                * -det_speed * dt
            )
        return 0.0

    def _obstacle_cost(self, s: float, speed: float, t: float, boundaries, path_length: float, dt: float) -> float:
        lower, upper = st_bounds_at(boundaries, t, path_length)
        if s < lower - 1e-6 or s > upper + 1e-6:
            return float("inf")
        # Apollo's DP ST cost penalizes states that approach an obstacle from
        # behind and states that pass too close after its boundary.
        follow_len = max(0.0, speed) * float(self.config["obstacle_follow_time_s"])
        cost = 0.0
        if s + follow_len >= upper:
            cost += float(self.config["obstacle_weight"]) * float(self.config["default_obstacle_cost"]) * (
                s + follow_len - upper
            ) ** 2
        return cost * dt

    def plan(self, *, env, ego, lane, path: dict, obstacles) -> dict:
        cfg = self.config
        horizon = float(cfg["total_time_s"])
        n_t = max(3, int(cfg["matrix_dimension_t"]))
        n_s = max(20, int(cfg["matrix_dimension_s"]))
        times = np.linspace(0.0, horizon, n_t, dtype=np.float64)
        dt = float(times[1] - times[0])
        path_s = np.asarray(path["path_s"], dtype=np.float64)
        path_l = np.asarray(path["path_l"], dtype=np.float64)
        path_u = np.asarray(path["path_u"], dtype=np.float64)
        s0 = float(path_s[0])
        path_length = float(path_u[-1])
        initial_speed = max(0.0, float(getattr(ego, "speed", 0.0)))
        initial_accel = float(np.asarray(getattr(ego, "measured_acceleration", [0.0, 0.0]))[0])
        s_max = min(path_length, max(initial_speed * horizon + 0.5 * float(cfg["max_acceleration_mps2"]) * horizon**2, 10.0))
        s_max = max(min(s_max, path_length), min(path_length, max(10.0, initial_speed * horizon * 0.55)))
        s_grid = np.linspace(0.0, s_max, n_s, dtype=np.float64)
        ds = float(s_grid[1] - s_grid[0])
        boundaries = build_st_boundaries(
            lane=lane,
            path_s=path_s,
            path_l=path_l,
            path_u=path_u,
            s0=s0,
            ego_length=float(getattr(ego, "LENGTH", 12.0)),
            ego_width=float(getattr(ego, "WIDTH", 2.5)),
            obstacles=list(obstacles),
            times=np.linspace(0.0, horizon, max(2, int(round(horizon / 0.25)) + 1)),
            buffer_m=float(cfg["st_boundary_buffer_m"]),
        )

        costs = np.full((n_t, n_s), np.inf, dtype=np.float64)
        predecessor = np.full((n_t, n_s), -1, dtype=np.int32)
        costs[0, 0] = 0.0
        max_acc = float(cfg["max_acceleration_mps2"])
        min_acc = float(cfg["max_deceleration_mps2"])
        max_speed = float(cfg["max_speed_mps"])

        for ti in range(1, n_t):
            t = float(times[ti])
            for ri, s_curr in enumerate(s_grid):
                obs_cost = self._obstacle_cost(float(s_curr), initial_speed, t, boundaries, path_length, dt)
                if not np.isfinite(obs_cost):
                    continue
                # Restrict predecessor candidates by the reachable speed range.
                max_delta_s = max_speed * dt * 1.20
                r_min = max(0, int(math.floor((s_curr - max_delta_s) / ds)))
                r_max = min(n_s - 1, ri)
                best_cost = np.inf
                best_prev = -1
                for rp in range(r_min, r_max + 1):
                    prev_cost = costs[ti - 1, rp]
                    if not np.isfinite(prev_cost):
                        continue
                    s_prev = float(s_grid[rp])
                    speed = (float(s_curr) - s_prev) / dt
                    if speed < -1e-8 or speed > max_speed * 1.2:
                        continue
                    if ti == 1:
                        accel = (speed - initial_speed) / dt
                        if accel < min_acc or accel > max_acc:
                            continue
                        jerk = (accel - initial_accel) / dt
                    else:
                        rpp = int(predecessor[ti - 1, rp])
                        if rpp < 0:
                            continue
                        s_prevprev = float(s_grid[rpp])
                        accel = (float(s_curr) - 2.0 * s_prev + s_prevprev) / (dt * dt)
                        if accel < min_acc or accel > max_acc:
                            continue
                        if ti == 2:
                            speed_prev = (s_prev - s_prevprev) / dt
                            accel_prev = (speed_prev - initial_speed) / dt
                            jerk = (accel - accel_prev) / dt
                        else:
                            rppp = int(predecessor[ti - 2, rpp])
                            if rppp < 0:
                                continue
                            s_prevprevprev = float(s_grid[rppp])
                            jerk = (
                                float(s_curr) - 3.0 * s_prev + 3.0 * s_prevprev - s_prevprevprev
                            ) / (dt**3)
                    edge_cost = (
                        self._speed_cost(speed, max_speed, dt)
                        + self._accel_cost(accel, dt)
                        + self._jerk_cost(jerk, dt)
                        + obs_cost
                    )
                    candidate = float(prev_cost) + float(edge_cost)
                    if candidate < best_cost:
                        best_cost = candidate
                        best_prev = rp
                if best_prev >= 0:
                    costs[ti, ri] = best_cost
                    predecessor[ti, ri] = best_prev

        valid_final = np.flatnonzero(np.isfinite(costs[-1]))
        selected_t = n_t - 1
        if valid_final.size == 0:
            # Apollo's optimizer has explicit fallback paths.  For this minimal
            # port, use a bounded emergency-deceleration profile if the coarse
            # DP lattice cannot connect to the final time column.
            t_out = np.arange(0.0, horizon + 1e-9, 0.1)
            a = min(0.0, min_acc)
            v_out = np.maximum(0.0, initial_speed + a * t_out)
            s_out = initial_speed * t_out + 0.5 * a * t_out**2
            s_out = np.maximum.accumulate(np.clip(s_out, 0.0, path_length))
            return {
                "time_s": t_out,
                "s_m": s_out,
                "speed_mps": v_out,
                "accel_mps2": np.gradient(v_out, t_out) if len(t_out) > 1 else np.zeros_like(v_out),
                "st_boundaries": boundaries,
                "dp_cost": None,
                "dp_fallback": True,
                "dp_status": "no_feasible_terminal_node_emergency_deceleration",
            }

        best_row = int(valid_final[np.argmin(costs[-1, valid_final])])
        rows = [best_row]
        for ti in range(selected_t, 0, -1):
            best_row = int(predecessor[ti, best_row])
            if best_row < 0:
                break
            rows.append(best_row)
        rows.reverse()
        if len(rows) != n_t:
            raise RuntimeError("Apollo DP ST predecessor chain is incomplete")
        coarse_s = s_grid[np.asarray(rows, dtype=np.int64)]
        coarse_speed = np.gradient(coarse_s, times, edge_order=1)
        coarse_accel = np.gradient(coarse_speed, times, edge_order=1)
        return {
            "time_s": times,
            "s_m": coarse_s,
            "speed_mps": np.maximum(coarse_speed, 0.0),
            "accel_mps2": coarse_accel,
            "st_boundaries": boundaries,
            "dp_cost": float(costs[-1, rows[-1]]),
            "dp_fallback": False,
            "dp_status": "solved",
        }

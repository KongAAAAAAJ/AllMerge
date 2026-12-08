"""Apollo r3.0 piecewise-quintic spline QP speed optimizer.

The polynomial basis, C3 knot continuity, cruise-reference kernel, integral
acceleration/jerk kernels, monotonicity, ST position, speed and acceleration
constraints follow Apollo's Spline1dGenerator/QpSplineStGraph formulation.
The QP is solved with the project's existing OSQP dependency when available;
SciPy SLSQP is a dependency-light fallback for development/test environments.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize

from .obstacle import st_bounds_at


class ApolloSplineQpSpeedPlanner:
    DEFAULTS = {
        "total_time_s": 4.0,
        "number_of_discrete_graph_t": 4,
        "spline_order": 5,
        "accel_kernel_weight": 1000.0,
        "jerk_kernel_weight": 1000.0,
        "cruise_weight": 0.3,
        "regularization_weight": 0.1,
        "init_accel_weight": 5.0e4,
        "max_speed_mps": 33.0,
        "preferred_max_acceleration_mps2": 2.5,
        "preferred_min_deceleration_mps2": -3.3,
        "max_acceleration_mps2": 3.0,
        "min_deceleration_mps2": -4.0,
        "output_dt_s": 0.1,
        "solver_eps_abs": 1.0e-4,
        "solver_eps_rel": 1.0e-4,
        "solver_max_iter": 10000,
    }

    def __init__(self, config: dict | None = None):
        self.config = dict(self.DEFAULTS)
        if config:
            self.config.update(config)

    @staticmethod
    def _basis(t: float, knots: np.ndarray, order: int, derivative: int = 0) -> np.ndarray:
        nseg = len(knots) - 1
        nvar = nseg * (order + 1)
        row = np.zeros(nvar, dtype=np.float64)
        seg = int(np.searchsorted(knots[1:], float(t), side="right"))
        seg = min(max(seg, 0), nseg - 1)
        tau = float(np.clip(float(t) - knots[seg], 0.0, knots[seg + 1] - knots[seg]))
        for power in range(derivative, order + 1):
            factor = 1.0
            for value in range(derivative):
                factor *= power - value
            row[seg * (order + 1) + power] = factor * tau ** (power - derivative)
        return row

    @staticmethod
    def _integral_derivative_kernel(order: int, segment_length: float, derivative: int) -> np.ndarray:
        n = order + 1
        kernel = np.zeros((n, n), dtype=np.float64)
        h = float(segment_length)
        for r in range(derivative, n):
            fr = 1.0
            for value in range(derivative):
                fr *= r - value
            for c in range(derivative, n):
                fc = 1.0
                for value in range(derivative):
                    fc *= c - value
                exponent = r + c - 2 * derivative + 1
                kernel[r, c] = fr * fc * h**exponent / exponent
        return kernel

    def _build_objective(self, knots, eval_times, path_length, initial_accel):
        cfg = self.config
        order = int(cfg["spline_order"])
        nseg = len(knots) - 1
        nvar = nseg * (order + 1)
        P = np.zeros((nvar, nvar), dtype=np.float64)
        q = np.zeros(nvar, dtype=np.float64)
        for seg in range(nseg):
            offset = seg * (order + 1)
            h = float(knots[seg + 1] - knots[seg])
            for derivative, key in ((2, "accel_kernel_weight"), (3, "jerk_kernel_weight")):
                weight = float(cfg[key])
                P[offset:offset + order + 1, offset:offset + order + 1] += (
                    2.0 * weight * self._integral_derivative_kernel(order, h, derivative)
                )
        cruise_weight = float(cfg["cruise_weight"]) * float(cfg["total_time_s"]) / max(1, len(eval_times))
        for t in eval_times:
            basis = self._basis(float(t), knots, order, 0)
            P += 2.0 * cruise_weight * np.outer(basis, basis)
            q += -2.0 * cruise_weight * float(path_length) * basis
        # Apollo's init_jerk_kernel_weight term anchors the initial second
        # derivative to the measured acceleration.
        accel_basis = self._basis(0.0, knots, order, 2)
        init_weight = float(cfg["init_accel_weight"])
        P += 2.0 * init_weight * np.outer(accel_basis, accel_basis)
        q += -2.0 * init_weight * float(initial_accel) * accel_basis
        P += 2.0 * float(cfg["regularization_weight"]) * np.eye(nvar)
        P = 0.5 * (P + P.T)
        return P, q

    def _build_constraints(self, *, knots, eval_times, path_length, boundaries, speed_limit,
                           accel_lower, accel_upper):
        cfg = self.config
        order = int(cfg["spline_order"])
        nseg = len(knots) - 1
        nvar = nseg * (order + 1)
        rows, lower, upper = [], [], []

        def add(row, lo, hi):
            rows.append(np.asarray(row, dtype=np.float64))
            lower.append(float(lo))
            upper.append(float(hi))

        # Initial state: s(0)=0 and ds/dt(0)=v0 are added by caller.
        # C3 continuity across piecewise quintic segments, as in
        # Spline1dConstraint::AddThirdDerivativeSmoothConstraint().
        for knot_index in range(1, nseg):
            t = float(knots[knot_index])
            left = self._basis(t - 1e-9, knots, order, 0)
            right = self._basis(t, knots, order, 0)
            # At the exact knot the generic basis selects the right segment;
            # build the left segment endpoint basis explicitly.
            left = np.zeros(nvar, dtype=np.float64)
            left_offset = (knot_index - 1) * (order + 1)
            h = float(knots[knot_index] - knots[knot_index - 1])
            for d in range(order + 1):
                left[left_offset + d] = h**d
            for derivative in range(4):
                left_row = np.zeros(nvar, dtype=np.float64)
                right_row = np.zeros(nvar, dtype=np.float64)
                for power in range(derivative, order + 1):
                    factor = 1.0
                    for value in range(derivative):
                        factor *= power - value
                    left_row[left_offset + power] = factor * h ** (power - derivative)
                    right_row[knot_index * (order + 1) + power] = factor * 0.0 ** (power - derivative)
                    if power == derivative:
                        right_row[knot_index * (order + 1) + power] = factor
                add(left_row - right_row, 0.0, 0.0)

        # Monotonicity: s(t_i)-s(t_{i-1}) >= 0.
        previous = self._basis(float(eval_times[0]), knots, order, 0)
        for t in eval_times[1:]:
            current = self._basis(float(t), knots, order, 0)
            add(current - previous, 0.0, np.inf)
            previous = current

        for t in eval_times:
            lower_s, upper_s = st_bounds_at(boundaries, float(t), float(path_length))
            add(self._basis(float(t), knots, order, 0), lower_s, upper_s)
            add(self._basis(float(t), knots, order, 1), 0.0, float(speed_limit))
            add(self._basis(float(t), knots, order, 2), float(accel_lower), float(accel_upper))
        return np.vstack(rows), np.asarray(lower), np.asarray(upper)

    def _solve_osqp(self, P, q, A, lower, upper):
        try:
            import osqp
            from scipy import sparse
        except Exception:
            return None, "osqp_unavailable"
        solver = osqp.OSQP()
        solver.setup(
            P=sparse.csc_matrix(np.triu(P)),
            q=q,
            A=sparse.csc_matrix(A),
            l=lower,
            u=upper,
            verbose=False,
            eps_abs=float(self.config["solver_eps_abs"]),
            eps_rel=float(self.config["solver_eps_rel"]),
            max_iter=int(self.config["solver_max_iter"]),
            polishing=True,
        )
        result = solver.solve()
        status = str(result.info.status).lower()
        if result.x is None or "solved" not in status:
            return None, f"osqp_{status}"
        return np.asarray(result.x, dtype=np.float64), f"osqp_{status}"

    @staticmethod
    def _solve_scipy(P, q, A, lower, upper, x0):
        # Find a feasible point first.  This materially improves SLSQP
        # robustness for tight ST obstacle boundaries and C3 spline equalities.
        equality = np.isfinite(lower) & np.isfinite(upper) & np.isclose(lower, upper, atol=1e-10)
        upper_mask = np.isfinite(upper) & ~equality
        lower_mask = np.isfinite(lower) & ~equality
        a_ub_parts, b_ub_parts = [], []
        if np.any(upper_mask):
            a_ub_parts.append(A[upper_mask])
            b_ub_parts.append(upper[upper_mask])
        if np.any(lower_mask):
            a_ub_parts.append(-A[lower_mask])
            b_ub_parts.append(-lower[lower_mask])
        a_ub = np.vstack(a_ub_parts) if a_ub_parts else None
        b_ub = np.concatenate(b_ub_parts) if b_ub_parts else None
        a_eq = A[equality] if np.any(equality) else None
        b_eq = lower[equality] if np.any(equality) else None
        def is_feasible(candidate):
            value = A @ candidate
            lower_ok = np.all(~np.isfinite(lower) | (value >= lower - 1e-6))
            upper_ok = np.all(~np.isfinite(upper) | (value <= upper + 1e-6))
            return bool(lower_ok and upper_ok)

        feasible = None
        if is_feasible(np.asarray(x0, dtype=np.float64)):
            start = np.asarray(x0, dtype=np.float64)
            start_kind = "initial_guess"
        else:
            feasible = linprog(
                np.zeros(P.shape[0], dtype=np.float64),
                A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                bounds=[(None, None)] * P.shape[0], method="highs",
            )
            start = np.asarray(feasible.x, dtype=np.float64) if feasible.success else np.asarray(x0, dtype=np.float64)
            start_kind = "linear_program_feasible_start" if feasible.success else "unverified_initial_guess"
        equality_rows = np.isfinite(lower) & np.isfinite(upper) & np.isclose(lower, upper, atol=1e-10)
        constraints = []
        if np.any(equality_rows):
            constraints.append(LinearConstraint(A[equality_rows], lower[equality_rows], upper[equality_rows]))
        if np.any(~equality_rows):
            constraints.append(LinearConstraint(A[~equality_rows], lower[~equality_rows], upper[~equality_rows]))
        objective = lambda x: 0.5 * float(x @ P @ x) + float(q @ x)
        gradient = lambda x: P @ x + q
        result = minimize(
            objective,
            start,
            jac=gradient,
            constraints=constraints,
            method="SLSQP",
            options={"maxiter": 1000, "ftol": 1e-8, "disp": False},
        )
        if not result.success or not np.isfinite(result.x).all():
            if is_feasible(start):
                return start, f"scipy_{start_kind}_retained_after_{result.message}"
            suffix = "feasible_start" if feasible is not None and feasible.success else "no_feasible_start"
            return None, f"scipy_{suffix}_{result.message}"
        candidate = np.asarray(result.x, dtype=np.float64)
        start_objective = objective(start)
        candidate_objective = objective(candidate)
        if is_feasible(start) and candidate_objective > start_objective + 1e-6:
            return start, f"scipy_{start_kind}_retained_nonworse"
        return candidate, "scipy_slsqp_solved"

    def _initial_guess(self, knots, initial_speed, initial_accel):
        order = int(self.config["spline_order"])
        nseg = len(knots) - 1
        x0 = np.zeros(nseg * (order + 1), dtype=np.float64)
        for seg in range(nseg):
            offset = seg * (order + 1)
            x0[offset] = initial_speed * knots[seg] + 0.5 * initial_accel * knots[seg] ** 2
            x0[offset + 1] = initial_speed + initial_accel * knots[seg]
            x0[offset + 2] = 0.5 * initial_accel
        return x0

    def plan(self, *, dp_speed: dict, path_length: float, initial_speed: float,
             initial_accel: float, boundaries: list[dict]) -> dict:
        cfg = self.config
        horizon = float(cfg["total_time_s"])
        n_spline_points = max(3, int(cfg["number_of_discrete_graph_t"]))
        knots = np.linspace(0.0, horizon, n_spline_points, dtype=np.float64)
        # Apollo evaluates spline constraints at 10 samples per spline segment
        # plus the initial point. The final control trajectory is resampled at
        # the AllMerge 10 Hz output interval below.
        eval_times = np.linspace(
            0.0, horizon, 10 * (n_spline_points - 1) + 1, dtype=np.float64
        )
        output_times = np.arange(
            0.0, horizon + 0.5 * float(cfg["output_dt_s"]),
            float(cfg["output_dt_s"]), dtype=np.float64,
        )
        order = int(cfg["spline_order"])
        accel_lower = float(cfg["preferred_min_deceleration_mps2"])
        accel_upper = float(cfg["preferred_max_acceleration_mps2"])
        P, q = self._build_objective(knots, eval_times, path_length, initial_accel)
        A, lower, upper = self._build_constraints(
            knots=knots,
            eval_times=eval_times,
            path_length=path_length,
            boundaries=boundaries,
            speed_limit=float(cfg["max_speed_mps"]),
            accel_lower=accel_lower,
            accel_upper=accel_upper,
        )
        # Equality constraints at t=0.
        start_rows = np.vstack((
            self._basis(0.0, knots, order, 0),
            self._basis(0.0, knots, order, 1),
        ))
        A = np.vstack((A, start_rows))
        lower = np.concatenate((lower, [0.0, float(initial_speed)]))
        upper = np.concatenate((upper, [0.0, float(initial_speed)]))
        x0 = self._initial_guess(knots, initial_speed, initial_accel)

        solution, solver_status = self._solve_osqp(P, q, A, lower, upper)
        if solution is None:
            solution, scipy_status = self._solve_scipy(P, q, A, lower, upper, x0)
            solver_status = f"{solver_status};{scipy_status}"
        if solution is None:
            # Apollo's QP task has a piecewise finite-difference backup.  The
            # DP profile is used here as the equivalent safe fallback.
            dp_t = np.asarray(dp_speed["time_s"], dtype=np.float64)
            dp_s = np.asarray(dp_speed["s_m"], dtype=np.float64)
            dp_v = np.asarray(dp_speed["speed_mps"], dtype=np.float64)
            dp_a = np.asarray(dp_speed["accel_mps2"], dtype=np.float64)
            output_s = np.interp(output_times, dp_t, dp_s)
            output_v = np.interp(output_times, dp_t, dp_v)
            output_a = np.interp(output_times, dp_t, dp_a)
            return {
                "time_s": output_times,
                "s_m": np.maximum.accumulate(np.clip(output_s, 0.0, path_length)),
                "speed_mps": np.maximum(output_v, 0.0),
                "accel_mps2": output_a,
                "qp_solved": False,
                "qp_solver": solver_status,
                "qp_fallback": "dp_st_profile",
            }

        output_s, output_v, output_a = [], [], []
        for t in output_times:
            output_s.append(float(self._basis(t, knots, order, 0) @ solution))
            output_v.append(float(self._basis(t, knots, order, 1) @ solution))
            output_a.append(float(self._basis(t, knots, order, 2) @ solution))
        output_s = np.maximum.accumulate(np.clip(np.asarray(output_s), 0.0, path_length))
        output_v = np.maximum(np.asarray(output_v), 0.0)
        output_a = np.asarray(output_a)
        return {
            "time_s": output_times,
            "s_m": output_s,
            "speed_mps": output_v,
            "accel_mps2": output_a,
            "qp_solved": True,
            "qp_solver": solver_status,
            "qp_fallback": None,
            "spline_coefficients": solution,
            "spline_knots": knots,
        }

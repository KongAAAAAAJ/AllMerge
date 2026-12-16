"""Apollo r3.0 piecewise-quintic spline QP speed optimizer.

The polynomial basis, C3 knot continuity, cruise-reference kernel, integral
acceleration/jerk kernels, monotonicity, ST position, speed and acceleration
constraints follow Apollo's Spline1dGenerator/QpSplineStGraph formulation.
The QP uses OSQP exclusively. Infeasibility is reported, not hidden by a substitute trajectory.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
import osqp

from .obstacle import st_corridor
from .errors import SpeedPlanningError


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
    def _basis(times, knots, order, derivative=0):
        t = np.atleast_1d(times).astype(float)
        nseg=len(knots)-1
        seg=np.minimum(np.searchsorted(knots[1:],t,side='right'),nseg-1)
        tau=np.clip(t-knots[seg],0.,knots[seg+1]-knots[seg])
        powers=np.arange(derivative,order+1)
        factor=np.ones(len(powers))
        for d in range(derivative):
            factor*=powers-d
        rows=np.zeros((len(t),nseg*(order+1)))
        rows[np.arange(len(t))[:,None],seg[:,None]*(order+1)+powers]=factor*tau[:,None]**(powers-derivative)
        return rows[0] if np.ndim(times)==0 else rows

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
        basis=self._basis(eval_times,knots,order,0)
        P+=2*cruise_weight*(basis.T@basis)
        q-=2*cruise_weight*path_length*basis.sum(axis=0)
        # Apollo's init_jerk_kernel_weight term anchors the initial second
        # derivative to the measured acceleration.
        accel_basis = self._basis(0.0, knots, order, 2)
        init_weight = float(cfg["init_accel_weight"])
        P += 2.0 * init_weight * np.outer(accel_basis, accel_basis)
        q += -2.0 * init_weight * float(initial_accel) * accel_basis
        P += 2.0 * float(cfg["regularization_weight"]) * np.eye(nvar)
        P = 0.5 * (P + P.T)
        return P, q

    def _build_constraints(self, *, knots, eval_times, path_length, corridor, speed_limit,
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
            # At the exact knot the generic basis selects the right segment;
            # build the left segment endpoint basis explicitly.
            left_offset = (knot_index - 1) * (order + 1)
            h = float(knots[knot_index] - knots[knot_index - 1])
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

        pos=self._basis(eval_times,knots,order,0)
        vel=self._basis(eval_times,knots,order,1)
        acc=self._basis(eval_times,knots,order,2)
        mono=np.diff(pos,axis=0)
        return (np.vstack((rows,mono,pos,vel,acc)),
                np.r_[lower,np.zeros(len(mono)),corridor[0],np.zeros(len(vel)),np.full(len(acc),accel_lower)],
                np.r_[upper,np.full(len(mono),np.inf),corridor[1],np.full(len(vel),speed_limit),np.full(len(acc),accel_upper)])

    def _solve_osqp(self, P, q, A, lower, upper):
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
        if result.x is None or status != 'solved':
            raise SpeedPlanningError('speed_qp', f'Apollo ST QP failed: {status}')
        return np.asarray(result.x), f'osqp_{status}'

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
        eval_times = np.unique(np.round(np.r_[eval_times, output_times, *[b["time_s"] for b in boundaries]],10))
        corridor = st_corridor(boundaries, eval_times, dp_speed["time_s"], dp_speed["s_m"], path_length)
        order = int(cfg["spline_order"])
        accel_lower = float(cfg["min_deceleration_mps2"])
        accel_upper = float(cfg["max_acceleration_mps2"])
        P, q = self._build_objective(knots, eval_times, path_length, initial_accel)
        A, lower, upper = self._build_constraints(
            knots=knots,
            eval_times=eval_times,
            path_length=path_length,
            corridor=corridor,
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
        solution, solver_status = self._solve_osqp(P,q,A,lower,upper)
        if np.max(np.maximum(lower-A@solution,A@solution-upper)) > 0.05:
            raise SpeedPlanningError('speed_qp', 'Apollo ST QP constraint residual exceeds 0.05')

        output_s = self._basis(output_times,knots,order,0) @ solution
        output_v = self._basis(output_times,knots,order,1) @ solution
        output_a = self._basis(output_times,knots,order,2) @ solution
        # Remove solver-level roundoff only; do not replace an infeasible QP.
        output_s[0]=0.
        output_v[0]=initial_speed
        output_s=np.maximum.accumulate(np.clip(output_s,0.,path_length))
        output_v=np.maximum(output_v,0.)
        return {
            "time_s": output_times,
            "s_m": output_s,
            "speed_mps": output_v,
            "accel_mps2": output_a,
            "qp_solved": True,
            "qp_solver": solver_status,
            "spline_coefficients": solution,
            "spline_knots": knots,
        }

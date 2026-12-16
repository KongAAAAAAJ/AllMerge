"""Apollo r3.0-style DP speed search on an ST graph.

The time/longitudinal grid, predecessor backtracking, acceleration/jerk
feasibility and obstacle/speed/comfort costs follow Apollo's DpStGraph and
DpStCost.  ST boundaries are generated directly from AllMerge vehicle states.
"""
from __future__ import annotations

import numpy as np

from .errors import SpeedPlanningError

from .obstacle import build_st_boundaries, st_intervals_at, st_corridor


class ApolloDpSpeedPlanner:
    DEFAULTS = {
        "total_time_s": 4.0,
        "matrix_dimension_s": 150,
        "matrix_dimension_t": 9,
        "max_speed_mps": 33.0,
        "max_acceleration_mps2": 3.0,
        "max_deceleration_mps2": -4.0,
        "accel_weight": 10.0,
        "jerk_weight": 10.0,
        "obstacle_weight": 1.0,
        "default_obstacle_cost": 1.0e3,
        "default_speed_cost": 1.0e3,
        "low_speed_penalty": 10.0,
        "accel_penalty": 1.0,
        "decel_penalty": 1.0,
        "positive_jerk_coeff": 1.0,
        "negative_jerk_coeff": 1.0,
        "obstacle_follow_time_s": 3.0,
        "obstacle_follow_buffer_m": 20.0,
        "st_boundary_buffer_m": 2.0,
        "planned_predecessor_gap_m": 5.0,
    }

    def __init__(self, config: dict | None = None):
        self.config = dict(self.DEFAULTS)
        if config:
            self.config.update(config)

    def plan(self, *, env, ego, lane, path: dict, obstacles) -> dict:
        cfg = self.config
        horizon = float(cfg["total_time_s"])
        n_t = max(3, int(cfg["matrix_dimension_t"]))
        times = np.linspace(0.0, horizon, n_t, dtype=np.float64)
        dt = float(times[1] - times[0])
        path_s = np.asarray(path["path_s"], dtype=np.float64)
        path_l = np.asarray(path["path_l"], dtype=np.float64)
        path_u = np.asarray(path["path_u"], dtype=np.float64)
        path_length = float(path_u[-1])
        initial_speed = max(0.0, float(getattr(ego, "speed", 0.0)))
        initial_accel = float(np.asarray(getattr(ego, "measured_acceleration", [0.0, 0.0]))[0])
        s_max = min(path_length, max(initial_speed * horizon + 0.5 * float(cfg["max_acceleration_mps2"]) * horizon**2, 10.0))
        # Align the lattice to a coasting first step, with fine enough spacing
        # to represent the permitted acceleration range.
        grid_step = min(0.125, s_max / max(20, int(cfg["matrix_dimension_s"])-1))
        ds = initial_speed*dt/max(1,round(initial_speed*dt/grid_step)) if initial_speed>0.1 else 0.125
        s_grid = np.arange(int(np.floor(s_max/ds))+1,dtype=float)*ds
        n_s = len(s_grid)
        boundaries = build_st_boundaries(
            lane=lane,
            path_s=path_s,
            path_l=path_l,
            path_u=path_u,
            ego_length=float(getattr(ego, "LENGTH", 12.0)),
            ego_width=float(getattr(ego, "WIDTH", 2.5)),
            obstacles=list(obstacles),
            times=np.unique(np.round(np.r_[np.linspace(0., horizon, int(round(horizon/0.1))+1), times],10)),
            buffer_m=float(cfg["st_boundary_buffer_m"]),
            predecessor_gap_m=float(cfg["planned_predecessor_gap_m"]),
        )

        costs = np.full((n_t,n_s),np.inf)
        velocity = np.zeros((n_t,n_s)); acceleration = np.zeros((n_t,n_s))
        predecessor = np.full((n_t,n_s),-1,dtype=int)
        costs[0,0]=0.; velocity[0,0]=initial_speed; acceleration[0,0]=initial_accel
        max_acc,min_acc,max_speed = (float(cfg[k]) for k in ('max_acceleration_mps2','max_deceleration_mps2','max_speed_mps'))
        counts=[1]
        for ti in range(1,n_t):
            # Enumerate only dynamically reachable successors of finite-cost
            # predecessors. This is the same lattice transition search, without
            # evaluating a dense N_s x N_s matrix of impossible transitions.
            active = np.flatnonzero(np.isfinite(costs[ti-1]))
            v0 = velocity[ti-1,active]
            s0_grid = s_grid[active]
            vmin = np.maximum(0.,v0+min_acc*dt)
            vmax = np.minimum(max_speed,v0+max_acc*dt)
            first = np.maximum(active,np.ceil((s0_grid+0.5*(v0+vmin)*dt)/ds-1e-9).astype(int))
            last = np.minimum(n_s-1,np.floor((s0_grid+0.5*(v0+vmax)*dt)/ds+1e-9).astype(int))
            offsets = np.arange(max(0,int(np.max(last-first+1))))
            candidate_rows = first[:,None]+offsets
            mask = candidate_rows<=last[:,None]
            rp = np.broadcast_to(active[:,None],candidate_rows.shape)[mask]
            ri = candidate_rows[mask]
            prev_s,next_s = s_grid[rp],s_grid[ri]
            prev_v = velocity[ti-1,rp]
            v = 2*(next_s-prev_s)/dt-prev_v
            a = (v-prev_v)/dt
            jerk = (a-acceleration[ti-1,rp])/dt
            valid = (v>=-1e-8)&(v<=max_speed+1e-8)&(a>=min_acc-1e-8)&(a<=max_acc+1e-8)
            t0,t1=times[ti-1:ti+1]
            # A transition must stay on one side of each contiguous ST band.
            # Check both the linear DP chord and kinematic constant-accel edge
            # at every occupancy knot and both overlap endpoints.
            for band in boundaries:
                bt=band['time_s']; begin=max(t0,bt[0]); end=min(t1,bt[-1])
                if begin>end+1e-8:
                    continue
                ts=np.unique(np.round(np.r_[begin,end,bt[(bt>begin)&(bt<end)]],10))
                h=ts[:,None]-t0
                pos=prev_s+prev_v*h+0.5*a*h*h
                chord=prev_s+(next_s-prev_s)*h/dt
                lo=np.interp(ts,bt,band['lower_s'])[:,None]
                hi=np.interp(ts,bt,band['upper_s'])[:,None]
                valid &= np.all((pos<=lo+1e-8)&(chord<=lo+1e-8),axis=0)|np.all((pos>=hi-1e-8)&(chord>=hi-1e-8),axis=0)
            obs_cost=np.zeros_like(a)
            for lo,hi,source in st_intervals_at(boundaries,t1):
                if source != 'controlled':
                    gap=np.where(next_s<=lo,np.maximum(v,0)*cfg['obstacle_follow_time_s']-(lo-next_s),cfg['obstacle_follow_buffer_m']-(next_s-hi))
                    obs_cost += cfg['obstacle_weight']*cfg['default_obstacle_cost']*np.maximum(gap,0)**2*dt
            accel_sq=a*a
            accel_cost=(np.where(a>0,cfg['accel_penalty'],cfg['decel_penalty'])*accel_sq + accel_sq*cfg['decel_penalty']**2/(1+np.exp(np.clip(a-min_acc,-40,40))) + accel_sq*cfg['accel_penalty']**2/(1+np.exp(np.clip(max_acc-a,-40,40))))*dt*cfg['accel_weight']
            jerk_cost=np.where(jerk>0,cfg['positive_jerk_coeff'],cfg['negative_jerk_coeff'])*jerk**2*dt*cfg['jerk_weight']
            speed_cost=cfg['low_speed_penalty']*cfg['default_speed_cost']*np.maximum(0,1-v/max_speed)*dt
            total=costs[ti-1,rp]+obs_cost+accel_cost+jerk_cost+speed_cost
            # For each successor retain the least-cost predecessor. Lexsort's
            # last key is primary; ties retain the lower predecessor index.
            candidates=np.flatnonzero(valid)
            ranked=candidates[np.lexsort((rp[candidates],total[candidates],ri[candidates]))]
            _,first_rank=np.unique(ri[ranked],return_index=True)
            best=ranked[first_rank]; cols=ri[best]
            costs[ti,cols]=total[best]; predecessor[ti,cols]=rp[best]
            velocity[ti,cols]=v[best]; acceleration[ti,cols]=a[best]
            counts.append(int(len(cols)))
            if not len(cols):
                raise SpeedPlanningError('speed_dp', f'Apollo DP ST infeasible at t={t1:.2f}s; reachable nodes={counts}')
        row=int(np.argmin(costs[-1])); rows=[row]
        for ti in range(n_t-1,0,-1):
            row=int(predecessor[ti,row]); rows.append(row)
        rows=np.asarray(rows[::-1]); coarse_s=s_grid[rows]
        # Ensure the DP-selected convex corridor is consistent before QP.
        st_corridor(boundaries,np.unique(np.r_[times,*[b['time_s'] for b in boundaries]]),times,coarse_s,path_length)
        return dict(time_s=times,s_m=coarse_s,speed_mps=velocity[np.arange(n_t),rows],
                    accel_mps2=acceleration[np.arange(n_t),rows],st_boundaries=boundaries,
                    dp_cost=float(costs[-1,rows[-1]]),dp_status='solved',reachable_nodes=counts)

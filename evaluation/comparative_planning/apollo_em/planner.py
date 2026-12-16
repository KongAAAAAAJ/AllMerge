"""Minimal Apollo EM path-speed planner assembled from three core algorithms."""
from __future__ import annotations

import numpy as np

from .geometry import lane_positions, project_points
from .obstacle import st_corridor
from .path_dp import ApolloDpPathPlanner
from .speed_dp import ApolloDpSpeedPlanner
from .speed_qp import ApolloSplineQpSpeedPlanner
from .errors import SpeedPlanningError


class ApolloEMPlanner:
    """AllMerge-facing planner preserving Apollo r3.0's DP/DP/QP core."""

    def __init__(self, config: dict | None = None):
        config = dict(config or {})
        self.horizon_s = float(config.get("planning_horizon_s", 4.0))
        self.output_dt_s = float(config.get("output_dt_s", 0.1))
        self.path_planner = ApolloDpPathPlanner(config.get("path", {}))
        self.pid = {"min_gap_m":5., "time_gap_s":0.1, "kp":0.6, "ki":0.05, "kd":0.8, **config.get("platoon_pid", {})}
        self.speed_dp = ApolloDpSpeedPlanner({**config.get("speed_dp", {}), "planned_predecessor_gap_m":self.pid["min_gap_m"]})
        self.speed_qp = ApolloSplineQpSpeedPlanner(config.get("speed_qp", {}))
        if self.horizon_s <= 0 or self.output_dt_s <= 0:
            raise ValueError("Apollo EM horizon and output dt must be positive")

    def plan(self, *, env, ego, lane, target_lane_index, obstacles, lead=None) -> dict:
        path = self.path_planner.plan(
            env=env,
            ego=ego,
            lane=lane,
            target_lane_index=target_lane_index,
            obstacles=obstacles,
        )
        try:
            return self._plan_speed(env, ego, lane, path, obstacles, lead)
        except SpeedPlanningError as error:
            return self._emergency_brake(env, ego, error)

    def _plan_speed(self, env, ego, lane, path, obstacles, lead):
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

        time_grid = qp_speed['time_s']
        relative_s = qp_speed['s_m'].copy()
        speed = qp_speed['speed_mps'].copy()
        accel = qp_speed['accel_mps2'].copy()
        pid_steps = 0
        min_gap = None
        if lead is not None:
            relative_s, speed, accel, pid_steps, min_gap = self._coordinate_speed(
                ego, lane, path, qp_speed, lead)
        lo,hi = st_corridor(dp_speed['st_boundaries'],time_grid,dp_speed['time_s'],dp_speed['s_m'],path['path_length_m'])
        if np.max(np.maximum(lo-relative_s,relative_s-hi)) > 0.05:
            raise SpeedPlanningError('final_speed', 'Apollo final speed violates the DP-selected ST corridor')
        relative_s,speed,accel,time_grid = relative_s[1:],speed[1:],accel[1:],time_grid[1:]
        path_s = np.interp(relative_s,path['path_u'],path['path_s'])
        path_l = np.interp(relative_s,path['path_u'],path['path_l'])
        heading = np.interp(relative_s,path['path_u'],np.unwrap(path['heading']))
        heading = np.arctan2(np.sin(heading),np.cos(heading))
        return {
            'time_s':time_grid, 'xy':lane_positions(lane,path_s,path_l), 'heading':heading,
            'speed_mps':speed, 'accel_mps2':accel, 'path_s':path_s, 'path_l':path_l, 'path_u':relative_s,
            'source':'Apollo-EM-DP-Path-DP-ST-QP-Spline-ST',
            'diagnostics':{
                'fallback_used':False,
                'path_dp':path['dp_path_cost'], 'path_layers':path['sample_layers'], 'path_nodes':path['sample_nodes'],
                'speed_dp_status':dp_speed['dp_status'], 'speed_dp_cost':dp_speed['dp_cost'],
                'speed_dp_reachable_nodes':dp_speed['reachable_nodes'],
                'speed_qp_solved':qp_speed['qp_solved'], 'speed_qp_solver':qp_speed['qp_solver'],
                'target_lane_change':path['is_change_lane'], 'path_length_m':path['path_length_m'],
                'pid_limited_steps':pid_steps, 'pid_min_gap_m':min_gap,
                'pid_accel_upper_mps2':float(accel[0]) if lead is not None else None,
            },
        }

    def _emergency_brake(self, env, ego, error):
        """Return a dynamically bounded stop even when collision is unavoidable."""
        times = np.arange(1, int(round(self.horizon_s/self.output_dt_s))+1)*self.output_dt_s
        decel = float(self.speed_qp.config['min_deceleration_mps2'])
        initial_speed = max(0., float(ego.speed))
        moving_time = np.minimum(times, initial_speed / -decel)
        distance = initial_speed*moving_time + .5*decel*moving_time**2
        speed = np.maximum(0., initial_speed + decel*times)
        accel = np.where(speed > 0., decel, 0.)
        lane = env.road.network.get_lane(ego.lane_index)
        s0, l0 = lane.local_coordinates(ego.position)
        path_s = s0 + distance
        path_l = np.full_like(times, l0)
        heading = np.array([lane.heading_at(float(s)) for s in path_s])
        return dict(time_s=times, xy=lane_positions(lane,path_s,path_l), heading=heading,
                    speed_mps=speed, accel_mps2=accel, path_s=path_s,
                    path_l=path_l, path_u=distance, source='Apollo-EM-Emergency-Brake',
                    diagnostics=dict(fallback_used=True, fallback_stage=error.stage,
                        fallback_reason=str(error), fallback_deceleration_mps2=decel,
                        speed_dp_status=('failed' if error.stage=='speed_dp' else 'not_completed'),
                        speed_qp_solved=False, speed_qp_solver=None,
                        target_lane_change=False,
                        pid_accel_upper_mps2=decel if initial_speed>0. else 0.))

    def _following_command(self, gap, speed, accel, lead_speed, lead_next_speed,
                           dt, integral, nominal_a):
        cfg = self.pid
        error = gap - (cfg['min_gap_m'] + cfg['time_gap_s'] * speed)
        relative_v = lead_speed - speed - cfg['time_gap_s'] * accel
        feedforward = (lead_next_speed - lead_speed) / dt
        candidate_integral = integral + error * dt
        pid = (feedforward + cfg['kp'] * error + cfg['ki'] * candidate_integral
               + cfg['kd'] * relative_v)
        if self.speed_qp.config['min_deceleration_mps2'] < pid < nominal_a:
            integral = candidate_integral
        return min(nominal_a, pid), integral

    def _coordinate_speed(self, ego, lane, path, qp, lead):
        """Lead-first PID on net bumper gap, capped by Apollo's nominal acceleration.

        Reintegrate longitudinal distance and resample the unchanged DP path.
        The derivative term is relative speed; the integral is per horizon.
        """
        cfg = self.pid
        times=qp['time_s']; nominal_v=qp['speed_mps']; nominal_s=qp['s_m']
        lead_sl=project_points(lane,lead['xy'])
        lead_u=np.interp(lead_sl[:,0],path['path_s'],path['path_u'])
        lead_u += np.minimum(lead_sl[:,0]-path['path_s'][0],0.)+np.maximum(lead_sl[:,0]-path['path_s'][-1],0.)
        lead_ref_l=np.interp(lead_sl[:,0],path['path_s'],path['path_l'])
        overlap=np.abs(lead_sl[:,1]-lead_ref_l)<=(float(ego.WIDTH)+lead['width'])/2+0.4
        half_lengths=(float(ego.LENGTH)+lead['length'])/2
        s=np.zeros_like(times); v=np.zeros_like(times); a=np.zeros_like(times)
        v[0]=nominal_v[0]; a[0]=qp['accel_mps2'][0]; integral=0.; limited=0; gaps=[]
        amin=self.speed_qp.config['min_deceleration_mps2']
        for k,dt in enumerate(np.diff(times)):
            nominal_a=(nominal_v[k+1]-nominal_v[k])/dt
            command=nominal_a
            gap=lead_u[k]-s[k]-half_lengths
            # Apply only for a predecessor ahead on the relevant path. The ST
            # optimizer separately handles other lateral/longitudinal conflicts.
            if overlap[k] and lead_u[k]>=s[k]:
                gaps.append(float(gap))
                command, integral = self._following_command(
                    gap, v[k], a[k], lead['speed'][k], lead['speed'][k+1],
                    dt, integral, nominal_a)
            else:
                integral=0.
            # Respect physical deceleration and nonnegative speed.
            command=max(amin,-v[k]/dt,command)
            v[k+1]=v[k]+command*dt
            # Preserve exact nominal spline displacement whenever no limiting
            # occurs; integrate the speed correction with trapezoidal rule.
            s[k+1]=s[k]+max(0.,nominal_s[k+1]-nominal_s[k]+0.5*dt*(v[k]-nominal_v[k]+v[k+1]-nominal_v[k+1]))
            a[k+1]=command
            limited+=int(command<nominal_a-1e-7)
        gaps.extend((lead_u[-1:]-s[-1:]-half_lengths)[overlap[-1:] & (lead_u[-1:]>=s[-1:])].tolist())
        min_gap=min(gaps) if gaps else None
        if min_gap is not None and min_gap<cfg["min_gap_m"]-0.05:
            raise SpeedPlanningError('following_gap', f"Apollo PID minimum following gap violated: {min_gap:.3f} m")
        return s,v,a,limited,min_gap

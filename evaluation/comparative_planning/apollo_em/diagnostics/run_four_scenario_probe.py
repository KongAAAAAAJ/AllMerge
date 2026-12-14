"""Stage A: real AllMerge scenario snapshots; no TruckSim, no closed-loop claims."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from ..adapter import ApolloEMRuntime, load_apollo_em_config
from ..geometry import is_point_on_drivable_road
from ..obstacle import snapshot_obstacles

ROOT = Path(__file__).resolve().parents[4]
SCENARIOS = ('straight', 'curved', 'merge_in', 'merge_out')
TIME = np.arange(1, 41) * 0.1


def jsonable(x):
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return jsonable(x.item())
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write_json(path, data):
    path.write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def create_env(scenario, seed, eval_cfg, apollo_cfg, warmup):
    from ...runner import scenario_class, _platoon_spawn_config
    cls = scenario_class(scenario)
    defaults = cls.default_config()
    planner = deepcopy(defaults['Planner'])
    planner.update(state=True, type='Polynomial', Diffusion={},
                   ApolloEM={'enabled': False}, TransFuserAR={'enabled': False},
                   TrajectoryTracking={'enabled': False, **eval_cfg['trajectory_tracking']})
    planner['ExpertTrajectory']['enabled'] = False
    planner['features']['anchors']['enabled'] = False
    config = _platoon_spawn_config(defaults, 3)
    config.update(Planner=planner, Controller={'type': 'lqr', 'vehicle_model': 'kinematics'},
                  offscreen_rendering=True, duration=float(eval_cfg['duration_s']))

    class SeededScenario(cls):
        def reset(self, *, seed=None, options=None):
            return super().reset(seed=int(fixed_seed), options=options)
    fixed_seed = seed
    env = SeededScenario(config=config, render_mode=None)
    try:
        if (env.config['simulation_frequency'], env.config['policy_frequency']) != (10, 10):
            raise RuntimeError('Expected 10 Hz policy and simulation frequency')
        dims = yaml.safe_load((ROOT/"configs/data/expert_collection.yaml").read_text(encoding="utf-8"))["vehicle_dimensions"]
        for vehicle in env.controlled_vehicles:
            vehicle.LENGTH = float(dims["length_m"])
            vehicle.WIDTH = float(dims["width_m"])
            vehicle.WHEELBASE = float(dims["wheelbase_m"])
            vehicle.diagonal = float(np.hypot(vehicle.LENGTH, vehicle.WIDTH))
        for _ in range(warmup):
            _, _, term, trunc, _ = env.step(int(eval_cfg['group_action']))
            if term or trunc:
                raise RuntimeError('Scenario terminated during kinematic Polynomial warmup')
        env.config['Planner']['ApolloEM'] = {**deepcopy(apollo_cfg), 'enabled': True}
        env.config['Planner']['TrajectoryTracking']['enabled'] = True
        return env
    except Exception:
        env.close()
        raise


def rectangle(xy, heading, length, width):
    from shapely.geometry import Polygon
    d = np.array([np.cos(heading), np.sin(heading)])
    n = np.array([-d[1], d[0]])
    return Polygon([xy + sx * length / 2 * d + sy * width / 2 * n
                    for sx, sy in ((1,1), (1,-1), (-1,-1), (-1,1))])


def footprint_points(xy, heading, length, width):
    d = np.array([np.cos(heading), np.sin(heading)])
    n = np.array([-d[1], d[0]])
    return np.array([xy + a * d + b * n for a in np.linspace(-length/2, length/2, 5)
                     for b in (-width/2, 0., width/2)])


def check_plan(plan):
    for key, shape in [('xy', (40,2)), ('heading',(40,)), ('speed_mps',(40,)),
                       ('accel_mps2',(40,)), ('time_s',(40,)), ('path_u',(40,))]:
        arr = np.asarray(plan[key])
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f'{key}: invalid shape or nonfinite values {arr.shape}')
    if not np.allclose(plan['time_s'], TIME, atol=1e-6, rtol=0):
        raise ValueError('Unexpected time grid: expected 0.1...4.0 s')
    if np.min(plan['speed_mps']) < -1e-6 or np.min(np.diff(plan['path_u'])) < -1e-6:
        raise ValueError('Negative speed or nonmonotonic path distance')


def capture(runtime):
    """Wrap *instance* calls only; retain actual path, DP, QP outputs without re-planning."""
    stages = {k: [] for k in ('path', 'dp', 'qp')}
    for name, obj in [('path', runtime.planner.path_planner), ('dp', runtime.planner.speed_dp),
                      ('qp', runtime.planner.speed_qp)]:
        original = obj.plan
        def wrapped(*args, _orig=original, _name=name, **kwargs):
            start = time.perf_counter()
            result = _orig(*args, **kwargs)
            elapsed = (time.perf_counter()-start)*1000
            stages[_name].append((result, elapsed))
            return result
        obj.plan = wrapped
    return stages


def audit_plans(env, plans, stages, requested, scenario_goals, tracking_cfg, apollo_cfg):
    from highway_env.vehicle.trajectory_tracking import track_world_trajectory
    vehicles = list(env.controlled_vehicles)
    for p in plans:
        check_plan(p)
    rectangles = [[rectangle(p['xy'][k], p['heading'][k], v.LENGTH, v.WIDTH)
                   for k in range(40)] for v,p in zip(vehicles, plans)]
    rows, details = [], []
    for i, (v,p) in enumerate(zip(vehicles, plans)):
        diag = p['diagnostics']; path, path_ms = stages['path'][i]
        dp, dp_ms = stages['dp'][i]; qp, qp_ms = stages['qp'][i]
        goal = requested[i] or v.lane_index
        actual = p['target_lane_index']
        target = env.road.network.get_lane(goal)
        l0 = float(target.local_coordinates(v.position)[1]); lend = float(target.local_coordinates(p['xy'][-1])[1])
        goal_lane = scenario_goals[i]
        scenario_end = None if goal_lane is None else float(env.road.network.get_lane(goal_lane).local_coordinates(p['xy'][-1])[1])
        offroad = np.array([not all(is_point_on_drivable_road(env, pt) for pt in footprint_points(x,h,v.LENGTH,v.WIDTH))
                            for x,h in zip(p['xy'],p['heading'])], dtype=bool)
        obs = snapshot_obstacles(env, v)
        # Evaluate CV obstacle predictions separately from the jointly planned controlled trucks.
        bg = [o for o in obs if o.source == 'background']
        bg_min, pair_min = np.full(40,np.inf), np.full(40,np.inf)
        bg_hit, pair_hit = np.zeros(40,bool), np.zeros(40,bool)
        for k,t in enumerate(TIME):
            box = rectangles[i][k]
            for o in bg:
                other = rectangle(o.position_at(t),o.heading,o.length,o.width)
                bg_min[k] = min(bg_min[k],box.distance(other)); bg_hit[k] |= box.intersects(other)
            for j in range(len(vehicles)):
                if j != i:
                    other = rectangles[j][k]
                    pair_min[k] = min(pair_min[k],box.distance(other)); pair_hit[k] |= box.intersects(other)
        # Verify the final trajectory against the actual ST bounds used by the optimizer.
        from ..obstacle import st_corridor
        st_lower, st_upper = st_corridor(dp["st_boundaries"],TIME,dp["time_s"],dp["s_m"],path["path_length_m"])
        st_excess = np.maximum(0.,np.maximum(st_lower-p["path_u"],p["path_u"]-st_upper))
        origin = np.asarray(v.position,dtype=float)
        xy = np.vstack([origin,p['xy']]); ds = np.linalg.norm(np.diff(xy,axis=0),axis=1)
        vprev = np.r_[float(v.speed),p['speed_mps'][:-1]]
        consistency = np.abs(ds/0.1 - (vprev+p['speed_mps'])/2)
        jerk = np.diff(p['accel_mps2'])/0.1
        control, _, tracking = track_world_trajectory(v,p,tracking_cfg)
        if not all(np.isfinite(float(x)) for x in control.values()):
            raise ValueError('Nonfinite common tracker output')
        # A goal not reached in one horizon is not a solver error; report separately.
        goal_progress = abs(l0)-abs(lend)
        lane_requested_change = tuple(goal) != tuple(v.lane_index)
        route_correct = tuple(actual)==tuple(goal)
        dp_ok = diag['speed_dp_status']=='solved'; qp_ok = bool(diag['speed_qp_solved'])
        solver = str(diag['speed_qp_solver']); osqp_ok = solver.startswith('osqp_solved') and ';' not in solver
        accel_min,accel_max = float(np.min(p['accel_mps2'])),float(np.max(p['accel_mps2']))
        cfg_qp = apollo_cfg['speed_qp']; max_speed = float(cfg_qp['max_speed_mps'])
        limits_ok = (accel_min >= float(cfg_qp['min_deceleration_mps2'])-0.05 and
                     accel_max <= float(cfg_qp['max_acceleration_mps2'])+0.05 and
                     float(np.max(p['speed_mps'])) <= max_speed+0.05)
        row = dict(vehicle=i, lane_current=list(v.lane_index), lane_requested=list(goal), lane_used=list(actual),
                   scenario_goal=goal_lane, lane_requested_change=lane_requested_change,
                   target_lane_correct=route_correct, length_m=float(v.LENGTH), width_m=float(v.WIDTH),
                   initial_lateral_error_m=l0, end_lateral_error_m=lend, scenario_end_lateral_error_m=scenario_end,
                   lateral_progress_m=goal_progress, goal_direction_ok=(not lane_requested_change or goal_progress>0.05),
                   path_collision_flag=bool(diag['path_dp']['collision']), path_boundary_flag=bool(diag['path_dp']['out_of_boundary']),
                   path_cost=diag['path_dp']['total'], path_layers=diag['path_layers'], path_nodes=diag['path_nodes'],
                   path_length_m=diag['path_length_m'], path_ms=path_ms, speed_dp_ms=dp_ms, speed_qp_ms=qp_ms,
                   speed_dp_status=diag['speed_dp_status'], speed_dp_cost=diag['speed_dp_cost'],
                   dp_reachable_nodes=diag['speed_dp_reachable_nodes'], pid_limited_steps=diag['pid_limited_steps'], pid_min_gap_m=diag['pid_min_gap_m'],
                   speed_qp_solved=bool(diag['speed_qp_solved']), speed_qp_solver=solver,
                   osqp_primary_ok=osqp_ok, st_boundary_count=len(dp['st_boundaries']), st_max_excess_m=float(st_excess.max()),
                   offroad_points=int(offroad.sum()), predicted_bg_collision_points=int(bg_hit.sum()),
                   predicted_pair_collision_points=int(pair_hit.sum()), min_bg_clearance_m=float(bg_min.min()),
                   min_pair_clearance_m=float(pair_min.min()), start_speed_mps=float(v.speed), end_speed_mps=float(p['speed_mps'][-1]),
                   min_speed_mps=float(np.min(p['speed_mps'])), max_speed_mps=float(np.max(p['speed_mps'])),
                   accel_min_mps2=accel_min, accel_max_mps2=accel_max, max_abs_jerk_mps3=float(np.max(np.abs(jerk))),
                   xy_speed_consistency_max_mps=float(consistency.max()), planned_distance_m=float(ds.sum()),
                   planned_first_accel_mps2=float(p['accel_mps2'][0]), tracker_accel_mps2=float(control['acceleration']),
                   raw_tracker_accel_mps2=tracking['raw_tracker_accel_mps2'],
                   pid_accel_upper_mps2=tracking['pid_accel_upper_mps2'],
                   accel_cap_ok=bool(tracking['pid_accel_upper_mps2'] is None or
                                     control['acceleration'] <= tracking['pid_accel_upper_mps2'] + 1e-8),
                   tracker_minus_planned_first_accel_mps2=float(control['acceleration']-p['accel_mps2'][0]),
                   tracker_steer_rad=float(control['steering']), limits_ok=bool(limits_ok))
        row['quality_ok'] = bool(dp_ok and qp_ok and osqp_ok and route_correct and not row['path_collision_flag'] and not row['path_boundary_flag'] and row['goal_direction_ok'] and not offroad.any() and
                                 not bg_hit.any() and not pair_hit.any() and st_excess.max()<=0.05 and limits_ok and row['accel_cap_ok'] and
                                 (row['pid_min_gap_m'] is None or row['pid_min_gap_m'] >= apollo_cfg['platoon_pid']['min_gap_m']-0.05))
        rows.append(row)
        details.append(dict(path=path, dp=dp, qp=qp, plan=p, tracking=tracking, offroad=offroad,
                            bg_hit=bg_hit,pair_hit=pair_hit,bg_min=bg_min,pair_min=pair_min,st_lower=st_lower,st_upper=st_upper,
                            initial_position=origin, initial_heading=float(v.heading), length=float(v.LENGTH),width=float(v.WIDTH)))
    return rows,details


def run_case(scenario, seed, intent, eval_cfg, apollo_cfg, warmup, output):
    from .visualize_planning_results import render_case
    env = create_env(scenario,seed,eval_cfg,apollo_cfg,warmup)
    try:
        goals = [env.scenario_target_lane_index(v) for v in env.controlled_vehicles]
        actions = env.maker.group_action_to_vehicle_action(int(eval_cfg['group_action']))
        rule_requested = list(actions['lane index'])
        if intent == 'scenario':
            # Isolate planner capability using prescribed maneuver; never label this as rule-driven.
            actions = deepcopy(actions)
            actions['lane index'] = [goal or v.lane_index for goal,v in zip(goals,env.controlled_vehicles)]
        requested = list(actions['lane index'])
        runtime = ApolloEMRuntime(env.config['Planner']['ApolloEM'])
        env.apollo_em_runtime = runtime
        stages = capture(runtime)
        before = np.asarray([v.position.copy() for v in env.controlled_vehicles])
        start = time.perf_counter()
        plans = env.action_type._run_apollo_em(actions,env.config['Planner'])
        batch_ms = (time.perf_counter()-start)*1000
        if not np.array_equal(before,np.asarray([v.position for v in env.controlled_vehicles])):
            raise RuntimeError('Planner unexpectedly mutated vehicle positions')
        if env.latest_comparative_trajectory_world.shape != (3,40,2):
            raise RuntimeError('Common world-frame contract failed')
        rows,details = audit_plans(env,plans,stages,requested,goals,eval_cfg['trajectory_tracking'],apollo_cfg)
        from ...runner import _road_geometry
        road_meta, road_arrays = _road_geometry(env)
        bg = [dict(position=o.position, velocity=o.velocity, heading=o.heading,length=o.length,width=o.width)
              for o in snapshot_obstacles(env,env.controlled_vehicles[0]) if o.source=='background']
        result = dict(scenario=scenario,seed=seed,intent=intent,warmup_steps=warmup,sim_time_s=float(env.time),
                      rule_requested=rule_requested,requested=requested,scenario_goals=goals,
                      batch_planning_ms=batch_ms, timing_scope='Apollo batch and common publication; excludes rule/features/tracker/physics',
                      real_time_budget_ok=batch_ms<=100., quality_ok=all(r['quality_ok'] for r in rows),
                      vehicles=rows, background=bg, road_metadata=road_meta)
        output.mkdir(parents=True,exist_ok=True)
        write_json(output/'diagnostics.json',result)
        write_json(output/'raw_planning.json',details)
        np.savez_compressed(output/'trajectories.npz',time_s=TIME,initial_xy=before,
                            planned_xy=np.stack([p['xy'] for p in plans]),heading=np.stack([p['heading'] for p in plans]),
                            speed_mps=np.stack([p['speed_mps'] for p in plans]),accel_mps2=np.stack([p['accel_mps2'] for p in plans]),
                            **road_arrays)
        render_case(output,result,details,road_arrays)
        return result
    finally:
        env.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'evaluation/comparative_planning/config.yaml')
    p.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=list(SCENARIOS))
    p.add_argument('--seed-start',type=int,default=0)
    p.add_argument('--seeds',type=int,default=1,help='number of consecutive scene seeds')
    p.add_argument('--intent',choices=('both','rule','scenario'),default='both')
    p.add_argument('--warmup-steps',type=int,choices=(0,4),default=0)
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/apollo_em_stage_a_v2')
    args=p.parse_args(argv)
    if args.seeds<1: p.error('--seeds must be positive')
    import osqp  # Stage A intentionally fails early if the primary solver is unavailable.
    cfg_path=args.config.resolve(); eval_cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8'))['evaluation']
    apollo_cfg=load_apollo_em_config(eval_cfg['methods']['apollo_em']['config'])
    if int(eval_cfg['platoon_size'])!=3: raise ValueError('Stage A requires three controlled vehicles')
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=False)
    intents=('rule','scenario') if args.intent=='both' else (args.intent,)
    write_json(out/'manifest.json',dict(scenarios=args.scenarios,seeds=list(range(args.seed_start,args.seed_start+args.seeds)),
        intents=intents,warmup_steps=args.warmup_steps,plant='kinematics snapshot (no TruckSim)',
        physical_case_reference=eval_cfg['primary_physical_case'],physical_payload_friction_active=False,
        controlled_vehicle_dimensions=yaml.safe_load((ROOT/'configs/data/expert_collection.yaml').read_text(encoding='utf-8'))['vehicle_dimensions'],
        platform=platform.platform(),python=platform.python_version(),osqp=osqp.__version__,
        evaluation_config=eval_cfg,apollo_config=apollo_cfg,
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [
            ROOT/'evaluation/comparative_planning/runner.py',*sorted((ROOT/'evaluation/comparative_planning/apollo_em').glob('*.py')),
            ROOT/'highway_env/envs/common/action.py', ROOT/'highway_env/vehicle/trajectory_tracking.py', Path(__file__)]}))
    results=[]; failures=[]; rows=[]
    for sc in args.scenarios:
        for seed in range(args.seed_start,args.seed_start+args.seeds):
            for intent in intents:
                path=out/sc/f'seed_{seed:03d}'/intent
                print(f'[RUN] {sc} seed={seed} intent={intent}',flush=True)
                try:
                    res=run_case(sc,seed,intent,eval_cfg,apollo_cfg,args.warmup_steps,path)
                    results.append(res)
                    rows.extend(dict(scenario=sc,seed=seed,intent=intent,batch_planning_ms=res['batch_planning_ms'],**r) for r in res['vehicles'])
                    print(f"[RESULT] quality={res['quality_ok']} batch={res['batch_planning_ms']:.1f} ms",flush=True)
                except Exception as e:
                    path.mkdir(parents=True,exist_ok=True)
                    err=dict(scenario=sc,seed=seed,intent=intent,error=str(e),traceback=traceback.format_exc())
                    write_json(path/'error.json',err); failures.append(err)
                    print(f'[ERROR] {e}',flush=True)
    from .analyze_planning_results import summarize
    summary=summarize(results,failures,rows)
    write_json(out/'summary.json',summary)
    if rows:
        with (out/'vehicle_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(jsonable(rows))
    print(f'[OUTPUT] {out}\n[SUMMARY] {json.dumps(jsonable(summary),ensure_ascii=False)}',flush=True)
    return 1 if failures else (2 if not summary['stage_a_quality_and_timing_ok'] else 0)


if __name__=='__main__':
    raise SystemExit(main())

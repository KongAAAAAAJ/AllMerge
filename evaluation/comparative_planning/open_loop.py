"""Paired, independent 4-s open-loop planning on observed expert platoon frames."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from .open_loop_data import PROTOCOL as DATA_PROTOCOL
from .metrics import road_progress_coordinates, OPEN_LOOP_PROTOCOL
from .reporting import write_csv
from . import single_latency

PROTOCOL = OPEN_LOOP_PROTOCOL
H, DT = 40, .1


def local_to_world(poses, origins):
    poses = np.asarray(poses,dtype=float)
    c,s = np.cos(origins[:,2,None]),np.sin(origins[:,2,None])
    x,y = poses[...,0],poses[...,1]
    return np.stack((c*x-s*y+origins[:,0,None],s*x+c*y+origins[:,1,None],
                     np.arctan2(np.sin(poses[...,2]+origins[:,2,None]),np.cos(poses[...,2]+origins[:,2,None]))),-1)


def sat_gap(a,b,da,db):
    """Exact rectangle separation test; signed SAT gap, not Euclidean distance."""
    fa = np.stack((np.cos(a[...,2]),np.sin(a[...,2])),-1)
    fb = np.stack((np.cos(b[...,2]),np.sin(b[...,2])),-1)
    na = np.stack((-fa[...,1],fa[...,0]),-1)
    nb = np.stack((-fb[...,1],fb[...,0]),-1)
    axes = np.stack((fa,na,fb,nb),-2)
    dot = lambda x: np.abs(np.sum(x[...,None,:]*axes,-1))
    return np.max(dot(b[...,:2]-a[...,:2])-da[0]/2*dot(fa)-da[1]/2*dot(na)
                  -db[0]/2*dot(fb)-db[1]/2*dot(nb),-1)


def evaluate_plan(poses, reference, background, dimensions, origins, road_contains, route):
    """Use only fixed expert futures for evaluation, after planning has returned.

    poses/reference: [N,40,3] world; background: [A,40,3] world.
    """
    n = len(origins)
    poses, reference, background = map(lambda x: np.asarray(x,dtype=float), (poses,reference,background))
    if poses.shape != (n,H,3) or reference.shape != poses.shape or background.ndim != 3 or background.shape[1:] != (H,3):
        raise ValueError('Every method must deliver the complete N x 40 future pose grid')
    if not all(np.isfinite(x).all() for x in (poses,reference,background,dimensions,origins)):
        raise ValueError('Nonfinite open-loop trajectory or expert truth')
    gap_bg = np.full(H,np.inf); gap_inter = np.full(H,np.inf)
    for i in range(n):
        for j in range(i+1,n):
            gap_inter = np.minimum(gap_inter,sat_gap(poses[i],poses[j],dimensions[i],dimensions[j]))
        for j in range(len(background)):
            gap_bg = np.minimum(gap_bg,sat_gap(poses[i],background[j],dimensions[i],dimensions[n+j]))
    bg,inter = gap_bg <= 0, gap_inter <= 0
    center_inside = road_contains(poses[...,:2]).reshape(n,H)
    heading = poses[...,2]
    f = np.stack((np.cos(heading),np.sin(heading)),-1)
    normal = np.stack((-f[...,1],f[...,0]),-1)
    footprint = np.stack([poses[...,:2]+a*dimensions[:n,0,None,None]*f+b*dimensions[:n,1,None,None]*normal
                          for a in np.linspace(-.5,.5,5) for b in (-.5,0.,.5)],axis=2)
    footprint_inside = road_contains(footprint).reshape(n,H,15).all(-1)
    center_bad,foot_bad = (~center_inside).any(0),(~footprint_inside).any(0)
    chain = np.concatenate((origins[:,None,:2],poses[...,:2]),1)
    velocity = np.diff(chain,axis=1)/DT
    speed = np.linalg.norm(velocity,axis=-1)
    progress = np.diff(road_progress_coordinates(chain,route),axis=1)/DT
    # Common discrete derivatives; no method-specific speed/acceleration readout.
    # The first two jerk nodes lack a complete position stencil and stay absent.
    accel = np.diff(velocity,axis=1)/DT
    jerk = np.diff(accel,axis=1)/DT
    lon_jerk = np.sqrt(np.mean(np.sum(jerk*f[:,2:],axis=-1)**2,axis=0))
    lat_jerk = np.sqrt(np.mean(np.sum(jerk*normal[:,2:],axis=-1)**2,axis=0))
    lat_acc = np.max(np.abs(np.sum(accel*normal[:,1:],axis=-1)),axis=0)
    errors = np.linalg.norm(poses[...,:2]-reference[...,:2],axis=-1)
    rate = lambda x: float(100*np.mean(x))
    sample = dict(ade_m=float(errors.mean()),fde_m=float(errors[:,-1].mean()),
        cfr_pct=rate(bg|inter),rdfr_pct=rate(center_bad),footprint_rdfr_pct=rate(foot_bad),
        background_cfr_pct=rate(bg),intertruck_cfr_pct=rate(inter),
        mean_speed_mps=float(speed.mean()),mean_longitudinal_progress_speed_mps=float(progress.mean()),
        travel_distance_m=float(speed.sum(axis=1).mean()*DT))
    frames = []
    for k in range(H):
        gap = min(gap_bg[k],gap_inter[k])
        frames.append(dict(future_step=k+1,time_s=round((k+1)*DT,8),
            collision=int(bg[k] or inter[k]),background_collision=int(bg[k]),internal_collision=int(inter[k]),
            road_departure=int(center_bad[k]),footprint_road_departure=int(foot_bad[k]),
            min_clearance_m=float(gap) if np.isfinite(gap) else None,
            min_platoon_clearance_m=float(gap_inter[k]) if np.isfinite(gap_inter[k]) else None,
            safety_event_count=int(bg[k] or inter[k])+int(center_bad[k]),
            mean_speed_mps=float(speed[:,k].mean()),mean_longitudinal_progress_speed_mps=float(progress[:,k].mean()),
            distance_mean_m=float(speed[:,k].mean()*DT),
            rms_longitudinal_jerk_mps3=float(lon_jerk[k-2]) if k>=2 else None,
            rms_lateral_jerk_mps3=float(lat_jerk[k-2]) if k>=2 else None,
            max_abs_lateral_accel_mps2=float(lat_acc[k-1]) if k>=1 else None))
    return sample,frames


def _lane_index(x):
    return str(x[0]),str(x[1]),int(x[2])


def observed_env(network, state, dimensions, lane_indices, n, t):
    """Apollo adapter uses the same live planner on an observed-state snapshot."""
    actors = []
    for i,(s,dim) in enumerate(zip(state,dimensions)):
        actors.append(SimpleNamespace(position=s[:2].copy(),heading=float(s[2]),speed=float(s[3]),
            body_vx_mps=float(s[4]),body_vy_mps=float(s[5]),measured_acceleration=s[6:8].copy(),
            yaw_rate_rad_s=float(s[8]),LENGTH=float(dim[0]),WIDTH=float(dim[1]),
            lane_index=_lane_index(lane_indices[i]) if i<n else None))
    return SimpleNamespace(road=SimpleNamespace(network=network),controlled_vehicles=actors[:n],
                           background_vehicles=actors[n:],time=float(t))


def _as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)


def prepare_trace(runtime, features, origins, dimensions, env, seed):
    """Reset independent intent and prepare observed-only runtime arguments."""
    runtime._control_delegate.reset()
    runtime._control_delegate.deterministic_seed=int(seed)
    anchor = runtime.model.anchor_manager
    for name in vars(anchor):
        if name.startswith('last_'):
            setattr(anchor,name,None)
    return dict(jtp_inputs={'ready':True},a1_road_geometry=features,
            platoon_inputs=dict(time_s=env.time,vehicle_ids=list(range(len(origins))),
                                dimensions=dimensions[:len(origins)],pose0=origins,
                                current_controls=features['koopman_control_hist_si'][:,-1]))


def predict(runtime,method,features,origins,dimensions,env,targets,seed, *, return_timing=False):
    """No expert future is passed into any planner. Reset planner-owned intent."""
    def sync():
        if method != 'apollo_em' and runtime.device.type == 'cuda':
            import torch
            torch.cuda.synchronize(runtime.device)
    if method.startswith('trace_'):
        inputs = prepare_trace(runtime, features, origins, dimensions, env, seed)
        sync(); start=time.perf_counter()
        result=runtime.infer(features, **inputs)
        sync(); elapsed=(time.perf_counter()-start)*1000
        poses=local_to_world(_as_numpy(result['pose'])[:,1:],origins)
    elif method=='transfuser_ar':
        sync(); start=time.perf_counter()
        result=runtime.infer(features)
        sync(); elapsed=(time.perf_counter()-start)*1000
        xy=_as_numpy(result['trajectory_dense']); yaw=_as_numpy(result['trajectory_dense_heading'])
        # A stationary planned point has no velocity direction; retain last heading.
        speed=np.linalg.norm(_as_numpy(result['trajectory_dense_velocity']),axis=-1)
        yaw=yaw.copy()
        for k in range(H):
            yaw[:,k]=np.where(speed[:,k]>1e-4,yaw[:,k],yaw[:,k-1] if k else 0.)
        poses=local_to_world(np.concatenate((xy,yaw[...,None]),-1),origins)
    elif method=='apollo_em':
        runtime._intents=[];runtime._intent_vehicles=()
        start=time.perf_counter()
        result=runtime.plan_batch(env,{'lane index':targets})
        elapsed=(time.perf_counter()-start)*1000
        if any(not np.allclose(p['time_s'],np.arange(1,H+1)*DT,atol=1e-7) for p in result):
            raise ValueError('Apollo output does not match the common 10 Hz horizon')
        poses=np.stack([np.column_stack((p['xy'],p['heading'])) for p in result])
    else:
        raise ValueError(method)
    if poses.shape!=(len(origins),H,3) or not np.isfinite(poses).all() or not np.isfinite(elapsed) or elapsed<0:
        raise ValueError(f'Invalid complete selected trajectory/latency: {method}')
    if not return_timing:
        return poses,elapsed
    jtp_ms = float(result['jtp_latency_ms']) if method.startswith('trace_') else 0.0
    timing = planning_timing(elapsed, jtp_ms)
    return poses,elapsed,timing


def planning_timing(total_ms, jtp_ms):
    """Legacy comparison for profile_latency only, never used in formal OL metrics."""
    if not np.isfinite([total_ms, jtp_ms]).all() or min(total_ms, jtp_ms) < 0:
        raise ValueError('Invalid planning/JTP latency')
    remaining = total_ms - jtp_ms
    if remaining < -max(1e-6, total_ms * 1e-6):
        raise ValueError('JTP latency exceeds complete planning latency')
    return dict(jtp_latency_ms=jtp_ms, planning_latency_without_jtp_ms=max(0., remaining))


def time_lead(runtime, method, features, origins, dims, env, targets, seed):
    """Time one lead-truck call while retaining the other vehicles as observations."""
    from highway_env.planner.diffusion.common.stage_timing import collect_stages
    trace = method.startswith('trace_')
    single = {k: v[:1] for k, v in features.items()}
    observed = SimpleNamespace(**vars(env))
    observed.controlled_vehicles = env.controlled_vehicles[:1]
    observed.background_vehicles = env.controlled_vehicles[1:] + env.background_vehicles
    with collect_stages(getattr(runtime, 'device', None)) as times:
        _, elapsed = predict(runtime, method, single, origins[:1], dims, observed, targets[:1], seed)
    row = dict(runtime_ms=elapsed, risk_ms=times['risk_ms'], selection_ms=times['selection_ms'],
               total_latency_ms=elapsed - times['risk_ms'] - times['selection_ms'])
    if trace:
        if not {'risk_ms', 'selection_ms', *single_latency.MODULES}.issubset(times):
            raise RuntimeError(f'Incomplete TRACE timing: {list(times)}')
        row.update(times)
    return single_latency.validate(row, trace)


def samples(root,manifest,scenarios,cases,stride,cap, *, include_ltr=False):
    """One synchronized platoon frame per sample, not three unrelated ego rows."""
    from data_pipeline.raw_expert_dataset import RawExpertDataset
    from .runner import sha256_file
    from highway_env.road.road import RoadNetwork
    index=0
    for rec in manifest['accepted']:
        if rec['scenario'] not in scenarios or rec['physical_case'] not in cases:
            continue
        raw=root/'episodes'/rec['name']; truth=root/'truth'/rec['name']
        if sha256_file(raw)!=rec['raw_sha256'] or sha256_file(truth)!=rec['truth_sha256']:
            raise ValueError(f'Test inventory changed: {rec["name"]}')
        with np.load(raw,allow_pickle=False) as data,np.load(truth,allow_pickle=False) as actor:
            # All data are from the same isolated expert episode, including map.
            n=int(actor['n_ego']); states=actor['states']; dims=actor['dimensions']; times=actor['time_s']
            lane_indices=actor['lane_indices']; route=actor['progress_reference']
            network=RoadNetwork.from_config(json.loads(str(actor['network_json'])))
            if n!=manifest['platoon_size'] or not np.allclose(np.diff(times),DT,atol=1e-6):
                raise ValueError('Expert platoon/grid mismatch')
            keys=(*RawExpertDataset.FEATURE_KEYS,*RawExpertDataset.ROAD_KEYS,*RawExpertDataset.CONTEXT_KEYS)
            features_all={k:data[k] for k in keys}
            if include_ltr:
                features_all['koopman_ltr0'] = data['koopman_ltr0']
            frame_ids=data['frame_index']; ego_ids=data['ego_index']
            targets_all=data['road_target_lane_index']; truth_local=data['trucksim_future_poses']
            for k in sorted(np.unique(frame_ids))[::stride][:cap]:
                k=int(k)
                rows=np.flatnonzero(frame_ids==k); rows=rows[np.argsort(ego_ids[rows])]
                if list(ego_ids[rows])!=list(range(n)) or k+H>=len(states):
                    raise ValueError('Incomplete synchronized expert test sample')
                f={key:array[rows].copy() for key,array in features_all.items()}
                origins=f['koopman_pose0_si'].astype(float)
                reference=states[k+1:k+H+1,:n,:3].transpose(1,0,2)
                bg=states[k+1:k+H+1,n:,:3].transpose(1,0,2)
                # Verify raw future label and snapshot are aligned; yaw is circular.
                reconstructed=local_to_world(truth_local[rows],origins)
                if (not np.allclose(origins[:,:2],states[k,:n,:2],atol=2e-3,rtol=0)
                    or not np.allclose(reconstructed[...,:2],reference[...,:2],atol=2e-3,rtol=0)
                    or not np.allclose(np.sin(reconstructed[...,2]-reference[...,2]),0,atol=2e-4)
                    or np.any(np.cos(reconstructed[...,2]-reference[...,2])<.99999)):
                    raise ValueError(f'Observed/reference time alignment failed: {rec["name"]}:{k}')
                # The observed environment contains only the current snapshot.
                env=observed_env(network,states[k],dims,lane_indices[k],n,times[k])
                identity=dict(sample_index=index,episode_index=rec['episode_index'],expert_seed=rec['seed'],
                    frame_index=k,scenario=rec['scenario'],physical_case=rec['physical_case'],
                    reference_sha256=hashlib.sha256(f'{rec["raw_sha256"]}:{rec["truth_sha256"]}:{k}'.encode()).hexdigest())
                yield identity,f,origins,dims,env,[_lane_index(x) for x in targets_all[rows]],reference,bg,route
                index+=1


def main(argv=None):
    from .runner import ROOT,METHODS,load_evaluation_config,resolve_path,sha256_file,_method_specs
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eval-config',default='evaluation/comparative_planning/config.yaml')
    p.add_argument('--dataset-root');p.add_argument('--output-dir')
    p.add_argument('--physical-cases');p.add_argument('--scenarios')
    p.add_argument('--samples-per-episode',type=int);p.add_argument('--stride',type=int)
    p.add_argument('--checkpoint-k2-fuel');p.add_argument('--checkpoint-k2-vt-cpfm');p.add_argument('--checkpoint-transfuser-ar')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--check-only',action='store_true')
    mode.add_argument('--latency-plot-only',action='store_true',
                      help='Only draw the TRACE latency violin from saved single-vehicle samples')
    args=p.parse_args(argv);os.chdir(ROOT)
    _,cfg=load_evaluation_config(args.eval_config);oc=cfg['open_loop']
    root=resolve_path(args.dataset_root or oc['dataset_root']);out=resolve_path(args.output_dir or oc['results_dir'])
    scenarios=args.scenarios.split(',') if args.scenarios else cfg['scenarios']

    def plot_latency():
        from .open_loop_visualization import plot_trace_latency, TRACE_METHODS
        plot_trace_latency(out, cfg['primary_physical_case'], scenarios,
                           {m: cfg['methods'][m]['label'] for m in TRACE_METHODS})

    if args.latency_plot_only:
        plot_latency()
        return 0
    dataset_manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if dataset_manifest['protocol']!=DATA_PROTOCOL or dataset_manifest['split']!='test' or dataset_manifest['seed_overlap_count']!=0:
        raise ValueError('Expected dedicated independent expert test dataset with actual actor truth')
    cases=args.physical_cases.split(',') if args.physical_cases else cfg['payload_physical_cases']
    stride=args.stride if args.stride is not None else int(oc['frame_stride'])
    cap=args.samples_per_episode if args.samples_per_episode is not None else int(oc['samples_per_episode'])
    if stride<=0 or cap<=0:
        raise ValueError('Positive sample stride and cap required')
    seed=int(oc['inference_seed']); jtp=resolve_path(cfg['jtp_config'])
    specs=_method_specs(cfg,dict(trace_k2_fuel=args.checkpoint_k2_fuel,trace_k2_vt_cpfm=args.checkpoint_k2_vt_cpfm,transfuser_ar=args.checkpoint_transfuser_ar),METHODS)
    # Check selection and data alignment before loading runtimes for full runs.
    identities=[s[0] for s in samples(root,dataset_manifest,scenarios,cases,stride,cap)]
    required={(c,s) for c in cases for s in scenarios}
    if not identities or {(i['physical_case'],i['scenario']) for i in identities}!=required:
        raise ValueError('Selected expert test data do not cover every requested stratum')
    reference_hash=hashlib.sha256(json.dumps(identities,sort_keys=True).encode()).hexdigest()
    if args.check_only:
        print(f'[OPEN LOOP CHECK OK] {len(identities)} synchronized frames, 4 methods, 40 nodes');return 0
    if out.exists():
        raise FileExistsError(f'Use a new open-loop output directory: {out}')
    out.mkdir(parents=True)
    from .inference_worker import _create_runtime
    from .apollo_em.adapter import ApolloEMRuntime
    from .apollo_em.geometry import points_on_drivable_road
    from highway_env.planner.diffusion.common.background_prediction import PREDICTION_PROTOCOL
    for method in METHODS:
        spec=specs[method]; dest=out/method;dest.mkdir()
        runtime=(ApolloEMRuntime(spec['config']) if method=='apollo_em' else
                 _create_runtime(method,spec['config'],spec['checkpoint'],jtp,True))
        records=[];frames=[];predictions=[]
        for identity,features,origins,dims,env,targets,reference,bg,route in samples(root,dataset_manifest,scenarios,cases,stride,cap):
            # Future arrays are used strictly after the planner call returns.
            if not records:
                for _ in range(single_latency.WARMUP):
                    time_lead(runtime,method,features,origins,dims,env,targets,seed)
            timing=time_lead(runtime,method,features,origins,dims,env,targets,seed)
            poses,_=predict(runtime,method,features,origins,dims,env,targets,seed)
            metric,nodes=evaluate_plan(poses,reference,bg,dims,origins,lambda points: points_on_drivable_road(env,points),route)
            key=dict(identity,inference_seed=seed)
            records.append(dict(key,**metric,**timing))
            frames.extend(dict(key,**node) for node in nodes)
            predictions.append(poses.astype(np.float32))
            if len(records)%20==0:
                print(f'[OPEN LOOP] {method}: {len(records)}/{len(identities)}',flush=True)
        write_csv(dest/'samples.csv',records);write_csv(dest/'frames.csv',frames)
        np.savez_compressed(dest/'predictions.npz',poses_world=np.stack(predictions),sample_index=np.arange(len(records)))
        meta=spec['metadata']
        manifest=dict(protocol=PROTOCOL,method=method,dataset=str(root),split='test',data_source='trucksim',
            trajectory_source='trucksim_closed_loop',trajectory_stage='final_selected',horizon_steps=H,dt_s=DT,
            checkpoint_sha256=meta['checkpoint_sha256'],config_sha256=meta['config_sha256'],
            jtp_enabled=True,jtp_config_sha256=sha256_file(jtp),reference_sha256=reference_hash,
            dataset_manifest_sha256=sha256_file(root/'manifest.json'),samples_per_seed=len(records),seeds=[seed],
            background_prediction=PREDICTION_PROTOCOL if method.startswith('trace_') else 'baseline_original',
            collision_truth='actual synchronized background future, predicted controlled trajectories',
            road_definition='center of each planned vehicle in full drivable road union',
            sample_unit='one synchronized platoon frame',intent_reset='independent planning per sample',
            latency_protocol=single_latency.PROTOCOL, latency_batch_size=1, latency_warmup=single_latency.WARMUP,
            latency_definition='Lead truck synchronized runtime minus risk diagnostics and candidate scoring. JTP includes projection and application. Diffusion includes encoding and DDIM. Koopman excludes JTP internals.',
            latency_means=single_latency.summarize(records))
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        del runtime
    plot_latency()
    print(f'[OPEN LOOP DONE] {out}');return 0

if __name__=='__main__':
    raise SystemExit(main())

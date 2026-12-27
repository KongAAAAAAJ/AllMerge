"""Run isolated A1 stage timing and paired planner equivalence checks."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from highway_env.planner import a1_batch, a1_anchor_builder, adaptive_anchors
from highway_env.planner.a1_anchor_manager import A1_ROAD_GEOMETRY_KEYS
from .inference_worker import _create_runtime
from .open_loop import predict, samples
from .reporting import write_csv
from .runner import load_evaluation_config, resolve_path


def measure(manager, f, device, size, fast):
    """Exclusive, synchronized timings in ms. CPU stages run on host inputs."""
    roads = {k:f[k][:size] for k in A1_ROAD_GEOMETRY_KEYS}
    ego = f['ego_state'][:size]
    features = {k:torch.as_tensor(v,device=device) for k,v in dict(roads,ego_state=ego).items()}
    if fast:
        features['_a1_host'] = (ego,roads)
    times = Counter()
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    with ExitStack() as stack:
        def wrap(obj, name, label):
            fn = getattr(obj,name)
            def timed(*args,**kwargs):
                before = sum(times.values())
                start = time.perf_counter()
                out = fn(*args,**kwargs)
                if label == 'transfer':
                    sync()
                field = label
                if name == '_rollout_many' and kwargs.get('return_dense'):
                    field = 'dense'
                times[field] += (time.perf_counter()-start)*1000 - (sum(times.values())-before)
                return out
            stack.enter_context(patch.object(obj,name,timed))
        wrap(manager,'_numpy','transfer')
        wrap(torch,'as_tensor','transfer')
        if fast:
            for name in ('roads','controls','rollout','distances','choose'):
                wrap(a1_batch,name,name)
        else:
            cb = manager.builder.candidate_builder
            wrap(a1_anchor_builder,'compact_map_features','roads')
            wrap(cb.base,'_extract_lane_polylines','roads')
            wrap(adaptive_anchors,'_forward_polyline','roads')
            wrap(cb,'build_control_single','controls')
            wrap(cb,'_rollout_many','rollout')
            wrap(adaptive_anchors,'_joint_pairwise_distance','distances')
            wrap(a1_anchor_builder,'select_diverse_anchors','choose')
        sync()
        start = time.perf_counter()
        result = manager.select(features)
        sync()
        total = (time.perf_counter()-start)*1000
        times['assembly_other'] = total-sum(times.values())
        times['total'] = total
    return result, times


def check_planner(runtime, method, frame, size, seed, fast):
    _,f,origins,dims,env,targets = frame[:6]
    manager = runtime.model.anchor_manager
    select, infer = manager.select, runtime.infer
    captured = {}
    def select_path(features):
        if not fast:
            features.pop('_a1_host',None)
        return select(features)
    def capture(*args,**kwargs):
        result = infer(*args,**kwargs)
        captured['status'] = result['jtp_status']
        captured['constraints'] = bool(result['jtp_projector_constraints_satisfied'])
        captured['modes'] = [v['selected_mode'] for v in result['platoon_diagnostics']]
        captured['safety'] = [[bool(v[stage][key]) for stage in ('pre_projection','post_projection','final_platoon')
            for key in ('safe_mask','collision_margin_violation','ttc_violation','road_violation','stability_violation')]
            for v in result['platoon_diagnostics']]
        return result
    with patch.object(manager,'select',select_path),patch.object(runtime,'infer',capture):
        poses,_ = predict(runtime,method,{k:v[:size] for k,v in f.items()},origins[:size],dims,env,targets[:size],seed)
    return poses,captured


def verify_candidates(builder, frames, output):
    """Compare the entire raw pool and ordered anchor indices before planning."""
    cb = builder.candidate_builder
    rows = []
    for identity, f, *_ in frames:
        ego = f['ego_state']
        geometry = {k:f[k] for k in A1_ROAD_GEOMETRY_KEYS}
        controls, trajectories, dense, indices = a1_batch.build(builder, ego, geometry)
        pool, valid = a1_batch.controls(cb, ego, *a1_batch.roads(cb, ego, geometry))
        for i,state in enumerate(ego):
            maps, mask = adaptive_anchors.compact_map_features({k:v[i] for k,v in geometry.items()})
            old = cb.build_single(ego_state=state,map_polylines=maps,map_valid_mask=mask,
                                  target_acceleration=float(state[2]))
            ids = adaptive_anchors.select_diverse_anchors(
                *(torch.from_numpy(old[k][None]) for k in
                  ('coarse_controls','coarse_trajectories','mode_valid_mask')),
                num_selected=builder.num_selected,trajectory_weight=builder.trajectory_weight,
                control_weight=builder.control_weight)[0].numpy()
            np.testing.assert_array_equal(valid[i],old['mode_valid_mask'])
            np.testing.assert_array_equal(indices[i],ids)
            selected = old['coarse_controls'][ids]
            _,future = cb._rollout_many(selected,float(state[0]),return_dense=True)
            row = dict(**identity,vehicle=i,indices_match=True,mask_match=True)
            for field,actual,expected in [('pool',pool[i],old['coarse_controls']),
                                          ('controls',controls[i],selected),
                                          ('coarse',trajectories[i],old['coarse_trajectories'][ids]),
                                          ('dense',dense[i,:,1:],future)]:
                np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
                row[field+'_max_error'] = float(np.abs(actual-expected).max())
            rows.append(row)
    write_csv(output/'candidate_checks.csv', rows)
    print(len(rows),'candidate checks passed',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--candidates-only',action='store_true')
    args = parser.parse_args()
    _,cfg = load_evaluation_config('evaluation/comparative_planning/config.yaml')
    oc = cfg['open_loop']
    root = resolve_path(oc['dataset_root'])
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True,exist_ok=True)
    if args.candidates_only:
        from highway_env.planner.a1_anchor_manager import A1AnchorManager
        import yaml
        config = yaml.safe_load(resolve_path('configs/anchors/a1.yaml').read_text(encoding='utf-8'))
        manager = A1AnchorManager(max_steer_rad=config['a1']['max_steer_rad'])
        return verify_candidates(manager.builder,samples(root,manifest,cfg['scenarios'],
            cfg['payload_physical_cases'],oc['frame_stride'],oc['samples_per_episode']),args.output)
    frames = [next(samples(root,manifest,[scene],[case],oc['frame_stride'],oc['samples_per_episode']))
              for case in cfg['payload_physical_cases'] for scene in cfg['scenarios']]
    checks, stages = [], []
    for method in ('trace_k2_fuel','trace_k2_vt_cpfm'):
        spec = cfg['methods'][method]
        rt = _create_runtime(method,resolve_path(spec['config']),resolve_path(spec['checkpoint']),
                             resolve_path(cfg['jtp_config']),True)
        for size in (1,3):
            for frame in frames:
                comparison = [check_planner(rt,method,frame,size,oc['inference_seed'],fast)
                              for fast in (False,True)]
                (p1,d1),(p2,d2) = comparison
                if d1 != d2:
                    raise ValueError((method,frame[0],size,d1,d2))
                np.testing.assert_allclose(p1,p2,atol=1e-4,rtol=1e-5)
                checks.append(dict(**frame[0],method=method,batch=size,max_pose_error=np.max(abs(p1-p2)),
                                   status=d1['status'],modes=d1['modes'],safety_match=True))
                if method == 'trace_k2_fuel':
                    results = []
                    for fast in (False,True):
                        result,times = measure(rt.model.anchor_manager,frame[1],rt.device,size,fast)
                        results.append(result)
                        stages.append(dict(**frame[0],batch=size,version='optimized' if fast else 'baseline',
                            **{k:times[k] for k in ('transfer','roads','controls','rollout','distances',
                                                     'choose','dense','assembly_other','total')}))
                    for k in results[0]:
                        torch.testing.assert_close(results[0][k],results[1][k],rtol=1e-5,atol=1e-5)
            print(method,size,len(checks),'paired checks passed',flush=True)
    write_csv(args.output/'planner_checks.csv',checks)
    write_csv(args.output/'a1_stages.csv',stages)


if __name__ == '__main__':
    main()

"""Jerk & Control Smoothness Audit V1. Requires installed Comparative V4.
python -m evaluation.jerk_control_audit.run --help
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from .metrics import H,DT,signals,summarize,recover_controls,rms
from .capture import capture,arr

METHODS=('trace_k2_fuel','trace_k2_vt_cpfm')


def write_csv(path, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def aggregate(rows, keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for key,g in sorted(groups.items()):
        out=dict(zip(keys,key),vehicle_mode_records=len(g),unique_samples=len({r['sample_index'] for r in g}))
        for field in sorted({k for r in g for k in r if k.endswith('_rms')}):
            node_field=field[:-4]+'_nodes'
            vals=[(r[field],r[node_field]) for r in g if r.get(field) is not None]
            if vals:
                x,w=np.array(vals).T
                out[field]=float(np.sqrt(np.average(x*x,weights=w)))
                out[field+'_record_p95']=float(np.percentile(x,95))
                out[field+'_total_nodes']=int(w.sum())
        result.append(out)
    return result


def to_local(pose,origin):
    p=np.asarray(pose,dtype=np.float64).copy(); o=np.asarray(origin,dtype=float)
    x=p[...,0]-o[0];y=p[...,1]-o[1];c,s=np.cos(o[2]),np.sin(o[2])
    p[...,0]=c*x+s*y;p[...,1]=-s*x+c*y
    p[...,2]=np.arctan2(np.sin(p[...,2]-o[2]),np.cos(p[...,2]-o[2]))
    return p


class TruthCache:
    def __init__(self,root,manifest):
        self.root=root;self.lookup={int(r['episode_index']):r['name'] for r in manifest['accepted']};self.key=None
    def get(self,identity,n):
        e=int(identity['episode_index']);k=int(identity['frame_index'])
        if e!=self.key:
            name=self.lookup[e]
            with np.load(self.root/'episodes'/name,allow_pickle=False) as z:
                self.frames=z['frame_index'];self.egos=z['ego_index'];self.hist=z['koopman_control_hist_si']
            with np.load(self.root/'truth'/name,allow_pickle=False) as z:self.states=z['states']
            self.key=e
        u,count=recover_controls(self.frames,self.egos,self.hist,k,n)
        # V4 truth schema: x,y,heading,speed,body_vx,body_vy,ax,ay,yaw_rate.
        s=self.states[k:k+H+1,:n,:].transpose(1,0,2)
        if s.shape!=(n,H+1,9):raise ValueError('Unexpected V4 actor truth schema')
        return s,u,count


def fuel_gradient_probe(model,data,f,ctx):
    """Selected-mode local sensitivity, not a full network training gradient."""
    import torch
    from highway_env.planner.diffusion.common.fuel import compute_fuel_objective
    device=ctx['koopman_pose0_si'].device;dtype=ctx['koopman_pose0_si'].dtype
    idx=np.arange(len(data['selected_mode']));mode=data['selected_mode']
    a=torch.as_tensor(data['anchor_u'][idx,mode],device=device,dtype=dtype)[:,None]
    u=torch.as_tensor(data['diffusion_u'][idx,mode],device=device,dtype=dtype)[:,None].detach().requires_grad_(True)
    source=model._fuel_source();params=model._fuel_parameters() if source=='vt_cpfm' else None
    def fuel(pred):return compute_fuel_objective(pred,ctx['koopman_payload_kg'],source,params=params,dt=DT)[:,0]
    with torch.no_grad():denom=fuel(model._all_predictions(a,f,ctx))
    with torch.enable_grad():
        total=fuel(model._all_predictions(u,f,ctx))
        grad=torch.autograd.grad(total.sum(),u)[0][:,0]
    eps=float(model.loss_config['fuel'].get('relative_epsilon',1e-8))
    weight=float(model._relative_fuel_weight())
    data['fuel_grad']=arr(grad);data['fuel_grad_relative_weighted']=arr(grad*weight/denom.clamp_min(eps)[:,None,None]);data['fuel_grad_anchor_fuel_l']=arr(denom)
    if not all(np.isfinite(data[k]).all() for k in ('fuel_grad','fuel_grad_relative_weighted','fuel_grad_anchor_fuel_l')):raise ValueError('Nonfinite fuel gradient probe')
    return [dict(anchor_fuel_l=float(data['fuel_grad_anchor_fuel_l'][i]),relative_weight=weight,
        **{f'{name}_{axis}_{kind}':val for name in ('fuel_grad','fuel_grad_relative_weighted') for j,axis in enumerate(('accel','steer')) for kind,val in [('rms',rms(data[name][i,:,j])),('time_diff_rms',rms(np.diff(data[name][i,:,j])/DT))]}) for i in idx]


def analyze_sample(identity,method,seed,data,actual,expert,u_expert,prefix,model,f,ctx):
    import torch
    rows=[];timelines=[];pairs=[]
    n,m=data['valid'].shape
    base=dict(identity,method=method,inference_seed=seed)
    def add(i,stage,mode,p,x=None,u=None,**extra):
        sig=signals(p,x,u,data['previous_u'][i] if u is not None else None)
        row=dict(base,ego_index=i,stage=stage,mode=int(mode),horizon_steps=len(p)-1,**extra,**summarize(sig));rows.append(row)
        # Save squared node values (only per selected stages; candidate raw arrays saved separately).
        if stage not in ('anchor_all','diffusion_all'):
            for name in ('position_jerk','velocity_jerk_aligned','body_acceleration_rate','command_rate'):
                if name not in sig:continue
                for k,v in enumerate(sig[name]):
                    offset=3 if name.startswith('position') or name=='velocity_jerk_aligned' else 2
                    timelines.append(dict(base,ego_index=i,stage=stage,signal=name,time_s=round((k+offset)*DT,8),lon=float(v[0]),lat=float(v[1])))
        return row
    expert_pose=np.stack([to_local(expert[i,:,:3],data['origin'][i]) for i in range(n)])
    expert_states=expert[:,:,[4,5,8]]
    data['expert_pose']=expert_pose;data['expert_states']=expert_states;data['expert_u_prefix']=u_expert
    replay=None
    if prefix>=3:
        with torch.no_grad():
            inp=torch.as_tensor(u_expert,device=ctx['koopman_pose0_si'].device,dtype=ctx['koopman_pose0_si'].dtype)[:,None]
            replay=model._all_predictions(inp,f,ctx)
        data['expert_replay_pose']=arr(replay['poses'][:,0]);data['expert_replay_states']=arr(replay['states'][:,0])
    for i in range(n):
        add(i,'expert_truth',-1,expert_pose[i],expert_states[i])
        if prefix>=3:
            add(i,'expert_truth_matched_prefix',-1,expert_pose[i,:prefix+1],expert_states[i,:prefix+1],u_expert[i])
            add(i,'expert_control_replay',-1,data['expert_replay_pose'][i],data['expert_replay_states'][i],u_expert[i])
        for label in ('hold','zero'):
            add(i,'constant_'+label,-1,data[label+'_pose'][i],data[label+'_states'][i],data[label+'_u'][i])
        chosen=int(data['selected_mode'][i]); alt=int(data['fuel_zero_mode'][i]);valid=data['valid'][i]
        if not valid[chosen] or not valid[alt]:raise ValueError('Invalid selected candidate')
        all_rows={}
        for mode in np.flatnonzero(valid):
            for label in ('anchor','diffusion'):
                extra={}
                if label=='diffusion':
                    extra={k:float(data[k][i,mode]) for k in ('candidate_safe_mask','candidate_violation_count','candidate_violation_severity','candidate_scores','candidate_fuel_total','candidate_progress_m')}
                all_rows[label,int(mode)]=add(i,label+'_all',mode,data[label+'_pose'][i,mode],data[label+'_states'][i,mode],data[label+'_u'][i,mode],**extra)
        def picked(label,mode,stage):return add(i,stage,mode,data[label+'_pose'][i,mode],data[label+'_states'][i,mode],data[label+'_u'][i,mode])
        a=picked('anchor',chosen,'anchor_selected_mode');d=picked('diffusion',chosen,'diffusion_selected');b=picked('diffusion',alt,'fuel_zero_local_rescore')
        j=add(i,'jtp_final',chosen,data['final_pose'][i],data['final_states'][i],data['final_u'][i])
        pool=[all_rows['diffusion',int(k)] for k in np.flatnonzero(valid)]
        pair=dict(base,ego_index=i,selected_mode=chosen,fuel_zero_mode=alt,selection_changed=int(chosen!=alt),
            selected_safe=int(data['candidate_safe_mask'][i,chosen]),fuel_zero_safe=int(data['candidate_safe_mask'][i,alt]),
            selected_predicted_fuel_l=float(data['candidate_fuel_total'][i,chosen]),fuel_zero_predicted_fuel_l=float(data['candidate_fuel_total'][i,alt]),
            selected_progress_m=float(data['candidate_progress_m'][i,chosen]),fuel_zero_progress_m=float(data['candidate_progress_m'][i,alt]),
            expert_control_prefix_steps=prefix,jtp_status=str(actual['jtp_status']),
            initial_vx_error_mps=float(data['diffusion_states'][i,chosen,0,0]-expert_states[i,0,0]),
            initial_vy_error_mps=float(data['diffusion_states'][i,chosen,0,1]-expert_states[i,0,1]),
            initial_yaw_rate_error_radps=float(data['diffusion_states'][i,chosen,0,2]-expert_states[i,0,2]),
            jtp_accel_correction_rms=rms(data['final_u'][i,:,0]-data['diffusion_u'][i,chosen,:,0]),
            jtp_steer_correction_rms=rms(data['final_u'][i,:,1]-data['diffusion_u'][i,chosen,:,1]))
        for field in ('position_jerk_lon_rms','position_jerk_lat_rms','command_rate_lon_rms','command_rate_lat_rms','velocity_jerk_aligned_lon_rms','velocity_jerk_aligned_lat_rms'):
            pair.update({f'{stage}_{field}':r[field] for stage,r in [('anchor',a),('diffusion',d),('fuel_zero',b),('jtp',j)]})
            pair['diffusion_minus_anchor_'+field]=d[field]-a[field];pair['jtp_minus_diffusion_'+field]=j[field]-d[field];pair['fuel_zero_minus_selected_'+field]=b[field]-d[field]
            pair['selected_candidate_percentile_'+field]=100*sum(r[field]<=d[field] for r in pool)/len(pool)
        pairs.append(pair)
    return rows,timelines,pairs


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-config',default='evaluation/comparative_planning/config.yaml')
    parser.add_argument('--dataset-root');parser.add_argument('--output-dir');parser.add_argument('--physical-cases');parser.add_argument('--scenarios')
    parser.add_argument('--samples-per-episode',type=int);parser.add_argument('--stride',type=int);parser.add_argument('--inference-seed',type=int)
    parser.add_argument('--checkpoint-k2-fuel');parser.add_argument('--checkpoint-k2-vt-cpfm');parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--fuel-gradient',action='store_true',help='Additional selected-mode frozen fuel sensitivity probe; no optimizer')
    args=parser.parse_args(argv)
    from evaluation.comparative_planning.runner import ROOT,load_evaluation_config,resolve_path,sha256_file,_method_specs
    from evaluation.comparative_planning.open_loop import samples
    from evaluation.comparative_planning.open_loop_data import PROTOCOL as DATA_PROTOCOL
    from evaluation.comparative_planning.inference_worker import _create_runtime
    from highway_env.planner.diffusion.common.background_prediction import PREDICTION_PROTOCOL
    os.chdir(ROOT)
    _,cfg=load_evaluation_config(args.eval_config);oc=cfg['open_loop']
    root=resolve_path(args.dataset_root or oc['dataset_root']);out=resolve_path(args.output_dir or 'G:/all_merge/outputs/compare/jerk_control_audit_v1')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest['protocol']!=DATA_PROTOCOL or manifest['split']!='test' or manifest['seed_overlap_count']!=0:raise ValueError('Requires validated V4 independent test data')
    cases=args.physical_cases.split(',') if args.physical_cases else cfg['payload_physical_cases'];scenes=args.scenarios.split(',') if args.scenarios else cfg['scenarios']
    stride=args.stride if args.stride is not None else int(oc['frame_stride']);cap=args.samples_per_episode if args.samples_per_episode is not None else int(oc['samples_per_episode']);seed=args.inference_seed if args.inference_seed is not None else int(oc['inference_seed'])
    if stride<=0 or cap<=0:raise ValueError('Positive stride/cap required')
    specs=_method_specs(cfg,dict(trace_k2_fuel=args.checkpoint_k2_fuel,trace_k2_vt_cpfm=args.checkpoint_k2_vt_cpfm),METHODS)
    jtp=resolve_path(cfg['jtp_config']);identities=[r[0] for r in samples(root,manifest,scenes,cases,stride,cap)]
    if not identities or {(r['physical_case'],r['scenario']) for r in identities}!={(c,s) for c in cases for s in scenes}:raise ValueError('Missing requested sample strata')
    print(f'[AUDIT CHECK] {len(identities)} paired platoon samples; seed={seed}; 2 methods',flush=True)
    if args.check_only:return 0
    out.mkdir(parents=True,exist_ok=False);raw=out/'raw';raw.mkdir()
    all_rows=[];all_pairs=[];gradient_rows=[];timeline_groups=defaultdict(lambda:np.zeros(3,dtype=np.float64))
    for method in METHODS:
        spec=specs[method];runtime=_create_runtime(method,spec['config'],spec['checkpoint'],jtp,True)
        if runtime.model.ctrl_cfg.horizon_steps!=H or not np.isclose(runtime.model.ctrl_cfg.dt,DT):raise ValueError('Expected V4 40-step 10-Hz model')
        cache=TruthCache(root,manifest);dest=raw/method;dest.mkdir();method_rows=[];method_pairs=[]
        for index,(identity,features,origins,dims,env,targets,reference,bg,route) in enumerate(samples(root,manifest,scenes,cases,stride,cap)):
            if identity!=identities[index]:raise ValueError('Sample identity changed during audit')
            data,actual,f,ctx=capture(runtime,features,origins,dims,env.time,seed)
            # Labels and future histories are read only after actual planner call.
            expert,u,prefix=cache.get(identity,len(origins))
            if not np.allclose(expert[:,1:,:2],reference[...,:2],atol=2e-3,rtol=0):raise ValueError('Expert reference not aligned')
            rows,timelines,pairs=analyze_sample(identity,method,seed,data,actual,expert,u,prefix,runtime.model,f,ctx)
            if args.fuel_gradient:
                for i,g in enumerate(fuel_gradient_probe(runtime.model,data,f,ctx)):
                    gradient_rows.append(dict(identity,method=method,inference_seed=seed,ego_index=i,**g))
            method_rows.extend(rows);method_pairs.extend(pairs)
            for r in timelines:
                key=tuple(r[k] for k in ('method','physical_case','scenario','stage','signal','time_s'))
                timeline_groups[key]+=np.array([r['lon']**2,r['lat']**2,1])
            data['expert_control_prefix_steps']=np.asarray(prefix)
            np.savez_compressed(dest/f"sample_{identity['sample_index']:06d}.npz",**data)
            if index%10==0 or index+1==len(identities):print(f'[AUDIT] {method} {index+1}/{len(identities)}',flush=True)
        write_csv(out/(method+'_stage_records.csv'),method_rows);write_csv(out/(method+'_paired.csv'),method_pairs)
        all_rows.extend(method_rows);all_pairs.extend(method_pairs);del runtime
    write_csv(out/'stage_summary.csv',aggregate(all_rows,('method','stage')))
    write_csv(out/'stage_by_case_scenario.csv',aggregate(all_rows,('method','physical_case','scenario','stage')))
    write_csv(out/'paired_stage_changes.csv',all_pairs)
    write_csv(out/'time_profiles.csv',[dict(zip(('method','physical_case','scenario','stage','signal','time_s'),k),lon_rms=float(np.sqrt(v[0]/v[2])),lat_rms=float(np.sqrt(v[1]/v[2])),observations=int(v[2])) for k,v in sorted(timeline_groups.items())])
    write_csv(out/'sample_inventory.csv',identities)
    write_csv(out/'fuel_gradient_probe.csv',gradient_rows)
    # Preserve all sample/control data; figure generation is independent.
    meta=dict(protocol='jerk_control_smoothness_audit_v1',dataset=str(root),dataset_manifest_sha256=sha256_file(root/'manifest.json'),sample_identity_sha256=hashlib.sha256(json.dumps(identities,sort_keys=True).encode()).hexdigest(),sample_count=len(identities),seed=seed,dt=DT,horizon_steps=H,stride=stride,cap=cap,cases=cases,scenarios=scenes,jtp_config_sha256=sha256_file(jtp),background_prediction=PREDICTION_PROTOCOL,methods={m:specs[m]['metadata'] for m in METHODS},counterfactual='local fuel weight zero with actual communicated obstacle trajectories fixed; no counterfactual JTP or platoon propagation',expert_commands='recovered contiguous observed requested-command prefix; no padding',audit_not_latency_benchmark=True,fuel_gradient_probe=args.fuel_gradient)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'[AUDIT DONE] {out}',flush=True);return 0

if __name__=='__main__':raise SystemExit(main())

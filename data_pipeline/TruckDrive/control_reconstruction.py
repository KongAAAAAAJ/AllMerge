"""Cab-center trajectory contract; nominal rear axle is internal to kinematic inversion.

Outputs are sidecars aligned to P1 Cab-center frames. No actuator or chassis truth is fabricated.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import yaml
from .preprocess import SCHEMA
from .geometry import local_poses, wrap


def direction(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def nominal_rear(cab_poses, offset_m):
    """Signed longitudinal shift from annotated cab center to assumed rear axle."""
    return cab_poses[..., :2] + offset_m * direction(cab_poses[...,2])


def fit_velocity(times, xy, i, first, last):
    # Degree two, local actual clock, endpoint derivative; require 3 points.
    if last-first < 3:
        return np.full(2,np.nan)
    x = times[first:last]-times[i]
    p = xy[first:last]-xy[i]
    return np.linalg.lstsq(np.column_stack((np.ones_like(x),x,x*x)),p,rcond=None)[0][1]


def causal_velocity(times, xy, window):
    out = np.full_like(xy,np.nan,dtype=np.float64)
    # Reset history at any missing or non-10 Hz transition. No future access.
    start=0
    for i in range(len(times)):
        if i and (abs(times[i]-times[i-1]-.1)>.015 or not np.isfinite(xy[i-1]).all()): start=i
        if np.isfinite(xy[i]).all(): out[i]=fit_velocity(times,xy,i,max(start,i-window+1),i+1)
    return out


def speed_heading(velocity, yaw):
    """Body yaw is observed; project rear-point velocity along that axis."""
    return np.column_stack((np.sum(velocity*direction(yaw),axis=-1),yaw))


def invert(states, times, wheelbase, min_speed):
    dt=np.diff(times); v=states[:,0]; yaw=states[:,1]
    vm=(v[:-1]+v[1:])*.5
    valid=(np.isfinite(states[:-1]).all(axis=-1)&np.isfinite(states[1:]).all(axis=-1)&(vm>=min_speed)&(abs(dt-.1)<=.015))
    u=np.full((len(dt),2),np.nan)
    u[valid,0]=np.diff(v)[valid]/dt[valid]
    u[valid,1]=np.arctan(wheelbase*wrap(np.diff(yaw))[valid]/(vm[valid]*dt[valid]))
    return u,valid


def rollout(controls, initial_speed, dt, wheelbase):
    """Same midpoint bicycle discretization as TRACE common/kinematics.py."""
    p=np.zeros((len(controls)+1,3)); v=np.zeros(len(p)); v[0]=initial_speed
    for i,(a,delta) in enumerate(controls):
        v[i+1]=max(v[i]+a*dt,0.)
        vm=(v[i]+v[i+1])*.5; dyaw=vm*np.tan(delta)*dt/wheelbase
        p[i+1,:2]=p[i,:2]+vm*dt*direction(p[i,2]+.5*dyaw)
        p[i+1,2]=p[i,2]+dyaw
    return p,v


def future_states(times,xy,yaw,causal,i,H,window):
    # Future expert labels are offline; do not use any data after t+H.
    # Current state remains causal, identical to the history endpoint.
    out=np.empty((H+1,2)); out[0]=causal[i]
    half=window//2
    for j in range(i+1,i+H+1):
        start=max(0,min(j-half,i+H+1-window)); end=min(i+H+1,start+window)
        out[j-i]=fit_velocity(times,xy,j,start,end)
    return speed_heading(out,yaw[i:i+H+1])


def reconstruct(data,cfg):
    vcfg=cfg['vehicle']; c=cfg['reconstruction']; L=float(vcfg['wheelbase_m']); dt=.1; H=40
    t=np.asarray(data['pose_time'],float); cab=data['cab_pose_world']; yaw=cab[:,2]
    if len(t) != len(cab) or np.any(np.diff(t) <= 0):
        raise ValueError('P1 multi-rate contract requires Cab states on the monotonic 10 Hz Pose timeline')
    offset=float(vcfg['cab_center_to_rear_axle_m']); rear=nominal_rear(cab,offset)
    causal=causal_velocity(t,rear,int(c['causal_window']))
    causal_yaw=np.asarray(data['cab_pose_causal_world'],dtype=np.float64)[:,2]
    if len(causal_yaw) != len(t):
        raise ValueError('P1 causal Cab yaw must align with the Pose master timeline')
    causal_state=speed_heading(causal,causal_yaw)
    u_hist_all,hist_valid=invert(causal_state,t,L,c['min_speed_mps'])
    rows=[]
    for row,i in enumerate(data['frame_index']):
        i=int(i); hist=np.arange(i-4,i+1); fut=np.arange(i,i+H+1)
        fs=future_states(t,rear,yaw,causal,i,H,int(c['future_window']))
        # Current yaw is causal; only future target states may use interpolated annotations.
        fs[0,1]=causal_yaw[i]
        u,valid=invert(fs,t[fut],L,c['min_speed_mps'])
        limits=np.array([c['max_accel_mps2'],c['max_steer_rad']]); valid &= (abs(u)<=limits).all(axis=1)
        hu=u_hist_all[hist[:-1]]; hv=hist_valid[hist[:-1]] & (abs(hu)<=limits).all(axis=1)
        # P1 stores causal history/current reference and interpolated future targets.
        # Reuse the exact P1 frame to avoid changing the P1/P2 alignment contract.
        origin=np.asarray(data['pose0_world'][row],dtype=np.float64)
        hp=np.asarray(data['ego_pose_history'][row],dtype=np.float64)
        fp=np.asarray(data['trajectory_poses'][row],dtype=np.float64)
        if origin.shape != (3,) or hp.shape != (5,3) or fp.shape != (41,3):
            raise ValueError('P1 multi-rate window has invalid pose tensor shapes')
        pred=np.full_like(fp,np.nan); speeds=np.full(H+1,np.nan)
        if valid.all():
            pred,speeds=rollout(u,fs[0,0],dt,L)
            pred[:,:2]+=np.array([offset,0.])-offset*direction(pred[:,2])
        err=np.linalg.norm(pred[:,:2]-fp[:,:2],axis=1)
        native_mask=np.asarray(data['trajectory_observed_mask'][row],dtype=bool)
        eval_mask=native_mask.copy(); eval_mask[0]=False
        native_errors=err[eval_mask]
        native_last=int(np.flatnonzero(native_mask)[-1])
        rows.append(dict(frame_index=i,sync_key=data['sync_key'][row],pose0_world=origin,
            ego_pose_history=hp,trajectory_poses=fp,kinematic_history_speed=causal_state[hist,0],kinematic_future_speed=fs[:,0],
            reconstructed_control_hist=hu,reconstructed_expert_controls=u,control_history_valid_mask=hv,control_future_valid_mask=valid,
            forward_trajectory_poses=pred,forward_speed=speeds,forward_native_observation_mask=native_mask,
            forward_ade_m=float(np.mean(native_errors)) if native_errors.size else np.nan,forward_fde_m=float(err[native_last]),
            history_complete=hv.all(),future_complete=valid.all(),training_ready=False))
    out={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    out.update(nominal_payload_kg=np.float32(vcfg['nominal_payload_kg']),nominal_road_mu=np.float32(vcfg['nominal_road_mu']),
               wheelbase_m=np.float32(L),cab_center_to_rear_axle_m=np.float32(vcfg['cab_center_to_rear_axle_m']),
               schema_version=np.array('trace_truckdrive_control_v2'),reference_point=np.array('cab_bbox_center'),
               method=np.array('kinematic_body_heading_midpoint'),heading_source=np.array('cab_annotation'))
    return out


def summarize(out):
    n=len(out['frame_index']); hist=out['history_complete']; future=out['future_complete']; u=out['reconstructed_expert_controls']; valid=out['control_future_valid_mask']; h=out['reconstructed_control_hist']; hv=out['control_history_valid_mask']
    def metrics(x):
        x=x[np.isfinite(x)]; return dict(mean=float(np.mean(x)),median=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(np.max(x))) if len(x) else None
    return dict(windows=n,history_complete=int(hist.sum()),future_complete=int(future.sum()),both_complete=int((hist&future).sum()),
        history_valid_steps=int(hv.sum()),future_valid_steps=int(valid.sum()),history_total_steps=int(hv.size),future_total_steps=int(valid.size),
        forward_ade_m=metrics(out['forward_ade_m']),forward_fde_m=metrics(out['forward_fde_m']),
        future_abs_accel_mps2=metrics(abs(u[...,0][valid])),future_abs_steer_deg=metrics(abs(np.rad2deg(u[...,1][valid]))),
        history_abs_accel_mps2=metrics(abs(h[...,0][hv])),history_abs_steer_deg=metrics(abs(np.rad2deg(h[...,1][hv]))),
        training_ready=False)


def visualize(out,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid=np.flatnonzero(out['future_complete']); selected=valid[np.linspace(0,len(valid)-1,min(9,len(valid)),dtype=int)] if len(valid) else []
    fig,ax=plt.subplots(3,3,figsize=(13,10),squeeze=False)
    for a,i in zip(ax.flat,selected):
        gt=out['trajectory_poses'][i]; p=out['forward_trajectory_poses'][i]
        a.plot(gt[:,0],gt[:,1],label='Observed Cab center'); a.plot(p[:,0],p[:,1],'--',label='Reconstructed rollout'); a.set_title(f'frame {out["frame_index"][i]} | ADE {out["forward_ade_m"][i]:.3f} m'); a.set_xlabel('x [m]'); a.set_ylabel('y [m]'); a.grid(alpha=.25)
    if len(selected): ax.flat[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path/'01_forward_reconstruction.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
    for i in selected:
        u=out['reconstructed_expert_controls'][i]; axes[0].plot(np.arange(40)*.1,u[:,0],label=str(out['frame_index'][i])); axes[1].plot(np.arange(40)*.1,np.rad2deg(u[:,1]))
    axes[0].set_ylabel('a [m/s²]'); axes[1].set_ylabel('Front steer [deg]'); axes[1].set_xlabel('Time [s]'); axes[0].legend(ncol=5,fontsize=8); fig.tight_layout(); fig.savefig(path/'02_controls.png',dpi=160); plt.close(fig)


def run(root,output,cfg):
    root=Path(root); output=Path(output)
    if root.resolve()==output.resolve(): raise ValueError('P2 output must differ from P1 dataset')
    manifest=json.loads((root/'reports/manifest.json').read_text(encoding='utf-8'))
    if manifest.get('timeline_policy') != 'pose_10hz_box_5hz_lane_1hz_causal_v1':
        raise ValueError('P1 must be regenerated with the multi-rate Pose-master timeline installer')
    if manifest['schema_version']!=SCHEMA or manifest['reference_point']!='cab_bbox_center' or manifest['platoon_size']!=1 or not manifest['complete']: raise ValueError('Cab-center P1 schema v2 required; regenerate with preprocess_truckdrive')
    if manifest['trajectory']['dt_s']!=.1 or manifest['trajectory']['history_steps']!=5 or manifest['trajectory']['horizon_steps']!=40: raise ValueError('expected 5/40 at 10 Hz')
    if (output/'manifest.json').exists(): raise ValueError('choose a new P2 output directory')
    (output/'scenes').mkdir(parents=True,exist_ok=True); reports=[]
    for record in manifest['scene_files']:
        with np.load(root/'scenes'/record['name'],allow_pickle=False) as data: out=reconstruct(data,cfg)
        np.savez_compressed(output/'scenes'/record['name'],**out)
        report=dict(scene_id=record['scene_id'],**summarize(out)); reports.append(report); print(json.dumps(report,ensure_ascii=False))
        if cfg['reconstruction']['visualize']:
            path=output/'diagnostics'/record['scene_id']; path.mkdir(parents=True,exist_ok=True); visualize(out,path)
    (output/'quality_report.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps(dict(schema_version='trace_truckdrive_control_v2',source_dataset=str(root.resolve()),splits=manifest['splits'],scene_files=manifest['scene_files'],config=cfg,timeline_policy=manifest['timeline_policy'],training_ready=False,control_semantics='kinematic equivalent, not actuator command',reference_point='cab_bbox_center',internal_kinematic_reference='nominal rear axle',future_controls='offline consistency diagnostics only'),indent=2),encoding='utf-8')
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--output-root',required=True); p.add_argument('--config',default='configs/data/truckdrive_control_reconstruction.yaml'); args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf-8')); run(args.root,args.output_root,cfg)

if __name__=='__main__': main()

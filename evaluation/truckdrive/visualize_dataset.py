"""Five diagnostic plots and a small actual A1/DataLoader smoke test."""
from pathlib import Path
import argparse
import json
import numpy as np
from data_pipeline.truckdrive.dataset import TruckDriveExpertDataset


def draw_box(ax,p,dim,color,alpha=.8):
    from matplotlib.patches import Polygon
    l,w=dim; x,y,yaw=p; c,s=np.cos(yaw),np.sin(yaw)
    vertices=np.array([[l/2,w/2],[l/2,-w/2],[-l/2,-w/2],[-l/2,w/2]])@np.array([[c,s],[-s,c]])+[x,y]
    ax.add_patch(Polygon(vertices,closed=True,facecolor=color,edgecolor=color,alpha=alpha))


def local_plot(ax,f,t,meta,show_expert=True):
    g=f['road_lane_geometry'].numpy(); mask=f['road_lane_point_mask'].numpy(); degraded=t['road_lane_degraded'].numpy()
    cur=int(f['road_current_lane_slot']); tar=int(f['road_target_lane_slot'])
    for i in np.flatnonzero(f['road_lane_mask'].numpy()):
        line=g[i,mask[i]]; color='tab:orange' if degraded[i] else '.55'
        ax.plot(line[:,2],line[:,3],color=color,lw=.9); ax.plot(line[:,4],line[:,5],color=color,lw=.9)
        ax.plot(line[:,0],line[:,1],color='tab:blue' if i==cur else 'tab:green' if i==tar else '.7',ls='--',lw=1)
    if show_expert:
        p=t['trajectory_poses'].numpy(); ax.plot(p[:,0],p[:,1],'k-',lw=1.6,label='expert reference pose')
    target=f['target_point'].numpy(); ax.scatter(*target,marker='*',c='tab:green',s=65,label='conditional target')
    for j,(row,valid) in enumerate(zip(f['agent_states'].numpy(),f['agent_valid_mask'].numpy())):
        if valid: draw_box(ax,[row[0],row[1],np.arctan2(row[6],row[7])],row[8:10],'tab:gray',.65)
    for body,dim,color in zip(t['ego_body_poses_hist'][-1].numpy(),t['ego_body_dimensions'].numpy(),('tab:blue','tab:orange')):
        draw_box(ax,body,dim,color,.8)
    ax.scatter(0,0,c='k',s=12); ax.set(xlim=(-35,160),ylim=(-25,25),xlabel='ego x [m]',ylabel='ego y [m]'); ax.set_aspect('equal',adjustable='box'); ax.grid(alpha=.18)
    ax.set_title(f"{meta['scene_id']} sync {meta['sync_key']} | causal map {meta['map_sync_key']}")


def run_diagnostics(root,split='smoke',output=None,max_anchor_samples=9):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch
    from torch.utils.data import DataLoader,Subset
    from highway_env.planner.a1_anchor_manager import A1AnchorManager
    from highway_env.planner.diffusion.config.experiment import load_mode_yaml
    root=Path(root); out=Path(output or root/'diagnostics'); out.mkdir(parents=True,exist_ok=True)
    ds=TruckDriveExpertDataset(root,split)
    # Use the actual installed model and anchor configuration; reference geometry
    # is not yet validated for this physical truck, so this is only an interface test.
    cfg=load_mode_yaml('configs/train/diffusion.yaml'); control=cfg['control']; ac=cfg['anchors']
    manager=A1AnchorManager(ac,num_selected=int(cfg['model'].get('num_modes',10)),
        control_steps=40,dt=.1,wheelbase_m=float(control['wheelbase_m']),
        max_accel_mps2=float(control['max_accel_mps2']),max_steer_rad=float(control['max_steer_rad']))
    indices=np.unique(np.linspace(0,len(ds)-1,min(max_anchor_samples,len(ds)),dtype=int)).tolist()
    loader=DataLoader(Subset(ds,indices),batch_size=3,shuffle=False,num_workers=0)
    counts=[]; controls=[]; dense=[]
    for f,t,m in loader:
        assert t['platoon_reference_poses'].shape[1:]==(0,41,3)
        assert f['ego_state'].shape[1:]==(14,)
        with torch.no_grad(): a=manager.select(f)
        assert torch.isfinite(a['coarse_controls']).all() and torch.isfinite(a['a1_dense_trajectories']).all()
        counts.extend(a['mode_valid_mask'].sum(1).tolist()); controls.extend(a['coarse_controls'].cpu().numpy()); dense.extend(a['a1_dense_trajectories'].cpu().numpy())
    # Select the first complete non-degraded example for geometry plots; the A1
    # checks above include evenly spaced samples, including degraded sections.
    index=indices[0]
    f,t,meta=ds[index]; shard=Path(meta['shard_path']); row=meta['shard_sample_index']
    with np.load(shard,allow_pickle=False) as z:
        maps=json.loads(z['lane_maps_json'].item()); pos=z['pose_world']; track=z['track_states']; valid=z['track_valid']; classes=z['track_classes']; box_pose=z['box_pose_indices']; time=z['pose_time']; motion=z['pose_motion']; rpy=z['pose_localization_rpy']; cab=z['cab_pose_world']; cab_motion=z['cab_motion_world']; box_time=z['box_time']
        frame=int(z['frame_index'][row]); bodies=z['ego_body_indices'];
        fig,ax=plt.subplots(figsize=(13,5))
        for snap in maps:
            for lane in snap['lanes']:
                for k in ('left','right'):
                    q=np.asarray(lane[k]); ax.plot(*q.T,color='tab:orange' if lane['degraded'] else '.65',alpha=.18,lw=.8)
        ax.plot(*pos[:,:2].T,color='tab:gray',ls='--',label='raw localization reference')
        ax.plot(*cab[:,:2].T,color='tab:blue',label='Cab-center planning reference')
        for i in range(track.shape[1]):
            keep=valid[:,i]
            if keep.any() and any(s.startswith('Vehicle-') for s in classes[keep,i]):
                xy=track[:,i,:2].copy(); xy[~keep]=np.nan; ax.plot(*xy.T,color='.35',alpha=.35,lw=.8)
        for j in np.flatnonzero(valid[frame]):
            if classes[frame,j].startswith('Vehicle-'): draw_box(ax,track[frame,j,:3],track[frame,j,7:9],'tab:blue' if j in bodies[frame] else 'tab:gray',.7)
        ax.set(xlabel='global x [m]',ylabel='global y [m]',title='Observed map snapshots and vehicle tracks (offline audit only)'); ax.axis('equal'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'01_scene_global.png',dpi=150); plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,4)); local_plot(ax,f,t,meta); fig.tight_layout(); fig.savefig(out/'02_trace_local.png',dpi=150); plt.close(fig)
        fig,axs=plt.subplots(3,2,figsize=(12,8),sharex=True)
        # Cab-center motion is estimated from observations; localization attitude is diagnostic only.
        for ax,values,title in zip(axs.ravel(),(np.linalg.norm(cab_motion[:,:2],axis=1),cab_motion[:,2],cab_motion[:,3],cab_motion[:,4],np.rad2deg(rpy[:,0]),np.rad2deg(rpy[:,1])),('Cab planar speed [m/s]','Cab global ax [m/s²]','Cab global ay [m/s²]','Cab heading rate [rad/s]','localization roll [deg]','localization pitch [deg]')):
            ax.plot(box_time if len(values)==len(box_time) and title.startswith('Cab') else time,values); ax.set_ylabel(title); ax.grid(alpha=.2)
        axs[-1,0].set_xlabel('time [s]'); axs[-1,1].set_xlabel('time [s]'); fig.tight_layout(); fig.savefig(out/'03_motion_states.png',dpi=150); plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,4)); local_plot(ax,f,t,meta)
        for candidate in dense[0]: ax.plot(candidate[:,0],candidate[:,1],color='tab:red',alpha=.7,lw=1.)
        ax.set_title('A1 interface smoke: 10 candidate trajectories (existing TRACE vehicle parameters)'); fig.tight_layout(); fig.savefig(out/'04_a1_anchors.png',dpi=150); plt.close(fig)
        fig,axs=plt.subplots(2,1,figsize=(12,6),height_ratios=(2,1)); ax=axs[0]
        sequence=np.concatenate((t['ego_body_poses_hist'][-1:].numpy(),t['ego_body_poses_future'].numpy()),axis=0)
        dims=np.concatenate((t['ego_body_dimensions'][None].numpy(),t['ego_body_dimensions_future'].numpy()),axis=0)
        for step in (0,10,20,30,40):
            for j,color in enumerate(('tab:blue','tab:orange')): draw_box(ax,sequence[step,j],dims[step,j],color,.25+.12*step/10)
        for j,color in enumerate(('tab:blue','tab:orange')): ax.plot(*sequence[:,j,:2].T,color=color,lw=1.4)
        ax.autoscale_view(); ax.set_aspect('equal',adjustable='box'); ax.set(xlabel='ego x [m]',ylabel='ego y [m]',title='Observed tractor and trailer boxes (not a dynamic rollout)'); ax.grid(alpha=.2)
        angle=np.r_[t['ego_articulation_hist'][-1].item(),t['ego_articulation_future'].numpy()]; axs[1].plot(np.arange(41)*.1,np.rad2deg(angle)); axs[1].set(xlabel='future time [s]',ylabel='cab yaw − trailer yaw [deg]'); axs[1].grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/'05_articulation.png',dpi=150); plt.close(fig)
    report=dict(samples_in_split=len(ds),anchor_samples=len(indices),anchor_indices=indices,valid_modes=counts,control_shape=list(np.asarray(controls).shape),dense_shape=list(np.asarray(dense).shape),
        training_ready=False,notes='A1 only; no diffusion encoder or K2 execution. Existing TruckSim anchor geometry is not calibrated for TruckDrive.')
    (out/'smoke_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); return report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--split',default='smoke'); p.add_argument('--output'); p.add_argument('--max-anchor-samples',type=int,default=9)
    a=p.parse_args(); run_diagnostics(a.root,a.split,a.output,a.max_anchor_samples)

if __name__=='__main__': main()

"""Build single-ego 10 Hz windows with strict continuity and causal inputs."""
from collections import Counter
import numpy as np
from .geometry import local_poses,local_vector,wrap
from .feature_builder import build_features,RejectedWindow


def build_windows(scene,tracks,maps,cfg):
    h=cfg['trajectory']['history_steps']; H=cfg['trajectory']['horizon_steps']; dt=cfg['trajectory']['dt_s']; stride=cfg['trajectory']['stride_steps']
    rows=[]; rejected=Counter(); box_pose=np.array([f.pose_index for f in scene.boxes]); box_time=np.array([f.time for f in scene.boxes]); map_indices=np.array([v[0] for v in maps]);
    body_idx=tracks['ego_body_indices']; poses=tracks['pose_world']; motion=tracks['pose_motion']; raw=tracks['track_states']
    for t in range(h-1,len(scene.boxes)-H,stride):
        hist=np.arange(t-h+1,t+1); fut=np.arange(t+1,t+H+1); all_idx=np.r_[hist,fut]; pidx=box_pose[all_idx]; clock=scene.times[pidx]
        grid=np.arange(len(all_idx))*dt
        if (np.any(np.diff(pidx)!=1) or np.max(abs(clock-clock[0]-grid))>.015
                or np.max(abs(box_time[all_idx]-box_time[all_idx[0]]-grid))>.015):
            rejected['non_contiguous_10hz']+=1; continue
        if (body_idx[all_idx]<0).any(): rejected['missing_ego_body']+=1; continue
        m=np.searchsorted(map_indices,box_pose[t],side='right')-1
        if m<0 or box_time[t]-maps[m][1]>cfg['road_geometry']['max_snapshot_age_s'] or maps[m][1]>box_time[t]+1e-6:
            rejected['no_causal_map']+=1; continue
        origin=poses[box_pose[t]]; hp=poses[box_pose[hist]]; fp=poses[box_pose[fut]]
        if not np.isfinite(motion[box_pose[hist]]).all(): rejected['missing_history_motion']+=1; continue
        try: features,quality=build_features(origin,motion[box_pose[t]],fp,maps[m][2],tracks,t,cfg)
        except RejectedWindow as e: rejected[str(e)]+=1; continue
        body=raw[all_idx[:,None],body_idx[all_idx]]; body_pose=local_poses(body[...,:3],origin); articulation=wrap(body[...,0,2]-body[...,1,2])
        local_future=local_poses(fp,origin).astype(np.float32); pose_hist=local_poses(hp,origin).astype(np.float32)
        local_motion=motion[box_pose[hist]].copy()
        # History velocity/acceleration are expressed in each historical body frame.
        for i,pose in enumerate(hp):
            local_motion[i,:2]=local_vector(local_motion[i,:2],pose[2]); local_motion[i,2:4]=local_vector(local_motion[i,2:4],pose[2])
        n=cfg['features']['max_agents']; af=np.zeros((n,H+1,3),np.float32); am=np.zeros((n,H+1),bool); ad=np.zeros((n,H+1,2),np.float32)
        for i,j in enumerate(quality['agent_track_slots']):
            if j<0: continue
            time_idx=np.r_[t,fut]; valid=tracks['track_valid'][time_idx,j]; am[i]=valid
            af[i,valid]=local_poses(raw[time_idx[valid],j,:3],origin); ad[i,valid]=raw[time_idx[valid],j,7:9]
        row={**features,**quality,'trajectory_poses':np.vstack((np.zeros((1,3),np.float32),local_future)),
             'trajectory_dense':local_future[:,:2], 'trajectory':local_future[4::5,:2],
             'ego_pose_history':pose_hist,'ego_motion_history':local_motion.astype(np.float32),
             'ego_body_poses_hist':body_pose[:h].astype(np.float32),'ego_body_poses_future':body_pose[h:].astype(np.float32),
             'ego_body_dimensions':body[h-1,:,7:9].astype(np.float32),'ego_body_dimensions_history':body[:h,:,7:9].astype(np.float32),
             'ego_body_dimensions_future':body[h:,:,7:9].astype(np.float32),'ego_articulation_hist':articulation[:h].astype(np.float32),
             'ego_articulation_future':articulation[h:].astype(np.float32),
             'agent_future_poses':af,'agent_future_valid_mask':am,'agent_future_dimensions':ad,
             'platoon_reference_poses':np.empty((0,H+1,3),np.float32), 'ego_index':np.int64(0),
             'frame_index':np.int64(t),'sync_key':np.int64(scene.boxes[t].sync),'pose0_world':origin,
             'pose_timestamp_s':clock[h-1],'annotation_timestamp_s':box_time[t], 'map_timestamp_s':maps[m][1],
             'map_sync_key':scene.sync[maps[m][0]],'dense_dt':np.float32(dt),'trajectory_horizon_s':np.float32(H*dt),
             'training_ready':False}
        rows.append(row)
    arrays={k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
    return arrays,dict(rejected)

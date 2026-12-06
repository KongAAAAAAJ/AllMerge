"""Convert observed tracks and lane graph to TRACE's existing tensor contract."""
import numpy as np
from .geometry import arc, interpolate, local_point, local_poses, local_vector, project, wrap
from .lane_map import lane_match, connected


class RejectedWindow(ValueError):
    """A sample lacks the observed geometry required for its feature contract."""


def build_features(pose, motion, future, lanes, tracks, t, cfg):
    f=cfg['features']; g=cfg['road_geometry']
    current=lane_match(lanes,pose)
    if current is None: raise RejectedWindow('no_current_lane')
    _,cur,s0,offset,heading,dist=current
    c=lanes[cur]; _,_,_,_,w=c.sample(np.array([s0]))
    if dist>float(w[0])/2+1.0: raise RejectedWindow('ego_outside_observed_lane')
    # Future position determines only the offline intent label, not the target point.
    target=lane_match(lanes,future[-1],connected(lanes,cur))
    if target is None: raise RejectedWindow('no_target_lane')
    _,tar,ts,_,_,td=target
    _,_,_,_,tw=lanes[tar].sample(np.array([ts]))
    if td>float(tw[0])/2+1.0: raise RejectedWindow('target_outside_observed_map')
    v=local_vector(motion[:2],pose[2]); a=local_vector(motion[2:4],pose[2])
    if not np.isfinite(np.r_[v,a,motion[4]]).all(): raise RejectedWindow('missing_ego_motion')
    # Steering commands/feedback and chassis roll/pitch are unavailable. Localization
    # Euler angles are saved separately and not silently substituted for chassis state.
    ego=np.array([*v,*a,motion[4],np.nan,np.nan,offset,np.sin(pose[2]-heading),np.cos(pose[2]-heading),
                  np.nan,np.nan,np.nan,np.nan],np.float32)
    observed=np.zeros(14,bool); estimated=np.isfinite(ego)
    n=f['max_agents']; states=np.zeros((n,11),np.float32); mask=np.zeros(n,bool); slots=np.full(n,-1,np.int64)
    # Prediction-time actor features use only observations available at or before t.
    raw=tracks.get('track_states_causal',tracks['track_states'])[t]
    valid_tracks=tracks.get('track_valid_causal',tracks['track_valid'])[t]
    classes=tracks.get('track_classes_causal',tracks['track_classes'])[t]
    indices=[i for i in np.flatnonzero(valid_tracks) if classes[i].startswith('Vehicle-') and not classes[i].startswith('Vehicle-EgoVehicle-')]
    indices=sorted(indices,key=lambda i:(float(np.linalg.norm(raw[i,:2]-pose[:2])),tracks['track_ids'][i]))
    for i,j in enumerate([j for j in indices if np.linalg.norm(raw[j,:2]-pose[:2])<=f['agent_radius_m']][:n]):
        row=raw[j]; dyaw=wrap(row[2]-pose[2]); states[i]=[*local_point(row[:2],pose),*local_vector(row[3:5]-motion[:2],pose[2]),
              *local_vector(row[5:7]-motion[2:4],pose[2]),np.sin(dyaw),np.cos(dyaw),row[7],row[8],0.]
        mask[i]=True; slots[i]=j
    speed=float(np.linalg.norm(v)); forward=float(np.clip(speed*(4.+g['reaction_margin_s'])+g['distance_margin_m'],g['forward_min_m'],g['forward_max_m']))
    backward=g['backward_range_m']; selected=[]
    for key,lane in lanes.items():
        p,s,_,_=project(lane.center,pose[:2]); xy=local_point(p[0],pose)
        if key in (cur,tar) or (-backward<=xy[0]<=forward and abs(xy[1])<=g['lateral_range_m']):
            selected.append((0 if key==cur else 1 if key==tar else 2,float(np.linalg.norm(xy)),key,float(s[0])))
    selected.sort(); selected=selected[:g['max_lanes']]
    L,P=g['max_lanes'],g['max_points_per_lane']; geom=np.zeros((L,P,9),np.float32); pm=np.zeros((L,P),bool); lm=np.zeros(L,bool)
    meta=np.zeros((L,7),np.float32); conn=np.zeros((L,L),bool); degraded=np.zeros(L,bool); ids=np.full(L,-1,np.int64)
    types=np.full((L,2),'',dtype='U64'); lateral=np.zeros((L,2),bool); directed=np.zeros((L,L),bool)
    mp=np.zeros((f['max_map_polylines'],f['map_points'],10),np.float32); mm=np.zeros(len(mp),bool); target_poly=None
    cur_slot=tar_slot=-1; lane_ranges={}
    for i,(priority,_,key,s) in enumerate(selected):
        lane=lanes[key]; length=arc(lane.center)[-1]; start=max(0.,s-backward); end=min(length,s+forward)
        if end-start<.01: raise RejectedWindow('degenerate_lane_preview')
        count=min(P,max(2,int(np.ceil((end-start)/g['point_spacing_m']))+1)); ss=np.linspace(start,end,count)
        ce,le,ri,yaw,width=lane.sample(ss)
        # Do not synthesize symmetric lane edges or fill unknown speed limits.
        geom[i,:count]=np.column_stack((local_point(ce,pose),local_point(le,pose),local_point(ri,pose),wrap(yaw-pose[2]),width,ss))
        pm[i,:count]=True; lm[i]=True; ids[i]=key; degraded[i]=lane.degraded; types[i]=lane.line_types
        meta[i]=[0.,length,s,start,end,(end-start)/(count-1),priority]
        lane_ranges[key]=(s,length,end-s)
        if key==cur: cur_slot=i
        if key==tar: tar_slot=i
        lateral[i]=[key in c.left_ids,key in c.right_ids]
        for j,(_,_,other,_) in enumerate(selected):
            directed[i,j]=other in lane.next
            conn[i,j]=other in lane.next+lane.left_ids+lane.right_ids
        if i<len(mp):
            ss=np.linspace(max(0.,s-f['map_backward_range_m']),min(length,s+f['map_forward_range_m']),f['map_points'])
            ce,_,_,yaw,width=lane.sample(ss); angle=wrap(yaw-pose[2]); poly=np.column_stack((local_point(ce,pose),np.sin(angle),np.cos(angle),width,
                np.zeros(len(ss)),np.full(len(ss),key==cur),np.full(len(ss),key in c.left_ids),np.full(len(ss),key in c.right_ids),np.full(len(ss),key==tar)))
            mp[i]=poly; mm[i]=True
            if key==tar: target_poly=poly.astype(np.float32)
    if min(cur_slot,tar_slot)<0 or target_poly is None: raise RejectedWindow('required_lane_not_selected')
    # For a longitudinal successor, count the distance from the current segment,
    # not from the target segment's start. For a lateral target, project ego on
    # that lane and subtract any forward gap to its first observed point.
    lookahead=float(np.clip(speed*4.,20.,120.)); budget=lookahead
    queue=[(cur,[cur])]; visited={cur}; route=None
    while queue:
        k,path=queue.pop(0)
        if k==tar: route=path; break
        for nxt in lanes[k].next:
            if nxt in lanes and nxt not in visited:
                visited.add(nxt); queue.append((nxt,path+[nxt]))
    if route is None:
        key=tar; s=lane_ranges[tar][0]; route=[tar]
        projected=interpolate(lanes[key].center,s)
        budget=max(0.,budget-max(0.,float(local_point(projected,pose)[0])))
    else:
        key=cur; s=lane_ranges[cur][0]
    seen=set(); truncated=False
    while True:
        lane=lanes[key]; length=arc(lane.center)[-1]
        if s+budget<=length: break
        next_keys=[k for k in lane.next if k in lanes and k not in seen and k!=key]
        if not next_keys: truncated=True; break
        d=lane.center[-1]-lane.center[-2]; yaw=np.arctan2(d[1],d[0])
        def rank(k):
            q=lanes[k].center; e=q[1]-q[0]
            return (np.linalg.norm(q[0]-lane.center[-1])+2*abs(wrap(np.arctan2(e[1],e[0])-yaw)),k)
        nxt=route[route.index(key)+1] if key in route and route.index(key)+1<len(route) and route[route.index(key)+1] in next_keys else min(next_keys,key=rank)
        gap=float(np.linalg.norm(lanes[nxt].center[0]-lane.center[-1]))
        if gap>5. or budget<length-s+gap: truncated=True; break
        seen.add(key); budget-=length-s+gap; key=nxt; s=0.
    target_point=local_point(interpolate(lanes[key].center,min(s+budget,arc(lanes[key].center)[-1])),pose)
    body_indices=tracks.get('ego_body_indices_causal',tracks['ego_body_indices'])[t]
    if (body_indices < 0).any(): raise RejectedWindow('missing_ego_body')
    ego_bodies=tracks.get('track_states_causal',tracks['track_states'])[t,body_indices]
    ego_body_poses=local_poses(ego_bodies[:,:3],pose).astype(np.float32)
    ego_body_dimensions=ego_bodies[:,7:9].astype(np.float32)
    ego_articulation_angle=np.float32(wrap(ego_body_poses[0,2]-ego_body_poses[1,2]))
    features=dict(ego_state=ego,agent_states=states,agent_valid_mask=mask,map_polylines=mp,map_valid_mask=mm,
                  target_point=target_point.astype(np.float32),target_lane_polyline=target_poly,
                  road_lane_geometry=geom,road_lane_point_mask=pm,road_lane_mask=lm,road_lane_meta=meta,road_lane_connections=conn,
                  road_current_lane_slot=np.int64(cur_slot),road_target_lane_slot=np.int64(tar_slot),
                  ego_body_poses_initial=ego_body_poses,ego_body_dimensions=ego_body_dimensions,
                  ego_articulation_angle=ego_articulation_angle)
    quality=dict(ego_state_observed_mask=observed,ego_state_estimated_mask=estimated,agent_track_slots=slots,
                 road_lane_degraded=degraded,road_lane_ids=ids,road_lane_line_types=types,road_lane_directed_connections=directed,
                 road_lane_lateral_roles=lateral,road_current_forward_m=np.float32(lane_ranges[cur][2]),
                 road_target_forward_m=np.float32(lane_ranges[tar][2]),road_preview_requested_m=np.float32(forward),
                 map_quality_ok=bool(not degraded[cur_slot] and not degraded[tar_slot]),
                 target_intent_source='future_expert_lane',speed_limit_observed=False,
                 target_point_truncated=truncated)
    return features,quality

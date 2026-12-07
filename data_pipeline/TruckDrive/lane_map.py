"""Snapshot-local graph with real boundaries; no use of future map observations."""
from dataclasses import dataclass
import numpy as np
from .geometry import arc, clean_line, global_points, project, interpolate, wrap


def refs(value):
    if isinstance(value, str):
        return [int(x) for x in value.split()]
    return [int(x) for x in value] if isinstance(value, list) else [int(value)]


@dataclass
class Lane:
    key: int
    center: np.ndarray
    left: np.ndarray
    right: np.ndarray
    degraded: bool
    line_types: tuple
    current: bool
    prev: list
    next: list
    left_ids: list
    right_ids: list

    def sample(self,s):
        c=interpolate(self.center,s)
        l=project(self.left,c)[0]; r=project(self.right,c)[0]
        # Tangent from center segment; actual boundaries remain independently observed.
        a=arc(self.center); idx=np.clip(np.searchsorted(a,s,side='right')-1,0,len(a)-2)
        d=np.diff(self.center,axis=0)[idx]; yaw=np.arctan2(d[:,1],d[:,0]); width=np.linalg.norm(l-r,axis=1)
        return c,l,r,yaw,width


def build_maps(scene,tracks):
    by_sync={f.sync:i for i,f in enumerate(scene.boxes)}
    maps=[]
    for f in scene.lanes:
        mat=tracks['annotation_transforms'][by_sync[f.sync]]
        objects={o['obj_id']:o for o in f.objects}
        lanes={}
        for o in f.objects:
            if o['obj_class']!='lane_segment': continue
            left=objects[o['left_line']]; right=objects[o['right_line']]
            c,l,r=[clean_line(global_points(v['points'],mat)) for v in (o,left,right)]
            # Boundary support may not cover the full centerline. Retain the common
            # longitudinal support, rather than extending a boundary beyond evidence.
            s=arc(c); lo=max(0.,min(project(c,l)[1]),min(project(c,r)[1])); hi=min(s[-1],max(project(c,l)[1]),max(project(c,r)[1]))
            if hi-lo<1.: continue
            c=clean_line(interpolate(c,np.r_[lo,s[(s>lo)&(s<hi)],hi]))
            lane=Lane(o['obj_id'],c,l,r,bool(left['degraded'] or right['degraded']),
                      (left['lane_line_type'],right['lane_line_type']),bool(o['current_lane']),
                      refs(o['prev_lanes']),refs(o['next_lanes']),refs(o['left_lanes']),refs(o['right_lanes']))
            lanes[lane.key]=lane
        maps.append((f.pose_index,f.time,lanes))
    return maps


def lane_match(lanes, pose, candidates=None):
    scored=[]
    for key in lanes if candidates is None else candidates:
        lane=lanes[key]; p,s,offset,yaw=project(lane.center,pose[:2])
        dist=float(np.linalg.norm(p[0]-pose[:2])); angle=abs(float(wrap(yaw[0]-pose[2])))
        if angle>np.pi/3: continue
        scored.append((dist+2*angle, key, float(s[0]), float(offset[0]), float(yaw[0]),dist))
    return min(scored) if scored else None


def connected(lanes,start):
    seen={start}; todo=[start]
    while todo:
        lane=lanes[todo.pop()]
        for key in lane.next+lane.left_ids+lane.right_ids:
            if key in lanes and key not in seen: seen.add(key); todo.append(key)
    return sorted(seen)

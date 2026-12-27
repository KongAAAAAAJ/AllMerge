"""Online A1 inference. Keep map sampling in float32 and bicycle state in float64."""
import numpy as np
import torch

from .adaptive_anchors import compact_map_features
from .anchor_builder import _forward_polyline, _polyline_arc_lengths, _quintic_blend


def forward_lane(xy):
    """Project all segments together. Use the scalar path for near-duplicates."""
    xy = xy.copy()
    # compact_map_features pads each lane with its final point.
    changed = np.flatnonzero(np.any(xy[1:] != xy[:-1], axis=1))
    if not len(changed) or changed[-1]+2 < len(xy) and np.any(np.diff(changed)>1):
        return _forward_polyline(xy)
    xy = xy[:changed[-1]+2]
    delta = np.diff(xy, axis=0)
    denom = (delta*delta).sum(1)
    if np.any(denom <= 1.01e-8):
        return _forward_polyline(xy)
    dtype = np.result_type(np.float32(1)/1.)
    ratio = np.clip(-(xy[:-1]*delta).sum(1).astype(dtype)/denom,0.,1.).astype('f')
    points = xy[:-1]+ratio[:,None]*delta
    dist = (points*points).sum(1)
    j = int(dist.argmin())
    if dist[j] >= np.dot(xy[0],xy[0]):
        return xy
    tail = xy[j+1:]
    if np.linalg.norm(tail[0]-points[j]) <= 1e-4:
        if len(tail) == 1 or np.linalg.norm(tail[1]-points[j]) <= 1e-4:
            return _forward_polyline(xy)
        tail = tail[1:]
    return np.concatenate((points[j:j+1],tail))


def roads(builder, ego, geometry):
    """Only topology extraction has variable-size, per-scene work."""
    lanes, limits = [], []
    base = builder.base
    for i, state in enumerate(ego):
        maps, mask = compact_map_features({k: v[i] for k, v in geometry.items()})
        # The compact map marks at most one adjacent lane per side.
        def marked_lane(column):
            indices = np.flatnonzero(mask & (maps[:,0,column] > .5))
            return maps[indices[0],:,:2] if len(indices) else None
        current, left, right = (marked_lane(k) for k in (6,7,8))
        if current is None:
            x = np.linspace(0., 120., 64, dtype=np.float32)
            current = np.stack((x, np.zeros_like(x)), axis=1)
        lanes.extend(forward_lane(l) if l is not None else None for l in (current, left, right))
        speed = max(0., float(state[0]))
        limit = base._resolve_speed_limit(maps, mask, max(speed + base.speed_delta, 30.))
        levels = base._dynamic_speed_levels(ego_speed=speed, target_acceleration=float(state[2])
                                            if state.size > 2 else 0., speed_limit=limit)
        limits.append((min(levels.values()), max(levels.values())))
    return lanes, limits


def preview_sampler(lanes, ids):
    """Cache arc lengths, end tangents and padded polylines for all 40 steps."""
    width = max(2, max(len(l) for l in lanes if l is not None))
    points = np.zeros((len(lanes), width, 2), np.float32)
    arcs = np.full((len(lanes), width), np.inf, np.float32)
    ends = np.zeros(len(lanes), np.float32)
    unit = np.zeros((len(lanes), 2), np.float32)
    for i, lane in enumerate(lanes):
        if lane is None:
            continue
        arc = _polyline_arc_lengths(lane)
        if arc[-1] <= 1e-6:
            points[i] = lane[0]
            arcs[i] = 0
            continue
        arcs[i, :len(lane)] = arc
        points[i, :len(lane)] = lane
        points[i, -1] = lane[-1]
        ends[i] = arc[-1]
        delta = lane[-1] - lane[-2]
        norm = float(np.linalg.norm(delta))
        unit[i] = delta / norm if norm > 1e-6 else (1., 0.)
    # Search a single monotone array, using disjoint double-precision lane offsets.
    offset = np.arange(len(lanes), dtype=np.float64) * (float(ends.max()) + 1.)
    arcs = np.minimum(arcs, ends[:, None])
    ordered = (arcs + offset[:, None]).ravel()
    local_offset = offset[ids]
    end = ends[ids]
    last = points[ids,-1]
    tangent = unit[ids]
    def sample(distance):
        d = np.maximum(distance.astype(np.float32), 0)
        idx = np.searchsorted(ordered, np.minimum(d, end) + local_offset, side='right')
        j = np.clip(idx - ids * width - 1, 0, width-2)
        denom = arcs[ids, j+1] - arcs[ids, j]
        alpha = np.divide(d.astype(float)-arcs[ids,j], denom, out=np.zeros(len(d)), where=denom>1e-9)
        point = (1.-alpha).astype('f')[:,None]*points[ids,j] + alpha.astype('f')[:,None]*points[ids,j+1]
        return np.where((d >= end)[:,None], last + (d-end)[:,None]*tangent, point)
    return sample


def controls(builder, ego, lanes, limits):
    base, steps = builder.base, builder.control_steps
    dt, wb = base.control_dt, base.wheelbase
    n, m = builder.current_speed_samples, builder.adjacent_speed_samples
    regular = n + 2*m
    count = regular + 1 + int(builder.include_emergency_stop)
    lane_id = np.repeat([0,1,2,0], [n,m,m,count-regular])
    current = np.repeat(np.arange(len(ego))*3, count)
    target = current + np.tile(lane_id, len(ego))
    valid = np.array([l is not None for l in lanes])[target]
    change = (target != current) & valid
    sample = preview_sampler(lanes, np.r_[current, target[change]])
    speeds = np.array([np.r_[np.linspace(lo,hi,n,dtype='f'),
                             np.tile(np.linspace(lo,hi,m,dtype='f'),2),
                             np.zeros(count-regular)] for lo,hi in limits]).ravel()
    v = np.repeat(np.maximum(ego[:,0].astype(float), 0.), count)
    duration = steps*dt
    accel = np.clip((np.maximum(speeds,0.)-v)/duration, -base.max_decel, base.max_accel)
    emergency = np.zeros(len(v), bool)
    if builder.include_emergency_stop:
        emergency[count-1::count] = True
        accel[emergency] = -min(base.emergency_decel, base.max_decel)
    blend = _quintic_blend(((np.arange(steps)+1)*dt+base.lookahead_s)/duration)
    x = np.full_like(v, -base.reference_offset)
    y, psi, travelled = np.zeros((3,len(v)))
    u = np.empty((len(v),steps,2), np.float32)
    for k in range(steps):
        d = travelled + np.maximum(base.min_lookahead_m, v*base.lookahead_s)
        p = sample(np.concatenate((d,d[change])))
        waypoint = p[:len(v)]
        w = float(blend[k])
        waypoint[change] = (1.-w)*waypoint[change] + w*p[len(v):]
        dx, dy = waypoint[:,0]-x, waypoint[:,1]-y
        err = np.arctan2(dy,dx)-psi
        err = np.arctan2(np.sin(err),np.cos(err))
        steer = np.clip(np.arctan(2.*wb*np.sin(err)/np.maximum(np.hypot(dx,dy),1e-4)),
                        -base.max_steer,base.max_steer)
        stop = emergency & (v < 1e-5)
        steer[stop] = 0.
        a = np.where((accel < 0) & (v+accel*dt < 0), -v/dt, accel)
        a[stop] = 0.
        u[:,k,0], u[:,k,1] = a, steer
        next_v = np.maximum(0.,v+a*dt)
        mid = .5*(v+next_v)
        yaw = mid*np.tan(steer)*dt/wb
        dx = mid*np.cos(psi+.5*yaw)*dt
        dy = mid*np.sin(psi+.5*yaw)*dt
        x += dx
        y += dy
        travelled += np.hypot(dx,dy)
        psi += yaw
        v = next_v
    u = u.reshape(len(ego),count,steps,2)
    phase = np.sin(np.pi*(np.arange(steps,dtype='f')+1.)/steps)
    residuals = np.asarray(builder.steer_residuals,dtype='f')
    normal = np.repeat(u[:,:regular,None],len(residuals),axis=2)
    normal[...,1] = np.clip(normal[...,1]+residuals[:,None]*phase,-base.max_steer,base.max_steer)
    brake = np.repeat(u[:,regular:regular+1],len(builder.brake_fractions),axis=1)
    brake[...,0] = np.maximum(brake[...,0],np.asarray([-base.max_decel*f for f in builder.brake_fractions],dtype='f')[:,None])
    pool = np.concatenate((normal.reshape(len(ego),-1,steps,2),brake,u[:,regular+1:]),axis=1)
    mask = np.ones(pool.shape[:2],bool)
    mask[:,:regular*len(residuals)] = np.repeat(valid.reshape(len(ego),count)[:,:regular],len(residuals),axis=1)
    pool[~mask] = 0.
    return pool, mask


def rollout(builder, pool, ego):
    # Reuse the same dense rollout for selected anchors.
    speed = np.maximum(ego[:,0].astype(float),0.)
    coarse, dense = builder._rollout_many(pool.reshape(-1,builder.control_steps,2),
        np.repeat(speed,pool.shape[1]),return_dense=True)
    return coarse.reshape(*pool.shape[:2],-1,2), dense.reshape(pool.shape)


def distances(builder, c, t):
    t = t / t.new_tensor([120.,24.])
    c = c / c.new_tensor([2.5,.08])
    return (builder.trajectory_weight*(t[:,:,None]-t[:,None]).norm(dim=-1).mean(-1)
            + builder.control_weight*(c[:,:,None]-c[:,None]).norm(dim=-1).mean(-1))


def choose(dist, k):
    rows = torch.arange(len(dist))
    ids = torch.empty((len(dist), k),dtype=torch.long)
    ids[:,0] = dist.mean(-1).argmin(-1)
    nearest = dist[rows,ids[:,0]]
    for i in range(1,k):
        nearest[rows,ids[:,i-1]] = -torch.inf
        ids[:,i] = nearest.argmax(-1)
        nearest = torch.minimum(nearest, dist[rows,ids[:,i]])
    return ids


def build(builder, ego, geometry):
    cb = builder.candidate_builder
    pool, valid = controls(cb, ego, *roads(cb, ego, geometry))
    traj, dense = rollout(cb, pool, ego)
    counts = valid.sum(1)
    if np.any(counts < builder.num_selected):
        raise ValueError('Insufficient valid candidates for requested A1 anchor count')
    selected = np.empty((len(ego),builder.num_selected),int)
    # Group by valid count to preserve the original medoid reduction order.
    for count in np.unique(counts):
        rows = np.flatnonzero(counts==count)
        ids = np.nonzero(valid[rows])[1].reshape(len(rows),count)
        idx = (rows[:,None],ids)
        dist = distances(builder,torch.from_numpy(pool[idx]),torch.from_numpy(traj[idx]))
        selected[rows] = np.take_along_axis(ids,choose(dist,builder.num_selected).numpy(),axis=1)
    idx = (np.arange(len(ego))[:,None],selected)
    return pool[idx],traj[idx],np.pad(dense[idx],((0,0),(0,0),(1,0),(0,0))),selected

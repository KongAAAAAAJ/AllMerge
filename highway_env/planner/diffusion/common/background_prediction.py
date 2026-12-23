"""Road-constrained constant longitudinal velocity prediction in ego-local Frenet frames."""
from __future__ import annotations
import torch

PREDICTION_PROTOCOL = 'frenet_lane_cv_v1'


def _wrap(x):
    return torch.atan2(x.sin(), x.cos())


@torch.no_grad()
def background_frenet_poses(agent_states, agent_valid_mask, ego_state,
                            horizon_steps, dt, *, road_features,
                            include_controlled=False):
    """Match observed agents to directed lane segments and advance in arc length.

    Lane matching uses position and heading. Preserve the observed lateral offset
    and initial pose; transition only to a geometrically connected successor.
    Outside the exported preview continue along the endpoint tangent (no actor
    is discarded). No future labels enter this prediction.
    """
    a = agent_states
    valid = (agent_valid_mask.bool() & (a[..., 8] > 0) & (a[..., 9] > 0)
             & ((a[..., 10] <= .5) | include_controlled))
    b, n = a.shape[:2]
    times = torch.arange(horizon_steps+1, device=a.device, dtype=a.dtype)*float(dt)
    if n == 0:
        return a.new_empty((b, 0, horizon_steps+1, 3)), a[..., 8:10], valid
    g = road_features['road_lane_geometry'].to(a)
    pm = road_features['road_lane_point_mask'].bool()
    lm = road_features['road_lane_mask'].bool()
    links = road_features['road_lane_connections'].bool()
    meta = road_features['road_lane_meta'].to(a)
    lanes, p = g.shape[1:3]
    xy = g[..., :2]
    seg = xy[:, :, 1:]-xy[:, :, :-1]
    length = torch.linalg.vector_norm(seg, dim=-1)
    good = pm[:, :, 1:] & pm[:, :, :-1] & lm[..., None] & (length > 1e-5)
    if not good.flatten(1).any(1).all():
        raise ValueError('Frenet prediction requires nondegenerate exported lanes')
    unit = seg/length.clamp_min(1e-5)[..., None]
    length = torch.where(good, length, torch.zeros_like(length))
    arc = torch.cat((length.new_zeros((b,lanes,1)), length.cumsum(-1)), -1)
    total = arc[..., -1]
    last = pm.sum(-1).long().sub(1).clamp_min(0)
    bi = torch.arange(b, device=a.device)[:, None]
    li = torch.arange(lanes, device=a.device)[None, :]
    end = xy[bi, li, last]
    end_yaw = g[bi, li, last, 6]
    start_yaw = g[..., 0, 6]
    # Only longitudinal transitions at actual lane ends, not lateral adjacency.
    gap = torch.linalg.vector_norm(end[:, :, None]-xy[:, None, :, 0], dim=-1)
    yaw_gap = _wrap(end_yaw[:, :, None]-start_yaw[:, None, :]).abs()
    connected = (links & lm[:, :, None] & lm[:, None, :]
                 & (meta[..., 4] >= meta[..., 1]-0.05)[:, :, None]
                 & (meta[..., 3] <= .05)[:, None, :]
                 & (gap <= 4.5) & (yaw_gap < .6)
                 & ~torch.eye(lanes, dtype=torch.bool, device=a.device)[None])
    link_cost = (gap + yaw_gap).masked_fill(~connected, torch.inf)
    successor = link_cost.argmin(-1)
    has_next = connected.any(-1)
    pos = a[..., :2]
    yaw0 = torch.atan2(a[..., 6], a[..., 7])
    velocity = a[..., 2:4] + ego_state[:, None, :2]
    # Match finite lane segments. Position is primary, heading resolves adjacent
    # or crossing routes. Chunk actors to limit training batch memory.
    chosen_lane, chosen_seg, chosen_fraction = [], [], []
    for begin in range(0, n, 4):
        q = pos[:, begin:begin+4]
        rel = q[:, :, None, None] - xy[:, None, :, :-1]
        u = (rel*unit[:, None]).sum(-1)/length[:, None].clamp_min(1e-5)
        frac = u.clamp(0., 1.)
        residual = rel-frac[..., None]*seg[:, None]
        seg_yaw = torch.atan2(unit[..., 1], unit[..., 0])
        delta = _wrap(yaw0[:, begin:begin+4, None, None]-seg_yaw[:, None])
        cost = (residual.square().sum(-1)+4.*(1.-delta.cos())).masked_fill(~good[:, None], torch.inf)
        idx = cost.flatten(2).argmin(-1)
        chosen_lane.append(idx//(p-1)); chosen_seg.append(idx%(p-1))
        chosen_fraction.append(torch.gather(u.flatten(2), 2, idx[..., None]).squeeze(-1))
    lane = torch.cat(chosen_lane, 1); k = torch.cat(chosen_seg, 1)
    u = torch.cat(chosen_fraction, 1)
    # Permit signed extrapolation beyond a preview endpoint, rather than
    # teleporting a rear/forward actor to the visible map boundary.
    u = torch.where((k == 0) & (u < 0), u,
                    torch.where((k == last[bi,lane]-1) & (u > 1), u, u.clamp(0,1)))
    s0 = arc[bi,lane,k] + u*length[bi,lane,k]
    center0 = xy[bi,lane,k]+u[...,None]*seg[bi,lane,k]
    h0 = torch.atan2(unit[bi,lane,k,1], unit[bi,lane,k,0])
    tangent = torch.stack((h0.cos(), h0.sin()), -1)
    normal = torch.stack((-h0.sin(), h0.cos()), -1)
    d = ((pos-center0)*normal).sum(-1)
    # Approximate reference curvature from the exported segment headings.
    curv = _wrap(g[bi,lane,k+1,6]-g[bi,lane,k,6])/length[bi,lane,k].clamp_min(1e-5)
    vs = (velocity*tangent).sum(-1)/(1-curv*d).clamp_min(.2)
    # Road-following background traffic advances along the lane direction.
    vs = vs.clamp_min(0.)
    progress = s0[...,None]+vs[...,None]*times
    current = lane[...,None].expand(-1,-1,len(times)).clone()
    batch = torch.arange(b, device=a.device)[:,None,None]
    # A short connector spans small geometric discontinuities between segments.
    # Coordinates within the connector are interpolated, never jumped.
    connector_start = progress.new_zeros((*progress.shape,2))
    connector_end = connector_start.clone()
    connector_length = progress.new_zeros(progress.shape)
    connector_offset = connector_length.clone()
    on_connector = torch.zeros_like(progress, dtype=torch.bool)
    for _ in range(lanes):
        remaining = total[batch,current]
        nxt = successor[batch,current]
        move = (progress > remaining) & has_next[batch,current] & ~on_connector
        if not move.any():
            break
        distance = gap[batch,current,nxt]
        offset = progress-remaining
        in_gap = move & (offset < distance)
        connector_start = torch.where(in_gap[...,None],end[batch,current],connector_start)
        connector_end = torch.where(in_gap[...,None],xy[batch,nxt,0],connector_end)
        connector_length = torch.where(in_gap,distance,connector_length)
        connector_offset = torch.where(in_gap,offset,connector_offset)
        on_connector |= in_gap
        cross = move & ~in_gap
        progress = torch.where(cross,offset-distance,progress)
        current = torch.where(cross,nxt,current)
    # Locate the segment at each requested arc coordinate. Extrapolation uses
    # the first/last valid segment and its tangent beyond the sampled range.
    node_arc = arc[batch,current]
    seg_id = (node_arc <= progress[...,None]).sum(-1)-1
    seg_id = torch.minimum(seg_id.clamp_min(0), (last[batch,current]-1).clamp_min(0))
    local_u = (progress-arc[batch,current,seg_id])/length[batch,current,seg_id].clamp_min(1e-5)
    center = xy[batch,current,seg_id]+local_u[...,None]*seg[batch,current,seg_id]
    ha = g[batch,current,seg_id,6]; hb = g[batch,current,seg_id+1,6]
    heading = ha + local_u.clamp(0,1)*_wrap(hb-ha)
    connector = connector_end-connector_start
    center = torch.where(on_connector[...,None],connector_start+connector_offset[...,None]*connector/connector_length.clamp_min(1e-5)[...,None],center)
    heading = torch.where(on_connector,torch.atan2(connector[...,1],connector[...,0]),heading)
    normal = torch.stack((-heading.sin(),heading.cos()),-1)
    predicted = center+d[...,None,None]*normal
    # Preserve the exact observed pose even with piecewise-linear map sampling.
    predicted = predicted+(pos-predicted[:,:,0])[:,:,None]
    yaw = _wrap(heading + _wrap(yaw0-heading[:,:,0])[:,:,None])
    poses = torch.cat((predicted,yaw[...,None]),-1)
    return poses, a[...,8:10], valid

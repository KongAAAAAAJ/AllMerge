"""Offline conditional safety and diversity. No candidate is ever reselected."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from highway_env.road.road import RoadNetwork
from ..apollo_em.geometry import points_on_drivable_road, project_points
from ..metrics import stability_flags
from ..open_loop import H, DT, sat_gap
from ..reporting import write_csv
from .runner import save_json


@lru_cache(maxsize=8)
def network(encoded):
    return RoadNetwork.from_config(json.loads(encoded))


@lru_cache(maxsize=8)
def reference(encoded):
    points = np.array(json.loads(encoded), dtype=float)
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    return points, segments / lengths[:, None], lengths, np.r_[0, lengths.cumsum()], cKDTree(points)


def frenet(xy, encoded):
    """Project onto the fixed dense task centerline, never a mode-specific lane."""
    points, tangent, lengths, offsets, tree = reference(encoded)
    if not len(lengths) or lengths.max() > 5:
        return None, None, 'discontinuous_route'
    near = tree.query(xy)[1]
    seg = np.clip(near[..., None] + [-1, 0], 0, len(lengths)-1)
    delta = xy[..., None, :] - points[seg]
    u = tangent[seg]
    along = (delta*u).sum(-1)
    t = np.clip(along, 0, lengths[seg])
    best = ((delta-t[..., None]*u)**2).sum(-1).argmin(-1)[..., None]

    def take(values):
        return np.take_along_axis(values, best, axis=-1)[..., 0]

    s = take(offsets[seg] + t)
    d = take(delta[..., 1]*u[..., 0] - delta[..., 0]*u[..., 1])
    # Highway references are densely sampled and non-self-intersecting. Reject
    # extrapolation past the route, distant branches and discontinuous projections.
    good = (np.abs(take(along-t)) < .1) & (np.abs(d) <= 8.)
    good[..., 1:] &= (np.abs(np.diff(s, axis=-1)) <= 6.)
    return d, good, '' if good.all() else 'ambiguous_or_outside_route'


def diversity(xy, vx, valid, safe, settings, lateral=None):
    left, right = np.triu_indices(len(valid), 1)
    keep = valid[left] & valid[right]
    left, right = left[keep], right[keep]
    if not len(left):
        return dict(trajectory_m=None, velocity_mps=None, lateral_m=None, distinct_safe_pair=False)
    distance = np.linalg.norm(xy[left]-xy[right], axis=-1).mean(-1)
    speed = np.abs(vx[left]-vx[right]).mean(-1)
    distinct = (distance >= settings['distinct_trajectory_m']) | (speed >= settings['distinct_velocity_mps'])
    return dict(trajectory_m=float(distance.mean()), velocity_mps=float(speed.mean()),
                lateral_m=None if lateral is None else float(np.abs(lateral[left]-lateral[right]).mean()),
                distinct_safe_pair=bool((distinct & safe[left] & safe[right]).any()))


def w1(anchor, generated, valid):
    if not valid.any():
        return None
    cost = np.linalg.norm(anchor[valid, None] - generated[None, valid], axis=-1).mean(-1)
    return float(cost[linear_sum_assignment(cost)].mean())


def collision(paths, obstacles, size, sizes):
    """One obstacle trajectory per mode or one shared by all modes."""
    bad = np.zeros(len(paths), dtype=bool)
    for other, dim in zip(obstacles, sizes):
        bad |= (sat_gap(paths, np.broadcast_to(other, paths.shape), size, dim) <= 0).any(axis=-1)
    return bad


def environmental(paths, background, partners, final_partners, dimensions, ids, ego, road):
    # Last row is the selected, post-JTP trajectory with actual final partners.
    size = dimensions[ego]
    bg = collision(paths, background, size, dimensions[3:])
    internal = np.r_[collision(paths[:-1], partners, size, dimensions[ids]),
                     collision(paths[-1:], final_partners, size, dimensions[ids])]
    inside = lambda xy: points_on_drivable_road(road, xy).reshape(len(paths), -1).all(-1)
    center = inside(paths[..., :2])
    direction = np.stack((np.cos(paths[..., 2]), np.sin(paths[..., 2])), -1)
    normal = direction[..., ::-1] * [-1, 1]
    offsets = np.array([(x, y) for x in np.linspace(-.5, .5, 5) for y in (-.5, 0., .5)]) * size
    body = (paths[..., None, :2] + direction[..., None, :] * offsets[:, :1]
            + normal[..., None, :] * offsets[:, 1:])
    return dict(offline_safe=center & ~bg & ~internal, background_collision=bg,
                internal_collision=internal, center_departure=~center, footprint_departure=~inside(body))


def dynamics(states, ltr, controls, mass, mu, manifest):
    import torch
    cfg = manifest['control_bounds']
    lo = [cfg['acceleration_min_mps2'], cfg['steering_min_rad']]
    hi = [cfg['acceleration_max_mps2'], cfg['steering_max_rad']]
    control_ok = ((controls >= np.asarray(lo, controls.dtype)) &
                  (controls <= np.asarray(hi, controls.dtype))).all(axis=(1, 2))
    # Use the formal four hard bounds, keeping the online scorer's tolerance separate.
    n = len(states)
    flags = stability_flags(torch.as_tensor(states), torch.as_tensor(ltr),
                            torch.full((n,), float(mass)), torch.full((n,), float(mu)),
                            manifest['actual_scoring'])
    failed = {k+'_violation': v.numpy().any(-1) for k, v in flags.items() if k != 'any'}
    return dict(failed, stable=~flags['any'].numpy().any(-1), control_ok=control_ok)


def navigation(paths, road, current, target, route, valid):
    """Use the observed target lane including its continuation on the task route."""
    lane = road.get_lane((target[0], target[1], int(target[2])))
    half = lane.width_at(0) / 2
    d, good, reason = frenet(paths[..., :2], route)
    change = bool(np.any(current != target))
    if d is None:
        return change, None, reason, np.zeros(len(paths), bool), np.full(len(paths), np.nan)
    inside = (np.abs(d) <= half) & good
    if change:
        # Ramp and target lane polygons can overlap. A center inside both is
        # still in the source lane until it crosses their equidistant boundary.
        source = road.get_lane((current[0], current[1], int(current[2])))
        sl = project_points(source, paths[..., :2])
        on_source_segment = (sl[..., 0] >= 0) & (sl[..., 0] <= source.length)
        inside &= ~on_source_segment | (np.abs(d) < np.abs(sl[..., 1]))
    # Count an entry only if the final five predicted nodes stay on target.
    ok = inside[:, -5:].all(1)
    if change:
        ok &= np.abs(d[:, -5:]).mean(1) < np.abs(d[:, 0])
    last_out = np.where(~inside, np.arange(H+1), -1).max(1)
    entry = np.where(ok, (last_out+1)*DT, np.nan)
    shared = good[:-1][valid].all()
    return change, d[:-1, 1:] if shared else None, '' if shared else reason, ok, entry


def vehicle(frame, key, ego, manifest, settings, road):
    def combined(field, final):
        return np.concatenate([frame[field][ego], frame[final][ego, None]])
    poses = combined('candidate_poses_world', 'selected_final_pose').astype(float)
    paths = poses[:, 1:]
    valid = frame['mode_valid_mask'][ego].astype(bool)
    selected = int(frame['selected_mode'][ego])
    ids = frame['reference_ids'][ego]
    info = environmental(paths, frame['background_future_poses'][:, 1:],
                         frame['platoon_reference_poses'][ego, :, 1:],
                         frame['selected_final_pose'][ids, 1:], frame['vehicle_dimensions'], ids, ego, road)
    states = combined('candidate_states', 'selected_final_states')
    info.update(dynamics(states, combined('candidate_ltr', 'selected_final_ltr'),
                         combined('candidate_controls', 'selected_final_controls'),
                         frame['payload_kg'][ego], frame['road_mu'][ego], manifest))
    change, lateral, reason, nav, entry = navigation(
        poses, road.road.network, frame['current_lane'][ego], frame['target_lane'][ego],
        str(frame['progress_reference']), valid)
    info['navigation_ok'] = nav
    info['feasible'] = info['offline_safe'] & info['stable'] & info['control_ok']
    safe = info['offline_safe'][:-1] & valid
    xy = paths[:-1, :, :2]
    count = int(valid.sum())
    alternatives = valid & info['feasible'][:-1] & nav[:-1]
    alternatives[selected] = False
    entries = entry[:-1][valid & np.isfinite(entry[:-1])]
    stats = diversity(xy, states[:-1, 1:, 0], valid, safe, settings, lateral)
    stats.update(frenet_unavailable=reason, valid_modes=count, safe_modes=int(safe.sum()),
                 anchor_generation_w1_m=w1(frame['anchor_poses_world'][ego, :, 1:, :2], xy, valid),
                 entry_spread_s=round(float(np.ptp(entries)), 1) if len(entries) >= 2 else None,
                 change_required=change, alternatives=int(alternatives.sum()), selected_mode=selected,
                 selected_entry_s=float(entry[-1]) if nav[-1] else None,
                 jtp_status=str(frame['jtp_status'][ego]),
                 projection_delta_m=float(np.linalg.norm(paths[selected, :, :2]-paths[-1, :, :2], axis=-1).max()))
    for name, values in info.items():
        stats['selected_'+name] = bool(values[-1])
    for name, values in dict(online_safe=frame['candidate_safe_mask'][ego], offline_safe=safe,
                             stable=info['stable'][:-1], control_ok=info['control_ok'][:-1],
                             feasible=info['feasible'][:-1], navigation=nav[:-1]).items():
        stats[name+'_ratio'] = float(values[valid].mean()) if count else None
    base = dict(key, vehicle_index=ego)
    scores = {k: v[ego] for k, v in frame.items() if k.startswith('candidate_') and v.shape == (3, 10)}
    records = [dict(base, mode_index=m, valid=bool(valid[m]), selected=m == selected,
                    entry_s=float(entry[m]) if nav[m] else None,
                    **{k: bool(v[m]) for k, v in info.items()},
                    **{k: v[m].item() for k, v in scores.items()}) for m in range(len(valid))]
    return dict(base, **stats), records, safe


def summarize(rows):
    frames = defaultdict(list)
    for row in rows:
        frames[row['archive_index']].append(row)
    result = dict(frames=len(frames), vehicles=len(rows),
                  valid_candidates=sum(r['valid_modes'] for r in rows),
                  distinct_safe_frame_ratio=float(np.mean([any(r['distinct_safe_pair'] for r in group)
                                                           for group in frames.values()])))
    for name in ('trajectory_m', 'velocity_mps', 'lateral_m', 'anchor_generation_w1_m', 'valid_modes',
                 'offline_safe_ratio', 'online_safe_ratio', 'stable_ratio', 'control_ok_ratio',
                 'feasible_ratio', 'navigation_ratio', 'distinct_safe_pair', 'selected_offline_safe',
                 'selected_stable', 'selected_control_ok', 'selected_feasible', 'final_platoon_safe'):
        values = [r[name] for r in rows if r[name] is not None]
        result['mean_'+name] = float(np.mean(values)) if values else None
        result['n_'+name] = len(values)
    return result


def evaluate(out, data, index, manifest, settings):
    folder = out / 'metrics'
    folder.mkdir(exist_ok=True)
    rows, candidates = [], []
    groups = defaultdict(list)
    masks = np.zeros_like(data['mode_valid_mask'], dtype=bool)
    for i, key in enumerate(index):
        if int(key['archive_index']) != i:
            raise ValueError('Index and prediction order differ')
        frame = {k: v[i] for k, v in data.items()}
        road = SimpleNamespace(road=SimpleNamespace(network=network(str(frame['road_geometry']))))
        group = []
        for ego in range(3):
            row, records, masks[i, ego] = vehicle(frame, key, ego, manifest, settings, road)
            group.append(row)
            candidates.extend(records)
        for row in group:
            row['final_platoon_safe'] = all(r['selected_offline_safe'] for r in group)
        rows.extend(group)
        groups[key['physical_case'], key['scenario']].extend(group)
        if (i+1) % 250 == 0:
            print(f'[Metrics] {i+1}/{len(index)}', flush=True)
    data['offline_safe'] = masks
    scenarios, distributions = [], []
    for (case, scenario), group in groups.items():
        identity = dict(physical_case=case, scenario=scenario)
        scenarios.append(dict(identity, **summarize(group)))
        distributions.append(dict(identity, **{k: dict(Counter(str(r[k]) for r in group))
                                              for k in ('valid_modes', 'offline_safe_ratio', 'online_safe_ratio')}))
    summary = dict(overall=summarize(rows), scenarios=scenarios, distributions=distributions,
                   thresholds={k: settings[k] for k in ('distinct_trajectory_m', 'distinct_velocity_mps')},
                   aggregation='Per-vehicle means excluding unavailable values. Frame ratio uses any one truck with a distinct safe pair.')
    write_csv(folder / 'candidate_metrics.csv', candidates)
    write_csv(folder / 'sample_metrics.csv', rows)
    write_csv(folder / 'scenario_metrics.csv', scenarios)
    save_json(folder / 'multimodal_summary.json', summary)
    return rows, summary

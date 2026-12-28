"""Archive-only TRACE task feasibility, with independent lane and Frenet checks."""
import csv
import json
from types import SimpleNamespace

import numpy as np

from . import metrics as base
from .runner import PROTOCOL, resolve_path, sha256_file, save_json, write_csv

VERSION = 'trace_multimodal_v2'
SUCCESSORS = {'merge_in': ('c', 'd', 2), 'merge_out': ('c', 'e', 0)}


def lane_test(net, paths, current, target, scenario, cfg):
    """Test actual lane membership, including the route-specific successor."""
    def lane(key):
        return net.get_lane((key[0], key[1], int(key[2])))

    def distance(obj):
        s, d = base.project_points(obj, paths[..., :2]).transpose(2, 0, 1)
        return np.where((s >= -1e-6) & (s <= obj.length+1e-6), abs(d), np.inf)

    target_lane = lane(target)
    half = target_lane.width_at(0)/2
    d = distance(target_lane)
    inside = d <= half
    if scenario in SUCCESSORS and cfg['use_lane_successors']:
        obj = lane(SUCCESSORS[scenario])
        next_d = distance(obj)
        inside |= next_d <= obj.width_at(0)/2
        d = np.minimum(d, next_d)
    change = np.any(current != target)
    if change:
        inside &= d < distance(lane(current))
    n = cfg['terminal_steps']
    ok = inside[:, -n:].all(-1)
    if change:
        ok &= d[:, -n:].mean(-1) < d[:, 0]
    entry = (np.where(~inside, np.arange(paths.shape[1]), -1).max(-1)+1)/10
    status = np.where(ok, 'completed', np.where(inside.any(-1) | (d[:, -1] < d[:, 0]),
                                               'incomplete', 'off_target'))
    if scenario == 'merge_out' and ('c','d',0) in net.lanes_dict():
        wrong = np.zeros(len(paths), bool)
        for key, obj in net.lanes_dict().items():
            if key[:2] == ('c','d'):
                wrong |= distance(obj)[:, -1] <= obj.width_at(0)/2
        status = np.where(wrong & ~ok, 'wrong_branch', status)
    return ok, entry, status, half


def inspect(frame, row, records, net, cfg, data):
    i, j = int(row['archive_index']), row['vehicle_index']
    paths = np.vstack((frame['candidate_poses_world'][j], frame['selected_final_pose'][j,None])).astype(float)
    valid = frame['mode_valid_mask'][j].astype(bool)
    try:
        nav, entry, status, half = lane_test(net, paths, frame['current_lane'][j], frame['target_lane'][j],
                                            row['scenario'], cfg['navigation'])
    except (IndexError, KeyError):
        nav, entry = np.zeros(len(paths), bool), np.zeros(len(paths))
        status, half = ['unavailable']*len(paths), None
    d, good, why = base.frenet(paths[..., :2], str(frame['progress_reference']))
    common = d is not None and good[np.r_[valid, True]].all()
    if common:
        data['offsets'][i,j] = d
    task = valid & nav[:-1] & np.array([r['feasible'] for r in records])
    data['task_feasible'][i,j] = task
    for k, r in enumerate(records):
        r.update(navigation_ok_v2=bool(nav[k]), navigation_status=str(status[k]),
                 entry_v2_s=float(entry[k]) if nav[k] else None, task_feasible=bool(task[k]),
                 frenet_terminal_ok=bool(good is not None and good[k,-cfg['navigation']['terminal_steps']:].all()))
    xy, vx = paths[:-1,1:,:2], frame['candidate_longitudinal_velocity'][j,:,1:]
    def diversity(settings):
        return base.diversity(xy, vx, task, task, settings, d[:-1,1:] if common else None)
    settings = cfg['diversity']
    stats = diversity(settings)
    for k, (a,b) in enumerate(settings['sensitivity_thresholds']):
        row[f'dar_{k}'] = diversity(dict(distinct_trajectory_m=a, distinct_velocity_mps=b))['distinct_safe_pair']
    row.update(task_modes=int(task.sum()), task_ratio=float(task.sum()/valid.sum()) if valid.any() else None,
               task_trajectory_m=stats['trajectory_m'], task_velocity_mps=stats['velocity_mps'],
               task_lateral_m=stats['lateral_m'], dar=stats['distinct_safe_pair'],
               task_entry_spread_s=round(float(np.ptp(entry[:-1][task])), 1) if task.sum()>1 else None,
               common_reference=bool(common), reference_issue='' if common else why, lane_half_width=half,
               final_navigation_ok=bool(nav[-1]), final_navigation_status=str(status[-1]),
               final_entry_s=float(entry[-1]) if nav[-1] else None,
               final_task_feasible=bool(nav[-1] and row['selected_feasible']))


def evaluate(data, index, manifest, cfg, folder):
    rows, candidates, audit = [], [], []
    data['task_feasible'] = np.zeros_like(data['mode_valid_mask'], dtype=bool)
    data['offsets'] = {}
    for i,key in enumerate(index):
        frame = {k:v[i] for k,v in data.items() if k != 'offsets'}
        net = base.network(str(frame['road_geometry']))
        env = SimpleNamespace(road=SimpleNamespace(network=net))
        group = []
        for j in range(3):
            row, records, _ = base.vehicle(frame,key,j,manifest,cfg['diversity'],env)
            inspect(frame,row,records,net,cfg,data)
            group.append(row)
            candidates.extend(records)
            for k,r in enumerate(records+[row]):
                final = r is row
                old = r['selected_navigation_ok' if final else 'navigation_ok']
                new = r['final_navigation_ok' if final else 'navigation_ok_v2']
                audit.append(dict(key, vehicle_index=j, mode='final' if final else k,
                                  navigation_v1=old, navigation_v2=new, changed=old!=new,
                                  status=r['final_navigation_status' if final else 'navigation_status'],
                                  frenet_terminal_ok=r.get('frenet_terminal_ok'),
                                  reason=('lane_geometry_vs_frenet' if old!=new else 'unchanged')))
        for r in group:
            r['final_platoon_safe'] = all(x['selected_offline_safe'] for x in group)
        rows.extend(group)
        if (i+1)%300==0:
            print('Evaluated',i+1,flush=True)
    write_csv(folder/'sample_metrics.csv',rows)
    write_csv(folder/'candidate_metrics.csv',candidates)
    write_csv(folder/'navigation_audit.csv',audit)
    print('Navigation changes',sum(r['changed'] for r in audit if r['mode']!='final'))
    return rows


def run(config,args, *, metrics_only=False):
    cfg = dict(config)
    src = resolve_path(args.source_dir or cfg['source_dir']).resolve()
    out = resolve_path(args.output_dir or cfg['output_dir']).resolve()
    if src == out or src in out.parents or out in src.parents:
        raise ValueError('Use a separate V2 directory')
    if out.exists() and any(out.iterdir()):
        if not args.replot or json.loads((out/'manifest.json').read_text())['protocol'] != VERSION:
            raise FileExistsError('Use a new directory or --v2 --replot on a V2 directory')
    if cfg['cases_per_scenario']!=1 or not cfg['selection']['unique_episodes']:
        raise ValueError('V2 requires one main case per scenario and unique episodes')
    if not 1<=cfg['navigation']['terminal_steps']<=40:
        raise ValueError('Invalid terminal interval')
    path = src/'manifest.json'
    meta = json.loads(path.read_text(encoding='utf8'))
    folder = src/'predictions'
    archive, ids = folder/'candidate_predictions.npz',folder/'sample_index.csv'
    if meta['protocol']!=PROTOCOL or sha256_file(archive)!=meta['archive_sha256'] or sha256_file(ids)!=meta['index_sha256']:
        raise ValueError('Source identity mismatch')
    with ids.open(encoding='utf-8-sig') as f:
        index = list(csv.DictReader(f))
    with np.load(archive,allow_pickle=False) as z:
        data = dict(z)
    n = len(index)
    if (n!=meta['frames'] or any(len(a)!=n for a in data.values())
            or data['candidate_poses_world'].shape!=(n,3,10,41,3)
            or any(int(r['archive_index'])!=i for i,r in enumerate(index))):
        raise ValueError('Incomplete or misaligned archive')
    for sub in ('metrics','selection','tables','figures'):
        (out/sub).mkdir(parents=True,exist_ok=True)
    info = dict(protocol=VERSION, source=str(src), source_manifest_sha256=sha256_file(path),
                inference=meta, settings=cfg, successors=SUCCESSORS,
                task='valid & offline_safe & stable & control_ok & navigation_ok_v2',
                dar='Any pair of task-feasible nominal modes meeting either mean distance or mean absolute vx threshold over 40 future nodes')
    save_json(out/'manifest.json',info)
    rows = evaluate(data,index,meta,cfg,out/'metrics')
    if metrics_only:
        return
    from .v2_report import publish
    publish(out,rows,data,meta,cfg)
    print('V2 complete',out)

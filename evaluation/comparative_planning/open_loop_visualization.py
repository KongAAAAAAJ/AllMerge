"""Outcome-selected qualitative examples from paired open-loop predictions."""
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon

from .metrics import OPEN_LOOP_PROTOCOL
from .reporting import SCENARIO_LABELS, _scene_vehicle, write_csv

METHODS = ('trace_k2_fuel', 'trace_k2_vt_cpfm', 'apollo_em', 'transfuser_ar')
STYLES = [('TRACE Fuel (Ours)', '#0072B2', '-', 2.2, 'o'),
          ('TRACE VT-CPFM', '#E69F00', '--', 1.7, 's'),
          ('Apollo EM', '#009E73', '-.', 1.7, '^'),
          ('TransFuser-AR', '#CC79A7', ':', 1.7, 'D')]
KEYS = 'sample_index episode_index expert_seed frame_index scenario physical_case reference_sha256 inference_seed'.split()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def load_results(out):
    metrics, poses, flags = [], [], []
    for method in METHODS:
        folder = out / method
        meta = read_json(folder / 'manifest.json')
        samples = list(rows(folder / 'samples.csv'))
        identities = [tuple(r[k] for k in KEYS) for r in samples]
        if not metrics:
            first, expected = meta, identities
        if (not samples or meta['method'] != method or meta['protocol'] != OPEN_LOOP_PROTOCOL
                or meta['horizon_steps'] != 40 or meta['dt_s'] != .1 or identities != expected
                or any(meta[k] != first[k] for k in ('reference_sha256', 'dataset_manifest_sha256'))
                or any(int(r['sample_index']) != i for i, r in enumerate(samples))):
            raise ValueError(f'Unpaired open-loop samples: {method}')
        with np.load(folder / 'predictions.npz') as saved:
            p = saved['poses_world']
            if (p.shape != (len(samples), 3, 40, 3) or not np.isfinite(p).all()
                    or not np.array_equal(saved['sample_index'], np.arange(len(samples)))):
                raise ValueError(f'Invalid predictions: {method}')
        events = []
        for j, r in enumerate(rows(folder / 'frames.csv')):
            i, t = divmod(j, 40)
            if (i >= len(samples) or tuple(r[k] for k in KEYS) != expected[i]
                    or int(r['future_step']) != t+1 or abs(float(r['time_s'])-(t+1)/10) > 1e-6):
                raise ValueError(f'Unpaired frame: {method} row {j}')
            events.append([int(r[k]) for k in ('background_collision','internal_collision','road_departure')])
        e = np.array(events, bool).reshape(len(samples), 40, 3)
        rates = np.array([[float(r[k]) for k in ('cfr_pct','rdfr_pct')] for r in samples])
        if not np.allclose(rates, 100*np.stack([e[:,:,:2].any(2), e[:,:,2]], -1).mean(1)):
            raise ValueError(f'Inconsistent safety metrics: {method}')
        flags.append(e)
        poses.append(p)
        metrics.append(samples)
    return first, metrics, np.stack(poses, axis=1).astype(float), np.stack(flags, axis=1)


def vehicle_events(plans, future, dims, network):
    from .open_loop import sat_gap
    from .apollo_em.geometry import points_on_drivable_road
    env = SimpleNamespace(road=SimpleNamespace(network=network))
    events = np.zeros(plans.shape[:-1]+(3,), bool)
    events[...,2] = ~points_on_drivable_road(env, plans[...,:2]).reshape(events.shape[:-1])
    for i in range(3):
        for j in range(i+1,3):
            hit = sat_gap(plans[:,i], plans[:,j], dims[i], dims[j]) <= 0
            events[:,i,:,1] |= hit
            events[:,j,:,1] |= hit
        for j in range(3,len(dims)):
            other = np.broadcast_to(future[:,j,:3], plans[:,i].shape)
            events[:,i,:,0] |= sat_gap(plans[:,i], other, dims[i], dims[j]) <= 0
    return events


def rank(paths, ade, violations):
    bad = violations[1:].any(-1)
    count = int(bad.any(-1).sum())
    if violations[0].any() or (not count and ade[0] >= min(ade[1:])):
        return None
    distance = np.mean([np.linalg.norm(a-b,axis=-1).mean() for a,b in combinations(paths,2)])
    return count, int(bad.sum()), float(ade[1:].mean()-ade[0]), float(distance)


def select(root, dataset, samples, predictions, flags):
    from highway_env.road.road import RoadNetwork
    records = {r['episode_index']:r for r in dataset['accepted']}
    best, skipped = {}, []
    last = None
    # Visit safety advantages first. Only consider ADE-only examples for missing scenarios.
    for safety in (True, False):
        covered = set(best)
        for i, row in enumerate(samples):
            name = row['scenario']
            if name in covered or flags[i,0].any() or flags[i,1:].any() != safety:
                continue
            rec = records[int(row['episode_index'])]
            k = int(row['frame_index'])
            digest = hashlib.sha256(f"{rec['raw_sha256']}:{rec['truth_sha256']}:{k}".encode()).hexdigest()
            if (row['reference_sha256'] != digest or rec['scenario'] != name
                    or rec['physical_case'] != row['physical_case'] or int(row['expert_seed']) != rec['seed']):
                raise ValueError(f'Wrong expert reference for sample {i}')
            if last != rec['name']:
                path = root / 'truth' / rec['name']
                if hashlib.sha256(path.read_bytes()).hexdigest() != rec['truth_sha256']:
                    raise ValueError(f'Changed truth file: {path}')
                with np.load(path) as data:
                    states, dims = data['states'], data['dimensions']
                    network = RoadNetwork.from_config(json.loads(str(data['network_json'])))
                    if int(data['n_ego']) != 3 or not np.allclose(np.diff(data['time_s']),.1):
                        raise ValueError(f'Unexpected expert grid: {path}')
                last = rec['name']
            future = states[k+1:k+41]
            plans = predictions[i]
            events = vehicle_events(plans, future, dims, network)
            # Stored poses are float32. Reject ambiguous contacts near a boundary.
            if not np.array_equal(events.any(1), flags[i]):
                skipped.append(i)
                continue
            for v in range(3):
                paths = plans[:,v,:,:2]
                ade = np.linalg.norm(paths-future[:,v,:2],axis=-1).mean(1)
                score = rank(paths, ade, events[:,v])
                if score is None or (not score[0] and safety):
                    continue
                if name not in best or score > best[name].score:
                    best[name] = SimpleNamespace(score=score, index=i, vehicle=v, ade=ade,
                        paths=paths, events=events[:,v], current=states[k], dims=dims, network=network)
    return best, skipped

def draw(ax, scene):
    from highway_env.road.lane import LineType
    # Rotate every layer together. Keep stored coordinates and distances unchanged.
    origin = scene.current[scene.vehicle,:2]
    delta = scene.paths[:,-1].mean(0)-scene.current[2,:2]
    angle = np.arctan2(delta[1],delta[0])
    c,s = np.cos(angle),np.sin(angle)
    def view(xy):
        return (xy-origin) @ np.array([[c,-s],[s,c]])

    for lane in scene.network.lanes_dict().values():
        grid = np.linspace(0, lane.length, max(2, int(np.ceil(lane.length))+1))
        edges = [view(np.array([lane.position(u, side*lane.width_at(u)/2) for u in grid]))
                 for side in (-1,1)]
        ax.add_patch(Polygon(np.vstack([edges[0],edges[1][::-1]]), color='.96', lw=0, zorder=0))
        for edge, kind in zip(edges,lane.line_types):
            if kind != LineType.NONE:
                ax.plot(*edge.T, color='.7', lw=.7, ls='--' if kind == LineType.STRIPED else '-', zorder=1)
    points = [view(scene.paths.reshape(-1,2))]
    for j, (state, dim) in enumerate(zip(scene.current, scene.dims)):
        box = view(_scene_vehicle(state[:2], state[2], *dim[:2]))
        if j < 3:
            points.append(box)
        ax.add_patch(Polygon(box, fc='#0072B2' if j == scene.vehicle else '#D55E00' if j<3 else '.65',
                             ec='.2', lw=.6, zorder=2))
    labels = []
    for m, (label,color,ls,lw,marker) in enumerate(STYLES):
        curve = view(np.vstack([origin,scene.paths[m]]))
        ax.plot(*curve.T, color=color, ls=ls, lw=lw, label=label, marker=marker,
                markevery=(10,10), ms=3.4, mec='white', mew=.4, zorder=3+m)
        bad = np.flatnonzero(scene.events[m].any(1))
        if bad.size:
            t = bad[0]
            x,y = curve[t+1]
            ax.plot(x,y,'x',color='#BB2222',ms=6,zorder=8)
            labels.append(f"{label}: {event_type(scene.events[m,t])} {(t+1)/10:.1f}s")
    lo, hi = np.min(np.vstack(points),0), np.max(np.vstack(points),0)
    ax.set_xlim(lo[0]-6, hi[0]+6)
    half_height = max((hi[0]-lo[0]+12)*.073, (hi[1]-lo[1])/2+6)
    mid = (hi[1]+lo[1])/2
    ax.set_ylim(mid+half_height, mid-half_height)
    ax.set_aspect('equal')
    ax.set_axis_off()
    # Keep scale outside the traffic layer.
    from matplotlib.transforms import blended_transform_factory
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([lo[0],lo[0]+20],[-.10]*2,color='.2',lw=1,transform=transform,clip_on=False)
    ax.text(lo[0]+10,-.08,'20 m',ha='center',fontsize=7,transform=transform)
    if labels:
        ax.text(.60,-.06,'    |    '.join(labels),ha='center',va='top',transform=ax.transAxes,
                color='#982323',fontsize=8)


def event_type(e):
    return '+'.join(k for k,yes in zip(('traffic collision','platoon collision','departure'),e) if yes)


def render(items, stem):
    fig, axes = plt.subplots(len(items),1,figsize=(10, 2.2*len(items)+.65),squeeze=False)
    try:
        fig.subplots_adjust(left=.03,right=.97,top=1-.82/fig.get_figheight(),
                            bottom=.48/fig.get_figheight(),hspace=.56)
        for i,(name,scene) in enumerate(items):
            ax = axes[i,0]
            draw(ax,scene)
            prefix = f'({chr(97+i)}) ' if len(items)>1 else ''
            ax.set_title(f'{prefix}{SCENARIO_LABELS[name]}  /  Truck {scene.vehicle+1}', fontsize=10)
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,loc='upper center',
                   frameon=False,fontsize=10,handlelength=3)
        fig.text(.5,.04/fig.get_figheight(),'Selected TRACE Fuel advantage cases  |  4 s open-loop predictions  |  Markers every 1 s',
                 ha='center',fontsize=8,color='.3')
        for ext in ('pdf','png'):
            fig.savefig(stem.with_suffix('.'+ext),dpi=600,facecolor='white')
    finally:
        plt.close(fig)


def plot_results(out, root=None):
    meta, metrics, predictions, flags = load_results(out)
    root = Path(root or meta['dataset'])
    path = root / 'manifest.json'
    if not path.exists():
        raise FileNotFoundError(f'Original expert test set missing: {path}. Supply --dataset-root with manifest.json and truth/.')
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['dataset_manifest_sha256']:
        raise ValueError(f'Wrong expert dataset: {path}')
    best, skipped = select(root, read_json(path), metrics[0], predictions, flags)
    folder = out / 'figures'
    panels = folder / 'open_loop_planning_panels'
    panels.mkdir(parents=True,exist_ok=True)
    names = [s for s in SCENARIO_LABELS if any(r['scenario']==s for r in metrics[0])]
    report = dict(selection='TRACE Fuel safe platoon; maximize unsafe opponents, unsafe nodes, ADE advantage, pairwise separation; ties by sample and truck. Fallback: lowest vehicle ADE.',
                  missing=[s for s in names if s not in best], inconsistent_samples=skipped, selected={})
    table, items = [], []
    for name in names:
        if name not in best:
            continue
        scene = best[name]
        i = scene.index
        info = {k:metrics[0][i][k] for k in KEYS}
        info.update(vehicle_index=scene.vehicle,reason='safety' if scene.score[0] else 'ADE')
        report['selected'][name] = dict(**info,score=scene.score)
        for m,method in enumerate(METHODS):
            row = metrics[m][i]
            times = np.flatnonzero(scene.events[m].any(1))
            t = times[0] if times.size else None
            table.append(dict(**info,method=method,vehicle_ade_m=scene.ade[m],
                platoon_cfr_pct=row['cfr_pct'],platoon_rdfr_pct=row['rdfr_pct'],platoon_ade_m=row['ade_m'],
                first_event=event_type(scene.events[m,t]) if t is not None else '',
                first_time_s=(t+1)/10 if t is not None else None,
                first_x_m=scene.paths[m,t,0] if t is not None else None,
                first_y_m=scene.paths[m,t,1] if t is not None else None))
        items.append((name,scene))
        render(items[-1:],panels/name)
    if items:
        render(items, folder/'open_loop_planning_comparison')
        write_csv(folder/'selected_scenes.csv',table)
    (folder/'selection_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"[OPEN LOOP FIGURES] {len(items)} cases, missing: {report['missing']} -> {folder}")

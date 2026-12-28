"""Shared input validation and aggregation for offline V2-derived tables."""
import csv
import json
import math
from collections import defaultdict

import numpy as np

from .runner import resolve_path, sha256_file
from .v2 import VERSION as SOURCE_VERSION

KS = (1, 3, 5, 10)
DIVERSITY = ('trajectory_m', 'velocity_mps', 'anchor_generation_w1_m')
IDENTITY = ('physical_case', 'scenario', 'episode_index', 'frame_index', 'sample_index',
            'archive_index', 'vehicle_index', 'reference_sha256')


def read_rows(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = set(fields).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        for r in reader:
            yield {k: r[k] for k in fields}


def flag(value):
    if value not in ('True', 'False'):
        raise ValueError(f'Invalid Boolean {value!r}')
    return value == 'True'


def plan_groups(folder, frames, plan_fields=('final_task_feasible',), mode_fields=('task_feasible',)):
    """Match each truck to its ten records independently of CSV order."""
    fields = IDENTITY + DIVERSITY + ('valid_modes', 'task_modes', 'dar') + plan_fields
    plans = list(read_rows(folder/'sample_metrics.csv', fields))
    candidates = defaultdict(list)
    mode_fields = IDENTITY + ('mode_index', 'valid') + mode_fields

    def key(r):
        return int(r['archive_index']), int(r['vehicle_index'])

    for row in read_rows(folder/'candidate_metrics.csv', mode_fields):
        candidates[key(row)].append(row)
    plans.sort(key=key)
    if not frames or len(plans) != 3*frames or len(candidates) != len(plans):
        raise ValueError('Incomplete V2 frame, vehicle or candidate coverage')
    for i, plan in enumerate(plans):
        idx = divmod(i, 3)
        frame = plans[3*idx[0]]
        if key(plan) != idx or any(plan[k] != frame[k] for k in IDENTITY if k != 'vehicle_index'):
            raise ValueError(f'Inconsistent V2 frame or truck at {idx}')
        modes = candidates[idx]
        if ({int(r['mode_index']) for r in modes} != set(range(10)) or len(modes) != 10
                or any(r[k] != plan[k] for r in modes for k in IDENTITY)):
            raise ValueError(f'Missing, duplicated or misaligned candidate at {idx}')
        yield plan, modes


def shared_metrics(case, scene, plans):
    n = len(plans)
    frames = {r['archive_index'] for r in plans}
    valid = sum(r['valid_modes'] for r in plans)
    task = sum(r['task_modes'] for r in plans)
    result = dict(physical_case=case, scenario=scene, frames=len(frames), vehicles=n,
                  valid_candidates=valid, task_modes=task, task_feasible_pct=100*task/valid if valid else None)
    for field in DIVERSITY:
        values = [r[field] for r in plans if r[field] is not None]
        result['mean_'+field] = float(np.mean(values)) if values else None
        result['n_'+field] = len(values)
    for field in [f'fr_at_{k}' for k in KS] + ['dar', 'final_task_feasible']:
        total = sum(r[field] for r in plans)
        name = 'ffr' if field == 'final_task_feasible' else field
        result[name+'_count'] = total
        result[name+'_pct'] = 100*total/n
    result['frame_dar_pct'] = 100*len({r['archive_index'] for r in plans if r['dar']})/len(frames)
    return result


def summaries(plans, settings, path, aggregate):
    """Regroup the original truck samples, checking shared metrics against V2."""
    groups = defaultdict(list)
    for r in plans:
        groups[r['physical_case'], r['scenario']].append(r)
        groups[r['physical_case'], 'overall'].append(r)
    shared = ('frames', 'vehicles', 'valid_candidates', 'task_modes', 'task_feasible_pct',
              'dar_pct', 'frame_dar_pct') + tuple('mean_'+field for field in DIVERSITY)
    previous = {(r['physical_case'], r['scenario']): r
                for r in read_rows(path, ('physical_case', 'scenario') + shared)}
    if set(groups) != set(previous):
        raise ValueError('Inconsistent V2 scenario coverage')
    stats = []
    for case in settings['physical_cases']:
        for scene in settings['scenarios'] + ['overall']:
            key = case, scene
            if key not in groups:
                raise ValueError(f'Missing V2 stratum {key}')
            row = aggregate(case, scene, groups[key])
            for field in shared:
                old = previous[key][field]
                if row[field] is None and old == '':
                    continue
                if row[field] is None or not old or not math.isclose(row[field], float(old)):
                    raise ValueError(f'V2 mismatch for {key}, {field}: {old} vs {row[field]}')
            stats.append(row)
    if len(stats) != len(groups):
        raise ValueError('Unexpected V2 strata')
    return stats


def inputs(config, args, version):
    src = resolve_path(args.source_dir or config['source_dir']).resolve()
    out = resolve_path(args.output_dir or config['output_dir']).resolve()
    if src == out or src in out.parents or out in src.parents:
        raise ValueError(f'Use a separate {version.upper()} directory')
    if out.exists() and any(out.iterdir()):
        path = out/'manifest.json'
        if not (args.replot and path.is_file()
                and json.loads(path.read_text(encoding='utf8')).get('protocol') == f'trace_multimodal_{version}'):
            raise FileExistsError(f'Use a new directory or --{version} --replot on a {version.upper()} directory')
    files = ('manifest.json', 'metrics/sample_metrics.csv', 'metrics/candidate_metrics.csv',
              'metrics/scenario_metrics.csv')
    hashes = {name: sha256_file(src/name) for name in files}
    source = json.loads((src/'manifest.json').read_text(encoding='utf8'))
    if source['protocol'] != SOURCE_VERSION:
        raise ValueError('Expected TRACE V2 metrics')
    return src, out, source, hashes

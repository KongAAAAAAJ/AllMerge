"""Select individual truck examples for figures, independently of planner scoring."""
from collections import defaultdict
from math import isfinite

from scipy.stats import rankdata


def validate(cfg):
    if not (0 <= cfg['feasibility_weight'] <= 1 and 0 <= cfg['min_percentile'] <= 1):
        raise ValueError('Weight and percentile must be in [0, 1]')
    if not 2 <= cfg['min_feasible'] <= cfg['grade_b'] < cfg['grade_a'] <= 10:
        raise ValueError('Expected 2 <= min_feasible <= grade_b < grade_a <= 10')
    for field in ('max_cases_per_scenario', 'max_cases_per_episode', 'min_frame_gap',
                  'min_feasible', 'grade_a', 'grade_b', 'min_feasible_delta'):
        if type(cfg[field]) is not int or cfg[field] < 1:
            raise ValueError(f'Expected positive integer {field}')
    for field in ('min_lateral_delta_m', 'min_velocity_delta_mps'):
        if not isfinite(cfg[field]) or cfg[field] < 0:
            raise ValueError(f'Invalid threshold {field}')


def exclusion(r):
    for field in ('final_platoon_safe', 'final_task_feasible', 'common_reference'):
        if not r[field]:
            return 'failed_'+field
    if r['scenario'] != 'merge_in':
        if not r['change_required'] or not (r['final_entry_s'] and r['final_entry_s'] > 0):
            return 'no_active_change'
    if r['valid_modes'] != 10:
        return 'incomplete_modes'
    if r['task_modes'] < 2 or not r['dar']:
        return 'no_distinct_pair'
    if any(r[k] is None or not isfinite(r[k]) for k in ('task_lateral_m', 'task_velocity_mps')):
        return 'missing_diversity'
    return ''


def score_pool(group, cfg):
    """Compute both percentiles before imposing the gallery quality cutoffs."""
    pool = []
    for r in group:
        r.update(reason=exclusion(r), lateral_percentile=None, velocity_percentile=None,
                 balanced=None, score=None, grade=None, rank=None)
        if not r['reason']:
            pool.append(r)
    if not pool:
        return []
    for field, output in [('task_lateral_m', 'lateral_percentile'), ('task_velocity_mps', 'velocity_percentile')]:
        values = rankdata([r[field] for r in pool], method='average') / len(pool)
        for r, value in zip(pool, values):
            r[output] = float(value)
    weight = cfg['feasibility_weight']
    for r in pool:
        lat, vel = r['lateral_percentile'], r['velocity_percentile']
        count = r['task_modes']
        r['balanced'] = 2*lat*vel/(lat+vel)
        r['score'] = weight*count/10 + (1-weight)*r['balanced']
    return pool


def quality_order(r):
    return (r['grade'], -r['score'], -r['task_modes'], r['physical_case'],
            r['archive_index'], r['vehicle_index'])


def rank(group, cfg, *, include_fallback=False):
    eligible = []
    for r in score_pool(group, cfg):
        count = r['task_modes']
        if count < cfg['min_feasible']:
            r['reason'] = 'insufficient_task_modes'
        elif min(r['lateral_percentile'], r['velocity_percentile']) < cfg['min_percentile']:
            r['reason'] = 'low_dispersion'
        else:
            r['reason'] = 'eligible'
        if r['reason'] != 'eligible' and not (include_fallback and count >= 4):
            continue
        r['grade'] = 'A' if count >= cfg['grade_a'] else 'B' if count >= cfg['grade_b'] else 'C'
        if count < cfg['min_feasible']:
            r['grade'] = 'D'
        eligible.append(r)
    eligible.sort(key=quality_order)
    for i, r in enumerate(eligible, 1):
        r['rank'] = i
    return eligible


def distinct(r, previous, cfg):
    if len(previous) >= cfg['max_cases_per_episode']:
        return False
    for other in previous:
        gap = abs(r['frame_index'] - other['frame_index'])
        if not gap:
            return False
        if r['vehicle_index'] != other['vehicle_index']:
            continue
        if gap < cfg['min_frame_gap']:
            return False
        if (abs(r['task_lateral_m'] - other['task_lateral_m']) < cfg['min_lateral_delta_m']
                and abs(r['task_velocity_mps'] - other['task_velocity_mps']) < cfg['min_velocity_delta_mps']
                and abs(r['task_modes'] - other['task_modes']) < cfg['min_feasible_delta']):
            return False
    return True


def gallery(eligible, cfg):
    """Cover distinct episodes first, then admit sufficiently different repeat views."""
    by_episode = defaultdict(list)
    picks = []
    for repeats in (False, True):
        for r in eligible:
            previous = by_episode[r['episode_index']]
            if (not repeats and previous) or not distinct(r, previous, cfg):
                continue
            picks.append(r)
            previous.append(r)
            if len(picks) == cfg['max_cases_per_scenario']:
                return picks
    return picks


def choose(groups, cfg, overrides):
    validate(cfg)
    galleries = {key: gallery(rank(group, cfg), cfg) for key, group in groups.items()}
    main = {key: picks[0] if picks else None for key, picks in galleries.items()}
    seen = set()
    for item in overrides:
        key = item['physical_case'], item['scenario']
        if key not in galleries or key in seen:
            raise ValueError(f'Unknown or duplicate main figure group {key}')
        seen.add(key)
        wanted = int(item['archive_index']), int(item['vehicle_index'])
        row = next((r for r in galleries[key] if (r['archive_index'], r['vehicle_index']) == wanted), None)
        if row is None:
            raise ValueError(f'Case {wanted} is not in the gallery for {key}')
        main[key] = row
    return galleries, main

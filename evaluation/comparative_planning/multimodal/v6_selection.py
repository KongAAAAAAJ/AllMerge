"""Select a paper case and a separate gallery for each scenario across all loads."""
from collections import defaultdict

from .v5_selection import distinct, rank, validate as validate_quality


def validate(cfg):
    validate_quality(dict(cfg, max_cases_per_scenario=cfg['target_alternatives']))
    for field in ('target_alternatives', 'minimum_alternatives', 'relaxed_episode_limit', 'relaxed_frame_gap'):
        if type(cfg[field]) is not int or cfg[field] < 1:
            raise ValueError(f'Expected a positive integer for {field}')
    if cfg['minimum_alternatives'] > cfg['target_alternatives']:
        raise ValueError('Gallery target is below its minimum')
    if (cfg['relaxed_episode_limit'] < cfg['max_cases_per_episode']
            or cfg['relaxed_frame_gap'] > cfg['min_frame_gap']):
        raise ValueError('Relaxed limits must not tighten the V5 repeat-view rules')
    if cfg['min_feasible'] != 5:
        raise ValueError('V6 uses a five-mode cutoff with four-mode fallback')


def identity(row):
    return row['physical_case'], int(row['archive_index']), int(row['vehicle_index'])


def select_scene(rows, cfg):
    """The first selected case occupies the main slot, never an alternative slot."""
    for r in rows:
        r['selection_stage'] = None
    ordered = rank(rows, cfg, include_fallback=True)
    by_episode = defaultdict(list)
    picks = []
    relaxed = dict(cfg, max_cases_per_episode=cfg['relaxed_episode_limit'],
                   min_frame_gap=cfg['relaxed_frame_gap'])
    for stage in range(1, 6):
        if stage == 5 and len(picks) >= 1 + cfg['minimum_alternatives']:
            break
        for r in ordered:
            if r['selection_stage'] is not None:
                continue
            if stage <= 3 and r['reason'] != 'eligible':
                continue
            if stage == 4 and r['grade'] == 'D':
                continue
            if stage == 5 and r['grade'] != 'D':
                continue
            previous = by_episode[r['physical_case'], r['episode_index']]
            if stage == 1 and previous:
                continue
            if not distinct(r, previous, cfg if stage < 3 else relaxed):
                continue
            r['selection_stage'] = stage
            previous.append(r)
            picks.append(r)
            if len(picks) == 1 + cfg['target_alternatives']:
                return picks
    return picks


def choose(groups, cfg, overrides):
    validate(cfg)
    selected = {scene: select_scene(rows, cfg) for scene, rows in groups.items()}
    seen = set()
    for item in overrides:
        scene = item['scenario']
        if scene not in selected or scene in seen:
            raise ValueError(f'Unknown or duplicate main figure scenario {scene}')
        seen.add(scene)
        picks = selected[scene]
        wanted = identity(item)
        i = next((i for i, r in enumerate(picks) if identity(r) == wanted), None)
        if i is None:
            raise ValueError(f'Case {wanted} is not in the {scene} selection')
        # Swap in place so the former main case becomes an alternative.
        picks[0], picks[i] = picks[i], picks[0]
    return selected

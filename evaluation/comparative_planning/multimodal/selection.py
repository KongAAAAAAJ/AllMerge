"""Deterministic, lexicographic ranking without a baseline or safety relaxation."""
from collections import Counter
from ..reporting import write_csv
from .runner import save_json

PRIORITIES = {
    'straight': ('lateral_m', 'entry_spread_s', 'offline_safe_ratio'),
    'curved': ('lateral_m', 'entry_spread_s', 'offline_safe_ratio'),
    'merge_in': ('velocity_mps', 'entry_spread_s', 'offline_safe_ratio'),
    'merge_out': ('entry_spread_s', 'velocity_mps', 'offline_safe_ratio'),
}


def reason(r):
    if not r['change_required']:
        return 'no_change_request'
    if r['valid_modes'] < 2:
        return 'insufficient_valid_modes'
    if not r['selected_offline_safe']:
        return 'unsafe_final_vehicle'
    if not r['final_platoon_safe']:
        return 'unsafe_final_platoon'
    if not r['selected_navigation_ok']:
        return 'target_lane_not_reached'
    if r['selected_entry_s'] == 0:
        return 'already_in_target_lane'
    if not r['selected_feasible']:
        return 'final_dynamics_or_control'
    if not r['alternatives']:
        return 'no_other_feasible_target_mode'
    if r['scenario'] in ('straight', 'curved') and r['lateral_m'] is None:
        return 'no_common_reference'
    return 'eligible'


def rank(rows, scenario):
    def ordering(r):
        return (r['reason'] != 'eligible',
                scenario == 'straight' and not r['entry_spread_s'],
                *(-r[k] if r[k] is not None else float('inf') for k in PRIORITIES[scenario]),
                int(r['sample_index']), r['vehicle_index'])
    ordered = sorted([dict(r, reason=reason(r)) for r in rows], key=ordering)
    for pos, r in enumerate(ordered, 1):
        r['rank'] = pos
    return ordered


def select(out, rows, summary, manifest, settings):
    dest = out / 'selection'
    dest.mkdir(exist_ok=True)
    groups, ranking, chosen = [], [], []
    count = int(settings['cases_per_scenario'])
    if count < 1:
        raise ValueError('cases_per_scenario must be positive')
    for case in manifest['settings']['physical_cases']:
        for scenario in manifest['settings']['scenarios']:
            ordered = rank([r for r in rows if (r['physical_case'], r['scenario']) == (case, scenario)], scenario)
            ranking.extend(ordered)
            picks = []
            for r in ordered:
                if r['reason'] == 'eligible' and all(p['archive_index'] != r['archive_index'] for p in picks):
                    picks.append(r)
                    if len(picks) == count:
                        break
            groups.append(dict(physical_case=case, scenario=scenario, reasons=dict(Counter(r['reason'] for r in ordered)),
                               prefer_distinct_entry_times=scenario == 'straight',
                               priority=PRIORITIES[scenario], selected=picks, missing=count-len(picks)))
            chosen.extend((case, scenario, r) for r in picks + [None]*(count-len(picks)))
    write_csv(dest / 'case_ranking.csv', ranking)
    save_json(dest / 'selected_cases.json', groups)
    totals = summary['overall']
    lines = ['# TRACE multimodal planning V1', '',
             'Smoke verification only.' if manifest['smoke'] else 'Independent expert test frames.',
             f"{totals['frames']} synchronized frames, {totals['vehicles']} truck plans, "
             f"{totals['valid_candidates']} valid candidates.", '',
             'Offline safety checks each vehicle center against the drivable road union and tests rectangle overlaps over 40 future times. '
             'Each candidate is conditional on the other trucks’ communicated intentions at its selection step. '
             'No joint candidate sets are inferred. Final safety uses all three projected plans.', '',
             'A candidate is feasible when offline safe, dynamically stable and within control limits. '
             'Selection also requires five final nodes in the target lane and another feasible target mode. '
             'Archive indices are zero-based. Truck and mode labels below are one-based.', '',
             '| Load | Scenario | Frame count | Eligible truck plans | Archive index / truck / mode |',
             '|---|---|---:|---:|---|']
    for g in groups:
        picks = ', '.join(f"{r['archive_index']} / {r['vehicle_index']+1} / {r['selected_mode']+1}" for r in g['selected'])
        lines.append(f"| {g['physical_case']} | {g['scenario']} | {sum(g['reasons'].values())//3} | "
                     f"{g['reasons'].get('eligible',0)} | {picks or 'No qualifying case'} |")
    statuses = Counter(r['jtp_status'] for r in rows)
    lines += ['', '## Conditional candidate metrics', '',
              '| Scenario | Mean path distance (m) | Mean velocity difference (m/s) | Offline safe | Stable | Final offline safe |',
              '|---|---:|---:|---:|---:|---:|']
    for r in summary['scenarios']:
        values = [r[k] for k in ('mean_trajectory_m', 'mean_velocity_mps', 'mean_offline_safe_ratio',
                                  'mean_stable_ratio', 'mean_selected_offline_safe')]
        cells = ['N/A' if v is None else f'{v:.3f}' if i < 2 else f'{v:.2%}' for i, v in enumerate(values)]
        lines.append('| ' + ' | '.join([r['physical_case']+' / '+r['scenario'], *cells]) + ' |')
    lines += ['', '## Projection status', '', *[f'- {k} — {v}' for k, v in sorted(statuses.items())],
              '', 'See `metrics/scenario_metrics.csv` for per-truck means and denominators, '
              '`selection/selected_cases.json` for exclusions and `manifest.json` for inference provenance.',
              '', 'Run from the project root to regenerate metrics and the PDF.', '',
              '`python -m evaluation.comparative_planning.multimodal --replot --output-dir "' + str(out) + '"`']
    (out / 'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return chosen

"""Publish unranked feasible-set coverage and the exact candidate-count distribution."""
from .offline import KS
from .quality_tables import cells, table
from .v4 import COUNTS

MAIN = {
    'mean_trajectory_m': 'Traj. div. (m)',
    'mean_velocity_mps': 'Vel. div. (m/s)',
    'mean_anchor_generation_w1_m': r'Anchor--Gen. $W_1$ (m)',
    **{f'fr_at_{k}_pct': f'FR@{k}' for k in KS},
    'dar_pct': 'DAR', 'ffr_pct': 'FFR',
}
EXTRA = {
    'vehicles': 'Plans', 'mean_task_modes': 'Mean feasible count',
    'task_feasible_pct': r'Feasible candidates (\%)', 'frame_dar_pct': r'Frame DAR (\%)',
}
PANELS = [
    ('Number of truck plans by exact feasible candidate count', {f'exact_{i}_count': str(i) for i in COUNTS}),
    (r'Share of truck plans by exact feasible candidate count (\%)', {f'exact_{i}_pct': str(i) for i in COUNTS}),
]


def publish(out, stats, info):
    folder = out/'tables'
    prefix = 'Smoke test: ' if info['smoke'] else ''
    table(folder, stats, 'multimodal_quality_table', prefix+'Multimodal planning quality of TRACE',
          'tab:trace_multimodal', MAIN,
          r'FR@$K$ denotes the percentage of truck planning samples containing at least $K$ task-feasible '
          r'candidate trajectories among the ten generated candidates, irrespective of their ranking scores. '
          r'DAR and FFR are the percentages of plans with a distinct feasible pair and a feasible final '
          r'trajectory, respectively. Diversity and matching use all valid nominal candidates.')
    table(folder, stats, 'supplementary_metrics', prefix+'Distribution of feasible candidates per truck plan',
          'tab:trace_multimodal_supplement', EXTRA,
          r'The mean counts feasible candidates per truck plan. The candidate percentage pools all valid '
          r'nominal candidates. Frame DAR counts frames where at least one truck has a distinct feasible pair. '
          r'Columns 0--10 give mutually exclusive counts. Percentages may differ from 100 in total due to rounding.',
          extra_panels=PANELS)

    lines = ['# '+prefix+'TRACE V4 — Feasible candidate coverage', '',
             f"{info['frames']:,} frames, {info['vehicles']:,} truck plans, {info['candidates']:,} candidates.",
             '', 'FR@K is the percentage of truck plans with at least K task-feasible candidates out of ten. '
             'Each plan contributes to every threshold it meets. Invalid candidates contribute zero. '
             'All plans remain in the denominator. Candidate scores, order and selected indices are unused.',
             '', '| Load / scenario | Plans | FR@1 (%) | FR@3 (%) | FR@5 (%) | FR@10 (%) | DAR (%) | FFR (%) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in stats:
        rates = cells(r, MAIN)
        lines.append(f"| {r['physical_case']} / {r['scenario']} | {r['vehicles']} | " +
                     ' | '.join(rates[k] for k in MAIN if k.endswith('_pct')) + ' |')
    for r in stats:
        if r['scenario'] == 'overall':
            pooled = cells(r, EXTRA)['task_feasible_pct']
            lines += ['', f"## {r['physical_case']}", '',
                      f"Of {r['vehicles']:,} plans, {r['exact_0_count']:,} have no feasible candidate. "
                      f"{r['fr_at_1_count']:,} have at least one, {r['fr_at_3_count']:,} at least three, "
                      f"{r['fr_at_5_count']:,} at least five and {r['fr_at_10_count']:,} all ten. "
                      f"The mean is {r['mean_task_modes']:.3f} feasible candidates per plan. "
                      f"The pooled feasible fraction is {r['task_modes']:,}/{r['valid_candidates']:,} ({pooled}%)."]
    lines += ['', '## Interpretation', '',
              'V2 task feasibility requires environmental safety, stability, control compliance and navigation '
              'completion. DAR requires a distinct feasible pair within a truck plan. Frame DAR requires at least '
              'one such truck. FFR uses the final trajectory after JTP. Several feasible candidates may describe '
              'similar motions. Coverage alone does not imply a feasible final plan.',
              '', 'Overall combines all plans within each load case. Adjacent windows overlap. '
              'See [exact counts and percentages](metrics/feasible_count_distribution.csv) and '
              '[unrounded statistics](metrics/scenario_summary.csv).']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')

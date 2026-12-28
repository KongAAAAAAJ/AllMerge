"""Paper tables and audit report for TRACE Top-K feasibility."""
from .quality_tables import table

MAIN = {
    'mean_trajectory_m': r'Traj. div. (m)',
    'mean_velocity_mps': r'Vel. div. (m/s)',
    'mean_anchor_generation_w1_m': r'Anchor--Gen. $W_1$ (m)',
    'fr_at_1_pct': 'FR@1', 'fr_at_3_pct': 'FR@3', 'fr_at_10_pct': 'FR@10',
    'dar_pct': 'DAR', 'ffr_pct': 'FFR',
}
EXTRA = {
    'vehicles': 'Plans', 'fr_at_5_pct': 'FR@5',
    'top_3_feasible_ratio_pct': 'Top-3', 'top_5_feasible_ratio_pct': 'Top-5',
    'task_feasible_pct': 'All', 'frame_dar_pct': 'Frame DAR', 'coverage_gap_pp': 'Gap (pp)',
    'nominal_to_final_gain': 'Gains', 'nominal_to_final_loss': 'Losses',
}
RANKS = {f'first_rank_{i}_count': str(i) for i in range(1, 11)}
RANKS.update(no_feasible_count='None', no_feasible_pct=r'None (\%)')


def publish(out, stats, info, plans):
    folder = out/'tables'
    prefix = 'Smoke test: ' if info['smoke'] else ''
    table(folder, stats, 'multimodal_quality_table', prefix+'Multimodal planning quality of TRACE',
          'tab:trace_multimodal', MAIN,
          r'Diversity and matching use all valid nominal modes. Rates are percentages of truck plans. '
          r'FR@$K$ measures whether at least one of the first $K$ candidates is task-feasible. '
          r'Rank 1 is the online choice. Later ranks repeat the selection rule with fixed online utilities. '
          r'DAR requires a distinct feasible pair. FFR measures feasibility of the final trajectory after JTP.')
    table(folder, stats, 'supplementary_metrics', prefix+'Candidate feasibility and first feasible rank',
          'tab:trace_multimodal_supplement', EXTRA,
          r'FR@5 is the five-candidate hit rate. Top-3 and Top-5 average the feasible fraction per plan. '
          r'The All column gives the feasible fraction across all valid candidates. '
          r'Frame DAR measures the share of frames with a distinct feasible pair for any truck. '
          r'Rates are percentages. Gap is FR@10 minus FR@1 in percentage points. '
          r'Gains and losses count changes from nominal to final feasibility under different partner references. '
          r'None indicates no feasible candidate.',
          extra_panels=[('First feasible rank (number of truck plans)', RANKS)])

    lines = ['# '+prefix+'TRACE V3 — Top-K feasibility and selection quality', '',
             f"{info['frames']:,} frames, {info['vehicles']:,} truck plans, {info['candidates']:,} candidates. "
             f"All {info['top1_matches']:,} reconstructed first choices matched the recorded online selections.",
             '', '## Nominal coverage and final feasibility', '',
             '| Load / scenario | Plans | FR@1 | FR@3 | FR@5 | FR@10 | DAR | FFR | Gap (pp) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in stats:
        lines.append(f"| {r['physical_case']} / {r['scenario']} | {r['vehicles']} | {r['fr_at_1_pct']:.2f}% "
                     f"| {r['fr_at_3_pct']:.2f}% | {r['fr_at_5_pct']:.2f}% | {r['fr_at_10_pct']:.2f}% "
                     f"| {r['dar_pct']:.2f}% | {r['ffr_pct']:.2f}% | {r['coverage_gap_pp']:.2f} |")
    for r in stats:
        if r['scenario'] == 'overall':
            lines += ['', f"{r['physical_case']} has {r['fr_at_10_count']-r['fr_at_1_count']:,} plans "
                      f"({r['coverage_gap_pp']:.2f} percentage points) with a feasible candidate but an infeasible "
                      f"first choice. {r['no_feasible_count']:,} plans ({r['no_feasible_pct']:.2f}%) have no "
                      'feasible candidate. Coverage alone does not establish final planning success.']
    lines += ['', '## Candidate fractions and nominal-to-final changes', '',
              '| Load / scenario | Top-3 | Top-5 | All valid | Frame DAR | Gains | Losses |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in stats:
        lines.append(f"| {r['physical_case']} / {r['scenario']} | {r['top_3_feasible_ratio_pct']:.2f}% "
                     f"| {r['top_5_feasible_ratio_pct']:.2f}% | {r['task_feasible_pct']:.2f}% "
                     f"| {r['frame_dar_pct']:.2f}% | {r['nominal_to_final_gain']} | {r['nominal_to_final_loss']} |")
    changed = [r for r in plans if r['fr_at_1'] != r['final_task_feasible']]
    collisions = sum(r['nominal_internal_collision'] != r['final_internal_collision'] for r in changed)
    lines += ['', f'Feasibility changed in {len(changed)} plans. The within-platoon collision flag '
              f'also changed in {collisions} of these plans. See the nominal and final internal collision '
              'columns in [sample metrics](metrics/sample_metrics.csv).',
              '', '## Protocol', '', info['ranking'],
              f"Severity tolerance is {info['severity_tie_tolerance']:g}. Only the first choice was recorded online. "
              'Ranks 2–10 are an offline extension using online scores only. Invalid candidates have blank ranks.',
              '', 'V2 task feasibility requires environmental safety, stability, control limits and target-lane '
              'completion. Nominal checks use communicated partner intentions. Final checks use the final platoon. '
              'Gains and losses include both projection and reference changes, so they cannot isolate JTP effects.',
              '', 'FR@K is the fraction of truck plans with at least one feasible nominal mode in the first K. '
              'Top-3 and Top-5 average the feasible fractions over the first min(K, valid count) per plan. '
              'All valid pools candidates. DAR requires a distinct feasible pair per truck. Frame DAR requires '
              'at least one such truck. FFR uses the actual final trajectory. Overall pools plans within each '
              'load case. Adjacent windows overlap.',
              '', 'First feasible rank is one-based and blank for misses. See '
              '[the rank distribution](tables/supplementary_metrics.csv) and '
              '[full-precision counts and rates](metrics/scenario_summary.csv).']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')

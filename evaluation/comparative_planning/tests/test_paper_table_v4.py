import csv

from evaluation.comparative_planning.metrics import (
    attach_expert_deviation, load_expert_deviation_distribution, summarize_comparison,
)
from evaluation.comparative_planning.reporting import PAPER_GROUPS, write_paper_table
from evaluation.comparative_planning.tests.test_metrics import _rows, METHODS, SCENARIOS, CASES


def test_main_table_and_auxiliary_accuracy_are_separate(tmp_path):
    summary = summarize_comparison(_rows(), methods=METHODS, scenarios=SCENARIOS,
                                   primary_case=CASES[1], payload_cases=CASES)
    attach_expert_deviation(summary, load_expert_deviation_distribution({}, METHODS))
    # Assign distinct OL values to catch column/order or source substitutions.
    values = dict(cfr_pct=.123, rdfr_pct=.234, footprint_rdfr_pct=.345,
                  rms_longitudinal_jerk_mps3=2.1, rms_lateral_jerk_mps3=3.2,
                  mean_speed_mps=24., mean_longitudinal_progress_speed_mps=23.5,
                  travel_distance_m=96., mean_total_latency_ms=90., ade_m=.42, fde_m=.84,
                  expert_samples=10, mean_anchor_generation_ms=30., mean_jtp_latency_ms=35.,
                  mean_diffusion_latency_ms=10., mean_koopman_latency_ms=5.)
    summary['overall'][METHODS[0]].update(values)
    write_paper_table(summary, dict(zip(METHODS, ['A', 'B'])), tmp_path)
    def read(name):
        with (tmp_path / name).open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))
    main = read('paper_metrics.csv')
    assert list(main[0]) == ['method', 'method_label', *[field[0] for _, fields in PAPER_GROUPS for field in fields]]
    assert len(main[0]) == 21
    assert not any('p95' in k or 'without_jtp' in k for k in main[0])
    assert 'ade_m' not in main[0] and 'fde_m' not in main[0]
    for key in main[0].keys() & values.keys():
        assert float(main[0][key]) == values[key]
    for key in ('csvfr_pct', 'total_fuel_l', 'per_truck_fc_l_per_100km'):
        assert float(main[0][key]) == summary['overall'][METHODS[0]][key]
    assert main[1]['cfr_pct'] == '' and main[1]['rms_lateral_jerk_mps3'] == ''
    diagnostics = read('paper_diagnostics.csv')
    assert float(diagnostics[0]['ade_m']) == .42
    accuracy = read('expert_accuracy_metrics.csv')
    primary = next(r for r in accuracy if r['method'] == METHODS[0] and r['physical_case'] == CASES[1] and r['scenario'] == 'all')
    assert float(primary['ade_m']) == .42 and float(primary['fde_m']) == .84
    tex = (tmp_path/'planning_comparison_table.tex').read_text()
    assert 'ADE' not in tex and 'FDE' not in tex
    assert 'Footprint' not in tex and 'jerk' in tex
    assert 'footprint_rdfr_pct' not in main[0] and 'travel_distance_m' not in main[0]
    assert 'mean_longitudinal_progress_speed_mps' not in main[0]
    assert float(main[0]['mean_total_latency_ms']) == 90.
    assert main[1]['mean_total_latency_ms'] == ''
    assert 'P95' not in tex and '90.00 & 30.00 & 35.00 & 10.00 & 5.00' in tex
    assert all(float(main[0][k]) == summary['overall'][METHODS[0]][k] for k in ('mean_max_abs_yaw_rate_deg_s','mean_max_abs_sideslip_deg','mean_max_abs_roll_deg','mean_max_abs_ltr'))
    markdown = (tmp_path/'planning_comparison_table.md').read_text()
    main_md, aux_md = markdown.split('## Auxiliary expert trajectory accuracy')
    assert 'ADE' not in main_md and 'FDE' not in main_md
    assert 'ADE' in aux_md and 'FDE' in aux_md


def test_replot_saved_v4_missing_new_fields(tmp_path):
    summary = summarize_comparison(_rows(), methods=METHODS, scenarios=SCENARIOS,
                                   primary_case=CASES[1], payload_cases=CASES)
    attach_expert_deviation(summary, load_expert_deviation_distribution({}, METHODS))
    method = METHODS[0]
    row = summary['overall'][method]
    row.pop('mean_total_latency_ms')
    row.pop('mean_max_abs_yaw_rate_deg_s')
    summary['latency_distribution'][method] = [10., 20., 90.]
    frames = [f for f in summary['stability_distribution'] if f['method'] == method and f['physical_case'] == CASES[1]]
    for f in frames: f['max_abs_yaw_rate_deg_s'] = 7.
    write_paper_table(summary, dict(zip(METHODS, ['A', 'B'])), tmp_path)
    assert row['mean_total_latency_ms'] is None
    assert row['mean_max_abs_yaw_rate_deg_s'] == 7.


def test_non_curved_frame_pooling():
    from evaluation.comparative_planning.metrics import non_curved_cfr
    nodes = ([dict(scenario="straight",collision=1)] +
             [dict(scenario="merge_in",collision=0)]*3 +
             [dict(scenario="curved",collision=1)]*5)
    assert non_curved_cfr(nodes) == dict(non_curved_cfr_pct=25.,non_curved_frames=4,
                                        non_curved_collision_frames=1)
    assert non_curved_cfr(nodes[-5:])["non_curved_cfr_pct"] is None


def test_old_summary_non_curved_and_intertruck(tmp_path):
    import json
    summary = summarize_comparison(_rows(), methods=METHODS, scenarios=SCENARIOS,
                                   primary_case=CASES[1], payload_cases=CASES)
    attach_expert_deviation(summary, load_expert_deviation_distribution({}, METHODS))
    method = METHODS[0]
    summary['case_overall'][CASES[1]][method]['intertruck_cfr_pct'] = .25
    for cases in summary['case_overall'].values():
        for row in cases.values():
            row.pop('non_curved_cfr_pct')
    summary['safety_distribution'] = [dict(method=method,physical_case=CASES[1],scenario='straight',collision=1),
                                      dict(method=method,physical_case=CASES[1],scenario='merge_out',collision=0),
                                      dict(method=method,physical_case=CASES[1],scenario='curved',collision=1)]
    summary = json.loads(json.dumps(summary))
    write_paper_table(summary, dict(zip(METHODS, ['A', 'B'])), tmp_path)
    assert summary['overall'][method]['non_curved_cfr_pct'] == 50.
    with (tmp_path/'paper_metrics.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]['intertruck_cfr_pct']) == .25
    assert rows[1]['non_curved_cfr_pct'] == ''
    assert 'Non-curved' in (tmp_path/'planning_comparison_table.tex').read_text()

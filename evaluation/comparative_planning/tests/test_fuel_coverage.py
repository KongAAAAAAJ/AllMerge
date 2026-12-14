import json

import pytest

from evaluation.comparative_planning.metrics import summarize_comparison
from evaluation.comparative_planning.reporting import fuel_coverage_warnings, write_paper_table, _latex
from evaluation.comparative_planning.tests.test_metrics import _rows, METHODS, SCENARIOS, CASES

LABELS = dict(zip(METHODS, ['TRACE (K2-Fuel)', 'TRACE (K2+VT-CPFM)']))


def summarize(rows):
    return summarize_comparison(rows, methods=METHODS, scenarios=SCENARIOS,
                                primary_case=CASES[1], payload_cases=CASES)


def test_complete_coverage_preserves_equal_scenario_weight():
    summary = summarize(_rows())
    # straight has two paired samples, merge_in only one; scenes have equal weight.
    assert summary['overall'][METHODS[0]]['total_fuel_l'] == pytest.approx((1.005 + 1.0) / 2)
    assert fuel_coverage_warnings(summary, LABELS) == []


@pytest.mark.parametrize('all_missing', [False, True])
def test_empty_common_success_scene_is_excluded(all_missing):
    rows = _rows()
    for row in rows:
        if row['method'] == METHODS[1] and (all_missing or row['scenario'] == 'merge_in'):
            row['success'] = False
            row['goal_completion_time_s'] = None
    summary = summarize(rows)
    overall = summary['overall'][METHODS[0]]
    if all_missing:
        assert overall['total_fuel_l'] is None
        assert overall['per_truck_fc_l_per_100km'] is None
    else:
        assert overall['total_fuel_l'] == pytest.approx(1.005)
        assert overall['per_truck_fc_l_per_100km'] == pytest.approx(30.5)
    warnings = fuel_coverage_warnings(summary, LABELS)
    assert len(warnings) == 2
    assert 'Total Fuel and Per-truck FC' in warnings[0]
    assert ('0/2' if all_missing else '1/2') in warnings[0]
    assert 'merge_in (no common successful episodes)' in warnings[0]
    assert ('No available fuel mean.' in warnings[0]) == all_missing


@pytest.mark.parametrize('missing_value', [None, float('nan'), float('inf')])
def test_metrics_have_independent_coverage(missing_value):
    rows = _rows()
    for row in rows:
        if row['scenario'] == 'merge_in':
            row['per_truck_fc_l_per_100km'] = missing_value
    summary = summarize(rows)
    assert summary['overall'][METHODS[0]]['total_fuel_l'] == pytest.approx(1.0025)
    assert summary['overall'][METHODS[0]]['per_truck_fc_l_per_100km'] == pytest.approx(30.5)
    warnings = fuel_coverage_warnings(summary, LABELS)
    assert len(warnings) == 2
    assert 'Per-truck FC' in warnings[0] and 'Total Fuel' not in warnings[0]


def test_warning_is_shared_by_terminal_table_and_report(tmp_path, monkeypatch, capsys):
    from evaluation.comparative_planning import runner
    rows = _rows()
    for row in rows:
        if row['method'] == METHODS[1] and row['scenario'] == 'merge_in':
            row['success'] = False
            row['goal_completion_time_s'] = None
    monkeypatch.setattr(runner, 'generate_paper_outputs',
                        lambda summary, labels, scenes, seed, path: write_paper_table(summary, labels, path))
    runner._write_outputs(rows, output_dir=tmp_path, methods=METHODS, scenarios=SCENARIOS,
                          physical_cases=CASES, primary_case=CASES[1], representative_scenarios=SCENARIOS,
                          figure_seed=0, method_labels=LABELS, manifest={'jtp_enabled': True}, expert_open_loop_dirs={})
    summary = json.loads((tmp_path / 'paper_results/comparison_summary.json').read_text())
    terminal = capsys.readouterr().out
    report = (tmp_path / 'paper_results/report.md').read_text()
    table = (tmp_path / 'paper_results/planning_comparison_table.tex').read_text()
    for message in fuel_coverage_warnings(summary, LABELS):
        assert '[WARNING] ' + message in terminal
        assert message in report
        assert _latex(message) in table

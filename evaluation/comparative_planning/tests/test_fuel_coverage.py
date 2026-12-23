import json

import pytest

from evaluation.comparative_planning.metrics import summarize_comparison
from evaluation.comparative_planning.reporting import fuel_coverage_warnings, write_paper_table, _latex
from evaluation.comparative_planning.tests.test_metrics import _rows, METHODS, SCENARIOS, CASES

LABELS = dict(zip(METHODS, ['TRACE (K2-Fuel)', 'TRACE (K2+VT-CPFM)']))


def summarize(rows):
    return summarize_comparison(rows, methods=METHODS, scenarios=SCENARIOS,
                                primary_case=CASES[1], payload_cases=CASES)


def test_fuel_integrates_paired_intervals_not_episode_ratios():
    rows = _rows()
    # Vary distance per frame to distinguish pooled ratio from mean instantaneous FC.
    for row in rows:
        if row['method'] == METHODS[0] and row['scenario'] == 'straight':
            row['frames'][0]['distance_m_per_truck'] = [4.] * 3
    summary = summarize(rows)
    overall = summary['overall'][METHODS[0]]
    assert overall['paired_fuel_frames'] == 7
    assert overall['total_fuel_l'] == pytest.approx(.021)
    assert overall['per_truck_fc_l_per_100km'] == pytest.approx(100000*.007/18)
    assert fuel_coverage_warnings(summary, LABELS) == []


@pytest.mark.parametrize('all_missing', [False, True])
def test_empty_common_scene_is_excluded(all_missing):
    rows = _rows()
    for row in rows:
        if row['method'] == METHODS[1] and (all_missing or row['scenario'] == 'merge_in'):
            row['frames'] = []
    summary = summarize(rows)
    overall = summary['overall'][METHODS[0]]
    if all_missing:
        assert overall['total_fuel_l'] is None
        assert overall['per_truck_fc_l_per_100km'] is None
    else:
        assert overall['total_fuel_l'] == pytest.approx(.012)
        assert overall['per_truck_fc_l_per_100km'] == pytest.approx(50.)
    warnings = fuel_coverage_warnings(summary, LABELS)
    assert len(warnings) == 2
    assert 'merge_in (no common valid frames)' in warnings[0]


@pytest.mark.parametrize('missing_value', [float('nan'), float('inf')])
def test_invalid_fuel_excludes_only_matching_interval(missing_value):
    rows = _rows()
    for row in rows:
        if row['scenario'] == 'merge_in' and row['seed'] == 0 and row['method'] == METHODS[1]:
            row['frames'][0]['fuel_l_per_truck'][0] = missing_value
    summary = summarize(rows)
    for method in METHODS:
        assert summary['overall'][method]['paired_fuel_frames'] == 6
        assert summary['overall'][method]['frames'] == 7


def test_warning_is_shared_by_terminal_table_and_report(tmp_path, monkeypatch, capsys):
    from evaluation.comparative_planning import runner
    rows = _rows()
    for row in rows:
        if row['method'] == METHODS[1] and row['scenario'] == 'merge_in':
            row['frames'] = []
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

"""TRACE V3 ranking, denominator and offline publication contracts."""
import csv
import json

import pytest

from evaluation.comparative_planning.multimodal import runner, v3


def test_safe_first_then_fallback_with_tolerance_and_exact_ties():
    # Safe candidates ignore severity. Outside that pool, count dominates severity.
    order = v3.rank_modes([True]*7, [2, 1, 1, 1, 0, 0, 0],
                          [0., .1, .1000005, .100002, .1, 0., .2],
                          [1., .1, .4, 1., .3, .4, .4], 1e-6)
    assert order == [5, 6, 4, 2, 1, 3, 0]


def test_no_safe_rebuilds_the_severity_pool_after_each_pick():
    # The last mode is within tolerance of the second, but not of the first.
    assert v3.rank_modes([True]*3, [1]*3, [0., .8e-6, 1.6e-6], [.6, .5, .7], 1e-6) == [0, 2, 1]


@pytest.fixture
def archive(tmp_path):
    src, out = tmp_path/'v2', tmp_path/'v3'
    folder = src/'metrics'
    folder.mkdir(parents=True)
    meta = dict(frames=1, smoke=True, archive_sha256='fixture',
                actual_scoring=dict(severity_tie_tolerance=1e-6),
                settings=dict(physical_cases=['L4'], scenarios=['straight']))
    runner.save_json(src/'manifest.json', dict(protocol=v3.SOURCE_VERSION, inference=meta,
                                              task='test', dar='test', settings=dict(diversity={})))
    plans, candidates = [], []
    # Truck 0 has no feasible mode but a feasible final plan. Truck 1 misses at
    # rank 1 and hits at rank 2. Truck 2 loses feasibility in the final plan.
    for j, (valid, feasible) in enumerate([(10, ()), (2, (1,)), (10, (0, 9))]):
        key = dict(physical_case='L4', scenario='straight', episode_index=7, frame_index=1,
                   sample_index=0, archive_index=0, vehicle_index=j, reference_sha256='ref')
        plans.append(dict(key, trajectory_m=1, velocity_mps=2, anchor_generation_w1_m=3,
                          valid_modes=valid, task_modes=len(feasible), dar=j == 2, selected_mode=0,
                          final_task_feasible=j == 0, selected_internal_collision=j == 2,
                          jtp_status='test', projection_delta_m=.1))
        for i in reversed(range(10)):
            candidates.append(dict(key, mode_index=i, valid=i < valid, selected=i == 0,
                                   candidate_safe_mask=i < valid, candidate_violation_count=0,
                                   candidate_violation_severity=0, candidate_efficiency_score=int(i >= valid),
                                   task_feasible=i in feasible, internal_collision=j == 0))
    runner.write_csv(folder/'sample_metrics.csv', reversed(plans))
    runner.write_csv(folder/'candidate_metrics.csv', candidates)
    runner.write_csv(folder/'scenario_metrics.csv', [
        dict(physical_case='L4', scenario=s, frames=1, vehicles=3, valid_candidates=22,
             task_modes=3, task_feasible_pct=300/22, dar_pct=100/3, frame_dar_pct=100,
             mean_trajectory_m=1, mean_velocity_mps=2, mean_anchor_generation_w1_m=3)
        for s in ('straight', 'overall')])
    return ['--v3', '--source-dir', str(src), '--output-dir', str(out)], folder, out


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def test_v3_cli_coverage_fractions_and_replay(archive):
    args, _, out = archive
    assert runner.main(args) == 0
    summary = rows(out/'metrics/scenario_summary.csv')[-1]
    assert [int(summary[f'fr_at_{k}_count']) for k in v3.KS] == [1, 2, 2, 2]
    assert summary['no_feasible_count'] == summary['first_rank_2_count'] == '1'
    assert summary['nominal_to_final_gain'] == summary['nominal_to_final_loss'] == '1'
    assert float(summary['top_3_feasible_ratio_pct']) == pytest.approx(100*(0 + .5 + 1/3)/3)
    assert float(summary['task_feasible_pct']) == pytest.approx(300/22)
    assert float(summary['ffr_pct']) == pytest.approx(100/3)
    assert summary['frame_dar_pct'] == '100.0'
    plans = rows(out/'metrics/sample_metrics.csv')
    assert [p['first_feasible_rank'] for p in plans] == ['', '2', '1']
    assert 'also changed in 2 of these plans' in (out/'report.md').read_text(encoding='utf8')
    modes = rows(out/'metrics/candidate_rankings.csv')
    assert [r['rank'] for r in modes[10:20]] == ['1', '2'] + ['']*8
    main = rows(out/'tables/multimodal_quality_table.csv')[-1]
    assert main['fr_at_3_pct'] == '66.67' and 'task_feasible_pct' not in main
    assert rows(out/'tables/supplementary_metrics.csv')[-1]['task_feasible_pct'] == '13.64'
    assert json.loads((out/'manifest.json').read_text())['top1_matches'] == 3
    with pytest.raises(FileExistsError):
        runner.main(args)
    assert runner.main(args + ['--replot']) == 0


@pytest.mark.parametrize('problem, message', [
    ('missing_score', 'missing columns'), ('wrong_choice', 'Top-1 mismatch'),
    ('duplicate', 'duplicated'), ('invalid_score', 'Invalid online scores')])
def test_invalid_archive_stops_before_publication(archive, problem, message):
    args, folder, out = archive
    path = folder/'candidate_metrics.csv'
    data = rows(path)
    if problem == 'missing_score':
        for r in data:
            del r['candidate_efficiency_score']
    elif problem == 'wrong_choice':
        data[0]['candidate_efficiency_score'] = '1'
    elif problem == 'duplicate':
        data[0]['mode_index'] = data[1]['mode_index']
    else:
        data[0]['candidate_violation_severity'] = 'nan'
    runner.write_csv(path, data)
    with pytest.raises(ValueError, match=message):
        runner.main(args)
    assert not out.exists()

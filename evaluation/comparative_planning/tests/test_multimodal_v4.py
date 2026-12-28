"""Count-based FR@K must work without any selection or scoring metadata."""
import csv
import random

import pytest

from evaluation.comparative_planning.multimodal import runner, v4


def read(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def archive(tmp_path):
    src = tmp_path/'v2'
    folder = src/'metrics'
    folder.mkdir(parents=True)
    meta = dict(frames=2, smoke=True, archive_sha256='fixture',
                settings=dict(physical_cases=['L4'], scenarios=['curved']))
    runner.save_json(src/'manifest.json', dict(protocol='trace_multimodal_v2', inference=meta,
                                              task='test', dar='test', settings=dict(diversity={})))
    plans, modes = [], []
    for i, count in enumerate((0, 1, 3, 4, 5, 10)):
        frame, truck = divmod(i, 3)
        key = dict(physical_case='L4', scenario='curved', episode_index=2, frame_index=frame,
                   sample_index=frame, archive_index=frame, vehicle_index=truck, reference_sha256='ref')
        valid = (0, 9, 10, 10, 10, 10)[i]
        plans.append(dict(key, valid_modes=valid, task_modes=count, dar=count >= 4,
                          trajectory_m=1, velocity_mps=2, anchor_generation_w1_m=3,
                          final_task_feasible=i == 0))
        for j in range(10):
            modes.append(dict(key, mode_index=j, valid=j < valid, task_feasible=j < count))
    runner.write_csv(folder/'sample_metrics.csv', plans)
    runner.write_csv(folder/'candidate_metrics.csv', modes)
    runner.write_csv(folder/'scenario_metrics.csv', [
        dict(physical_case='L4', scenario=s, frames=2, vehicles=6, valid_candidates=49,
             task_modes=23, task_feasible_pct=2300/49, dar_pct=50, frame_dar_pct=50,
             mean_trajectory_m=1, mean_velocity_mps=2, mean_anchor_generation_w1_m=3)
        for s in ('curved', 'overall')])
    out = tmp_path/'v4'
    return ['--v4', '--source-dir', str(src), '--output-dir', str(out)], folder, out


def test_coverage_thresholds_and_distribution(archive):
    args, _, out = archive
    assert runner.main(args) == 0
    plans = read(out/'metrics/sample_metrics.csv')
    assert [plans[3][f'fr_at_{k}'] for k in v4.KS] == ['True', 'True', 'False', 'False']
    row = read(out/'metrics/scenario_summary.csv')[-1]
    assert [int(row[f'fr_at_{k}_count']) for k in v4.KS] == [5, 4, 2, 1]
    assert row['ffr_count'] == '1' and row['dar_count'] == '3'
    assert float(row['mean_task_modes']) == pytest.approx(23/6)
    assert float(row['task_feasible_pct']) == pytest.approx(2300/49)
    hist = read(out/'metrics/feasible_count_distribution.csv')[-11:]
    assert [int(r['plans']) for r in hist] == [1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1]
    assert sum(float(r['pct']) for r in hist) == pytest.approx(100)
    main = read(out/'tables/multimodal_quality_table.csv')[-1]
    assert [main[f'fr_at_{k}_pct'] for k in v4.KS] == ['83.33', '66.67', '33.33', '16.67']
    assert not any('rank' in field or 'top_' in field or 'gap' in field for field in row)
    with pytest.raises(FileExistsError):
        runner.main(args)


def test_order_scores_and_selected_mode_cannot_change_results(archive):
    args, folder, out = archive
    runner.main(args)
    expected = {p: p.read_bytes() for p in out.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    rng = random.Random(42)
    for name in ('sample_metrics.csv', 'candidate_metrics.csv'):
        rows = read(folder/name)
        rng.shuffle(rows)
        for r in rows:
            if 'mode_index' in r:
                r.update(mode_index=9-int(r['mode_index']), selected=r['mode_index'] == '9',
                         candidate_scores=rng.random(), candidate_violation_count=99)
            else:
                r['selected_mode'] = 0
        runner.write_csv(folder/name, rows)
    runner.main(args + ['--replot'])
    assert all(path.read_bytes() == value for path, value in expected.items())


@pytest.mark.parametrize('error', ['missing', 'duplicate', 'inconsistent', 'mismatch'])
def test_bad_input_fails_before_writing(archive, error):
    args, folder, out = archive
    path = folder/'candidate_metrics.csv'
    data = read(path)
    if error == 'missing':
        data.pop()
    elif error == 'duplicate':
        data[-1] = data[-2]
    elif error == 'inconsistent':
        data[-1]['task_feasible'] = 'False'
    else:
        data[-1]['frame_index'] = '5'
    runner.write_csv(path, data)
    with pytest.raises(ValueError):
        runner.main(args)
    assert not out.exists()

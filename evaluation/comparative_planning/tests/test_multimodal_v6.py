"""Contracts for cross-load ranking, independent alternatives and cache reuse."""
from collections import Counter
from types import SimpleNamespace

import pytest

from evaluation.comparative_planning.multimodal import runner, v6, v6_selection as selection


@pytest.fixture
def settings():
    cfg = runner.load_evaluation_config('evaluation/comparative_planning/config.yaml')[1]
    rules = dict(cfg['multimodal_v5']['selection'], **cfg['multimodal_v6']['selection'])
    rules.pop('max_cases_per_scenario')
    return rules


def case(i, load='L4', **changes):
    row = dict(physical_case=load, scenario='curved', episode_index=i, archive_index=i,
               frame_index=i, vehicle_index=0, final_platoon_safe=True, final_task_feasible=True,
               common_reference=True, final_entry_s=.4, change_required=True, valid_modes=10,
               dar=True, task_modes=9, task_lateral_m=.5, task_velocity_mps=1.)
    return {**row, **changes}


def test_pooled_percentiles_and_cross_load_identifiers(settings):
    rows = [case(7, 'L0', task_lateral_m=.2), case(7), case(7, 'L8', task_lateral_m=.9)]
    picks = selection.choose({'curved': rows}, settings, [])['curved']
    assert [r['physical_case'] for r in picks] == ['L8', 'L4', 'L0']
    assert all(r['selection_stage'] == 1 for r in picks)
    assert rows[0]['lateral_percentile'] == pytest.approx(1/3)
    assert rows[1]['velocity_percentile'] == pytest.approx(2/3)
    assert len({selection.identity(r) for r in picks}) == 3
    manual = selection.choose({'curved': rows}, settings, [rows[0]])['curved']
    assert manual[0] == rows[0] and len(manual) == len(picks)
    assert picks[0] in manual[1:]
    with pytest.raises(ValueError, match='duplicate'):
        selection.choose({'curved': rows}, settings, rows[:2])


def test_main_not_counted_and_no_d_if_minimum_reached(settings):
    rows = [case(i) for i in range(40)]
    picks = selection.choose({'curved': rows}, settings, [])['curved']
    assert len(picks) == 33 and len(picks[1:]) == 32
    limited = rows[:31] + [case(48, task_modes=4)]
    assert len(selection.select_scene(limited, settings)) == 31
    assert limited[-1]['selection_stage'] is None


def test_staged_relaxation_preserves_safety_and_one_truck_per_frame(settings):
    rows = [case(0), case(4, episode_index=0, task_velocity_mps=1.5),
            case(6, episode_index=0, task_lateral_m=.8),
            case(10, task_lateral_m=.01), case(11, task_modes=4),
            case(12, task_modes=3), case(13, final_platoon_safe=False), case(14, dar=False),
            case(15, common_reference=False), case(16, final_task_feasible=False),
            case(17, change_required=False), case(0, vehicle_index=2)]
    picks = selection.select_scene(rows, settings)
    assert len(picks) == 5
    assert sorted(r['selection_stage'] for r in picks) == [1, 2, 3, 4, 5]
    assert picks[-1]['grade'] == 'D'
    assert len({(r['episode_index'], r['frame_index']) for r in picks}) == 5
    assert all(r['final_task_feasible'] and r['final_platoon_safe'] and r['dar'] for r in picks)


def test_no_inference_on_replot(tmp_path, monkeypatch):
    monkeypatch.setattr(v6, 'predict_archive', lambda *args: pytest.fail('unexpected inference'))
    with pytest.raises(FileNotFoundError, match='predictions'):
        v6.prepare_case({}, 'L0', tmp_path, {}, [], True)


@pytest.mark.parametrize('key', ['checkpoint_sha256', 'inference_seed', 'jtp_config_sha256', 'dataset_manifest_sha256'])
def test_incompatible_archives_rejected(key):
    meta = dict.fromkeys(v6.COMMON, 'reference')
    meta.update(protocol=runner.PROTOCOL, smoke=False, settings=dict(physical_cases=['L8'],
                scenarios=['curved'], frame_stride=1, samples_per_episode=None))
    with pytest.raises(ValueError, match=key):
        v6.check_archive('L8', {**meta, key: 'different'}, meta, ['curved'])


def test_all_loads_replay_when_present(settings):
    cfg = runner.load_evaluation_config('evaluation/comparative_planning/config.yaml')[1]
    config = cfg['multimodal_v6']
    src = runner.resolve_path(config['source_dir'])
    out = runner.resolve_path(config['output_dir'])
    cases = config['physical_cases']
    if not (out/'manifest.json').is_file():
        pytest.skip('No full V6 archive')
    record = v6.read_json(out/'manifest.json')
    if record['status'] != 'complete' or record['frames'] != 4904:
        pytest.skip('Requires the complete three-load reference dataset')
    ref = v6.read_json(src/'manifest.json')
    dataset = v6.read_json(runner.resolve_path(cfg['open_loop']['dataset_root'])/'manifest.json')
    groups, data, sources = v6.load_all(cfg, SimpleNamespace(replot=True), out, cases, cfg['scenarios'],
                                        src, ref, dataset)
    assert sum(map(len, groups.values())) == 14712
    assert sum(s['episodes'] for s in sources.values()) == 114
    selected = selection.choose(groups, settings, [])
    for picks in selected.values():
        assert 30 <= len(picks)-1 <= 32
        frames = Counter((r['physical_case'], r['episode_index'], r['frame_index']) for r in picks)
        assert max(frames.values()) == 1
        assert all(r['task_modes'] >= 4 for r in picks)
    for load, archive in data.items():
        rows = [r for picks in selected.values() for r in picks if r['physical_case'] == load]
        v6.v5.restore_offsets(archive, rows, ref['settings']['diversity'])

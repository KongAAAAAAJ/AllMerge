"""V5 selection, reproducibility and rendering contracts."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.comparative_planning.multimodal import runner, v5, v5_selection as selection


@pytest.fixture
def config():
    _, settings = runner.load_evaluation_config('evaluation/comparative_planning/config.yaml')
    return settings['multimodal_v5']


def case(i, **changes):
    row = dict(physical_case='L4', scenario='curved', episode_index=7, archive_index=i,
               frame_index=i, vehicle_index=0, final_platoon_safe=True, final_task_feasible=True,
               common_reference=True, final_entry_s=.5, change_required=True, valid_modes=10,
               dar=True, task_modes=8, task_lateral_m=.4, task_velocity_mps=1.)
    return {**row, **changes}


def test_merge_in_only_relaxes_active_change(config):
    row = case(1, change_required=False, final_entry_s=0.)
    assert selection.exclusion(row) == 'no_active_change'
    row['scenario'] = 'merge_in'
    assert not selection.exclusion(row)
    for key in ('final_platoon_safe', 'final_task_feasible', 'common_reference', 'dar'):
        assert selection.exclusion(dict(row, **{key: False}))
    assert not selection.rank([dict(row, valid_modes=9)], config['selection'])


def test_grade_percentile_balance_and_ties(config):
    group = [case(2), case(1), case(3, task_modes=7, task_velocity_mps=2., task_lateral_m=.8),
             case(4, task_modes=3, task_velocity_mps=.1, task_lateral_m=.2)]
    ordered = selection.rank(group, config['selection'])
    assert [r['archive_index'] for r in ordered] == [1, 2, 3]
    assert group[3]['reason'] == 'insufficient_task_modes'
    assert group[0]['lateral_percentile'] == pytest.approx(2.5/4)
    assert group[0]['score'] == pytest.approx(.55*.8 + .45*2.5/4)
    group = [case(i, task_lateral_m=i, task_velocity_mps=11-i) for i in range(1, 11)]
    assert selection.rank(group, config['selection'])[0]['archive_index'] == 5
    assert group[0]['reason'] == group[-1]['reason'] == 'low_dispersion'


def test_episode_priority_distinctness_and_limit(config):
    rows = [case(1), case(1, vehicle_index=1), case(2, task_velocity_mps=1.8),
            case(6), case(7, task_lateral_m=.8), case(8, vehicle_index=1),
            case(14, vehicle_index=2), case(30, episode_index=8)]
    picks = selection.gallery(rows, config['selection'])
    assert [r['archive_index'] for r in picks] == [1, 30, 7, 8]
    assert selection.gallery(rows, dict(config['selection'], max_cases_per_scenario=2)) == picks[:2]


def test_main_override_keeps_gallery_and_cannot_force_exclusions(config):
    group = [case(1), case(2, episode_index=8), case(3, dar=False)]
    key = ('L4', 'curved')
    options, main = selection.choose({key: group}, config['selection'], [group[1]])
    assert main[key] == group[1] and options[key] == group[:2]
    with pytest.raises(ValueError, match='not in the gallery'):
        selection.choose({key: group}, config['selection'], [group[2]])
    with pytest.raises(ValueError, match='duplicate'):
        selection.choose({key: group}, config['selection'], [group[1], group[1]])


def test_full_archive_gallery_and_vector_output(config, tmp_path):
    src = runner.resolve_path(config['source_dir'])
    if not (src/'manifest.json').exists():
        pytest.skip('Local V2 results unavailable')
    _, _, source, _ = v5.inputs(config, SimpleNamespace(source_dir=None, output_dir=tmp_path,
                                                        replot=False), 'v5')
    if source['inference']['frames'] != 1782:
        pytest.skip('Requires the full L4 reference data')
    data, groups = v5.load_cases(src, source)
    galleries, main = selection.choose(groups, config['selection'], [])
    assert [len(g) for g in galleries.values()] == [20, 14, 16, 20]
    assert [r['archive_index'] for r in main.values()] == [2, 586, 1212, 1299]
    assert all(r['grade']=='A' for r in main.values())
    assert main['L4_MU08-Fuel', 'curved']['vehicle_index'] == 0
    assert not main['L4_MU08-Fuel', 'merge_in']['change_required']
    v5.restore_offsets(data, [r for g in galleries.values() for r in g], source['settings']['diversity'])
    assert len(data['offsets']) == 70
    assert np.isfinite(data['offsets'][586, 0]).all()
    key = ('L4_MU08-Fuel', 'curved')
    v5.publish(tmp_path, data, {key: groups[key]}, {key: [main[key]]}, {key: main[key]},
               dict(physical_cases=[key[0]], scenarios=[key[1]]), source['settings']['visualization'])
    row, = json.loads((tmp_path/'selection/selected_cases.json').read_text(encoding='utf8'))
    assert row['page'] == 1 and row['task_modes'] == 10
    for path in ('figures/multimodal_planning.pdf', row['album'], row['pdf']):
        pdf = (tmp_path/path).read_bytes()
        assert pdf.startswith(b'%PDF') and b'/Subtype /Image' not in pdf

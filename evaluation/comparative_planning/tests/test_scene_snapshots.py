import json
import numpy as np
import pytest
from PIL import Image

from evaluation.comparative_planning.reporting import (
    plot_planning_comparison, select_representative_scenarios,
)
from evaluation.comparative_planning.video import make_platoon_viewer, EGO_COLOR
from evaluation.comparative_planning.tests.test_video import scene


def test_native_scene_history_future_and_png_without_encoder(scene, tmp_path, monkeypatch):
    from evaluation.comparative_planning import video
    monkeypatch.setattr(video, 'check_video_dependencies', lambda: pytest.fail('PNG must not load encoder'))
    scene.time = 0.0
    viewer = scene.viewer = make_platoon_viewer(scene)
    assert viewer.future().shape == (0, 2)
    plan = np.zeros((3, 40, 2))
    plan[0, :, 0] = np.linspace(101, 180, 40)
    plan[0, :, 1] = 4
    plan[1:] = 10000  # Other vehicles' future plans must never enter the view.
    scene.latest_comparative_trajectory_world = plan
    viewer.plan_time = 0
    for step in range(1, 11):
        scene.time = step / 10
        for vehicle in scene.road.vehicles:
            vehicle.position[0] += 1
        viewer.record_state()
    np.testing.assert_array_equal(viewer.future(), plan[0, 10:])
    frame = scene.render()
    scene.enable_auto_render = False
    assert tuple(frame[0, 0]) == (255, 255, 255)
    assert len(viewer.history) == 11
    assert all(isinstance(pose[0], np.ndarray) for poses in viewer.history for pose in poses)
    assert viewer.sim_surface.scaling > 1
    crop = viewer.scene_image(frame)
    assert 0 < crop.shape[0] < 720
    assert crop.shape[1] == 1280
    Image.fromarray(crop).save(tmp_path / 'scene.png')
    # The far end of the actual plan is paler than its near end.
    near, far = viewer.future()[2], viewer.future()[-3]
    x1, y1 = viewer.sim_surface.pos2pix(*near)
    x2, y2 = viewer.sim_surface.pos2pix(*far)
    assert np.linalg.norm(frame[y2, x2].astype(float) - 255) < np.linalg.norm(frame[y1, x1].astype(float) - 255)
    assert viewer.color(scene.controlled_vehicles[0]) == EGO_COLOR


def test_scene_selection_uses_ours_all_seeds_and_registered_order():
    metrics = {
        'curved': dict(ngcr_pct=70, cer_pct=0, rdr_pct=0, csvr_pct=0),
        'straight': dict(ngcr_pct=100, cer_pct=0, rdr_pct=0, csvr_pct=0),
        'merge_in': dict(ngcr_pct=100, cer_pct=0, rdr_pct=0, csvr_pct=0),
        'merge_out': dict(ngcr_pct=100, cer_pct=0, rdr_pct=0, csvr_pct=0),
    }
    summary = {'scenario_metrics': {'trace_k2_fuel': metrics}}
    assert select_representative_scenarios(summary, list(metrics)) == ['straight', 'merge_in', 'merge_out']
    assert select_representative_scenarios(summary, ['curved']) == ['curved']


def test_two_native_groups_use_same_scenes_seed_and_final_times(tmp_path):
    methods = ['trace_k2_fuel', 'trace_k2_vt_cpfm', 'apollo_em', 'transfuser_ar']
    scenarios = ['straight', 'merge_in', 'merge_out']
    for method_index, method in enumerate(methods):
        for scenario in scenarios:
            folder = tmp_path / 'episodes' / method / 'L4' / scenario
            folder.mkdir(parents=True)
            path = folder / 'seed_003.png'
            Image.new('RGB', (1280, 240), 'white').save(path)
            (folder / 'seed_003.json').write_text(json.dumps({
                'scene_image_path': str(path), 'evaluation_duration_s': 1.2 + method_index,
                'success': True, 'collision': False, 'road_departure': False,
            }))
    figures = tmp_path / 'figures'
    figures.mkdir()
    summary = {'methods': methods, 'primary_physical_case': 'L4'}
    labels = dict(zip(methods, ['TRACE-F', 'TRACE-VT', 'Apollo EM', 'TransFuser-AR']))
    plot_planning_comparison(summary, labels, scenarios, 3, figures, episode_root=tmp_path)
    for suffix in ['trace', 'baselines']:
        audit = json.loads((figures / f'planning_comparison_{suffix}.qa.json').read_text())
        assert audit['size_inches'][0] == 7.16
        assert audit['issues'] == []
        assert (figures / f'planning_comparison_{suffix}_grayscale.png').is_file()
    assert not (figures / 'planning_comparison.pdf').exists()
    (tmp_path / 'episodes/trace_k2_fuel/L4/straight/seed_003.png').unlink()
    with pytest.raises(FileNotFoundError):
        plot_planning_comparison(summary, labels, scenarios, 3, figures, episode_root=tmp_path)

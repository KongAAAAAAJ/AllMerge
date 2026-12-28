"""Offline contracts plus a real inference check when the configured artifacts exist."""
from types import SimpleNamespace
import json
import numpy as np
import pytest
import matplotlib.pyplot as plt

from evaluation.comparative_planning.multimodal import collector, metrics, selection, visualization, runner
from evaluation.comparative_planning import open_loop, inference_worker

LIMITS = dict(distinct_trajectory_m=.5, distinct_velocity_mps=.5)


def test_pairwise_metrics_exclude_invalid_modes():
    xy = np.zeros((3, 40, 2))
    vx = np.zeros((3, 40))
    valid = np.array([True, True, False])
    xy[2] = 500
    vx[1] = 1
    stats = metrics.diversity(xy, vx, valid, valid, LIMITS)
    assert stats == dict(trajectory_m=0, velocity_mps=1, lateral_m=None, distinct_safe_pair=True)
    assert not metrics.diversity(xy, vx, valid, ~valid, LIMITS)['distinct_safe_pair']
    xy[1, :, 1] = 3
    assert metrics.diversity(xy, vx, valid, valid, LIMITS, xy[..., 1])['lateral_m'] == 3
    assert metrics.w1(xy, xy[[1, 0, 2]], valid) == 0
    for mask in (np.zeros(3, bool), ~valid):
        assert metrics.diversity(xy, vx, mask, valid, LIMITS)['velocity_mps'] is None
    assert metrics.w1(xy, xy, np.zeros(3, bool)) is None


def test_common_reference_and_transforms():
    poses = np.zeros((1, 10, 41, 3))
    poses[..., 0] = np.arange(41)
    world = collector.world(poses, np.array([[1, 2, np.pi/2]]))
    np.testing.assert_allclose(world[0, 3, -1], [1, 42, np.pi/2], atol=1e-5)
    route = json.dumps([[0, t] for t in range(50)])
    d, good, _ = metrics.frenet(world[..., :2], route)
    assert good.all()
    np.testing.assert_allclose(d, -1)
    assert not metrics.frenet(world[..., :2]+[20, 0], route)[1].any()
    assert metrics.frenet(world[..., :2], '[[0,0],[0,30]]')[0] is None


def test_conditional_collision_differs_from_final_platoon():
    from highway_env.road.lane import StraightLane
    road = SimpleNamespace(road=SimpleNamespace(network=SimpleNamespace(
        lanes_dict=lambda: {0: StraightLane([0, 0], [200, 0])})))
    paths = np.zeros((3, 40, 3))
    paths[..., 0] = 100
    partners = np.zeros((2, 40, 3))
    partners[..., 0] = 150
    final = partners.copy()
    final[1, -1, 0] = 100
    paths[1, 3, 1] = 2.5
    info = metrics.environmental(paths, [], partners, final, np.array([[8, 2]]*3),
                                 np.array([1, 2]), 0, road)
    assert info['offline_safe'].tolist() == [True, False, False]
    assert info['internal_collision'].tolist() == [False, False, True]
    assert info['center_departure'].tolist() == [False, True, False]
    assert metrics.collision(paths, final, [8, 2], [[8, 2]]*2).all()


def test_stability_and_controls():
    import yaml
    cfg = yaml.safe_load((runner.ROOT/'configs/projection/jtp.yaml').read_text(encoding='utf-8'))
    states = np.zeros((6, 41, 5))
    states[..., 0] = 20
    states[0, 1, 2] = 1
    states[1, 1, 1] = 20
    states[2, 1, 3] = 1
    ltr = np.zeros((6, 41))
    ltr[3, 1] = 1
    ltr[5, 0] = 1
    control = np.zeros((6, 40, 2))
    control[4, -1, 1] = 1
    info = metrics.dynamics(states, ltr, control, 4000, .8,
                            dict(control_bounds=cfg['control'], actual_scoring=cfg))
    assert info['stable'].tolist() == [False]*4+[True, True]
    assert info['control_ok'].tolist() == [True]*4+[False, True]


def test_strict_selection_and_non_leader():
    row = dict(scenario='straight', sample_index=0, valid_modes=10, change_required=True,
               selected_offline_safe=True, final_platoon_safe=True, selected_navigation_ok=True,
               selected_entry_s=1., selected_feasible=True, alternatives=1, lateral_m=1.,
               entry_spread_s=.2, offline_safe_ratio=.9, vehicle_index=2)
    unsafe = dict(row, vehicle_index=0, selected_offline_safe=False, lateral_m=5.)
    assert selection.rank([unsafe, row], 'straight')[0]['vehicle_index'] == 2
    assert selection.rank([unsafe], 'straight')[0]['reason'] == 'unsafe_final_vehicle'
    assert selection.reason(dict(row, alternatives=0)) == 'no_other_feasible_target_mode'
    assert selection.reason(dict(row, selected_entry_s=0)) == 'already_in_target_lane'


def test_saved_data_only_and_vector_pdf(tmp_path, monkeypatch):
    from highway_env.road.lane import StraightLane
    road = SimpleNamespace(lanes_dict=lambda: {0: StraightLane([-40, 0], [150, 0])})
    monkeypatch.setattr(visualization, 'network', lambda _: road)
    poses = np.zeros((1, 3, 10, 41, 3))
    poses[..., 0] = np.arange(41)*2.
    valid = np.ones((1, 3, 10), bool)
    valid[0, 1, 7] = False
    data = dict(road_geometry=['road'], origins=poses[:, :, 0, 0], background_future_poses=poses[:, :, 0],
                vehicle_dimensions=np.array([[[8, 2]]*6]), navigation_target=np.array([[[80, 1]]*3]),
                selected_final_pose=poses[:, :, 0], candidate_poses_world=poses,
                mode_valid_mask=valid, offline_safe=valid.copy(),
                candidate_longitudinal_velocity=poses[..., 0], selected_final_velocity=poses[:, :, 0, :, 0])
    data['offline_safe'][0, 1, 3] = False
    row = dict(archive_index=0, vehicle_index=1, selected_mode=2, valid_modes=9, safe_modes=8, projection_delta_m=0)
    groups = [('L4', name, row) for name in selection.PRIORITIES]
    fig = visualization.figure(groups, data)
    assert len(fig.axes) == 8
    for bev, speed in zip(fig.axes[::2], fig.axes[1::2]):
        assert bev.get_aspect() == 1
        lines = [[(l.get_gid(), l.get_color(), l.get_linestyle()) for l in ax.lines if l.get_gid()]
                 for ax in (bev, speed)]
        assert lines[0] == lines[1] and len(lines[0]) == 10
        assert lines[0][3][2] == '--'
    plt.close(fig)
    groups[-1] = ('L4', 'merge_out', None)
    visualization.render(tmp_path, groups, data, dict(settings=dict(physical_cases=['L4'])))
    pdf, = (tmp_path/'figures').iterdir()
    assert pdf.name == 'multimodal_planning.pdf'
    assert b'/Subtype /Image' not in pdf.read_bytes()


def test_real_capture_alignment_and_parity():
    _, cfg = runner.load_evaluation_config(runner.ROOT/'evaluation/comparative_planning/config.yaml')
    method = 'trace_k2_fuel'
    root = runner.resolve_path(cfg['open_loop']['dataset_root'])
    if not (root/'manifest.json').exists() or not runner.resolve_path(cfg['methods'][method]['checkpoint']).exists():
        pytest.skip('Local fixed test set or checkpoint unavailable')
    dataset = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    spec = runner._method_specs(cfg, {}, [method])[method]
    runtime = inference_worker._create_runtime(method, spec['config'], spec['checkpoint'],
                                               runner.resolve_path(cfg['jtp_config']), True)
    sample = next(open_loop.samples(root, dataset, ['curved'], ['L4_MU08-Fuel'], 1, None, include_ltr=True))
    record = collector.collect(runtime, sample, cfg['open_loop']['inference_seed'], verify=True)
    assert record['candidate_controls'].shape == (3, 10, 40, 2)
    assert record['candidate_poses_world'].shape == (3, 10, 41, 3)
    np.testing.assert_array_equal(record['candidate_longitudinal_velocity'][:, 0, 0],
                                  sample[1]['koopman_state_hist_si'][:, -1, 0])
    np.testing.assert_array_equal(record['reference_ids'], [[1, 2], [0, 2], [0, 1]])
    assert record['reference_sources'].tolist() == [['initial', 'initial'], ['current', 'initial'], ['current', 'current']]
    np.testing.assert_array_equal(record['selected_nominal_pose'],
                                  record['candidate_poses_world'][np.arange(3), record['selected_mode']])

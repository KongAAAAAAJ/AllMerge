import json
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.comparative_planning import runner
from evaluation.comparative_planning.metrics import summarize_comparison
from evaluation.comparative_planning.tests.test_metrics import _rows, CASES, SCENARIOS, METHODS


def test_compare_ignores_goal_completion_but_not_collision():
    class Scene:
        def _task_success(self):
            return True
    env = runner._seeded_one_shot(Scene, 0)()
    env.controlled_vehicles = [SimpleNamespace(crashed=False) for _ in range(3)]
    assert env._task_success()
    assert not env._is_terminated()
    env.controlled_vehicles[1].crashed = True
    assert env._is_terminated()


def test_scene_frame_rectangular_gap():
    def truck(x, y=0):
        return SimpleNamespace(position=np.array([x, y], dtype=float), heading=0., LENGTH=8., WIDTH=2.6)
    env = SimpleNamespace(controlled_vehicles=[truck(130), truck(115), truck(100)], background_vehicles=[])
    assert runner._clearance_snapshot(env) == pytest.approx((7., 15., 7.))
    env.background_vehicles = [truck(130, 4)]
    assert runner._clearance_snapshot(env) == pytest.approx((1.4, 15., 7.))


def test_apollo_only_reports_without_trace(tmp_path):
    rows = [dict(r, method='apollo_em') for r in _rows() if r['method'] == METHODS[0]]
    labels = {'apollo_em': 'Apollo EM Planner'}
    for row in rows:
        episode = tmp_path / 'episodes' / row['method'] / row['physical_case'] / row['scenario'] / f"seed_{row['seed']:03d}.json"
        episode.parent.mkdir(parents=True, exist_ok=True)
        row['evaluation_duration_s'] = 5.0
        row['vehicle_dimensions'] = [{'length_m': 8., 'width_m': 2.6}] * 3
        episode.write_text(json.dumps(row))
        pos = np.array([[[170.,4.],[155.,4.],[140.,4.]], [[172.,4.],[157.,4.],[142.,4.]]])
        np.savez(episode.with_suffix('.npz'), time_s=[0.,.1], position_m=pos,
                 heading_rad=np.zeros((2,3)), background_positions=np.array([[[190.,0.]],[[192.,0.]]]),
                 planned_xy_world=pos[:1,:,None,:]+np.arange(40)[None,None,:,None]*[1.,0.], plan_time_s=[0.])
    runner._write_outputs(rows, output_dir=tmp_path, methods=['apollo_em'], scenarios=SCENARIOS,
                          physical_cases=CASES, primary_case=CASES[1],
                          representative_scenarios=SCENARIOS, figure_seed=0,
                          method_labels=labels, manifest={})
    summary = json.loads((tmp_path / 'paper_results/comparison_summary.json').read_text())
    assert summary['methods'] == ['apollo_em']
    assert 'ngcr_pct' not in summary['overall']['apollo_em']
    assert 'pgct_s' not in summary['overall']['apollo_em']
    assert json.loads((tmp_path / 'run_manifest.json').read_text())['representative_scenarios'] == SCENARIOS
    assert 'NGCR' not in (tmp_path / 'paper_results/planning_comparison_table.tex').read_text()
    assert (tmp_path / 'paper_results/figures/planning_comparison_baselines.pdf').is_file()
    assert not (tmp_path / 'paper_results/figures/planning_comparison_trace.pdf').exists()


def test_fuel_pair_includes_observed_terminal_collision_interval():
    rows = _rows()
    for row in rows:
        if row['scenario'] == 'straight' and row['seed'] == 1 and row['method'] == METHODS[1]:
            row['frames'] = row['frames'][:1]
            row['frames'][0]['collision'] = True
    summary = summarize_comparison(rows, methods=METHODS, scenarios=SCENARIOS,
                                   primary_case=CASES[1], payload_cases=CASES)
    for method in METHODS:
        assert summary['scenario_metrics'][method]['straight']['paired_fuel_frames'] == 3
    assert summary['scenario_metrics'][METHODS[1]]['straight']['cfr_pct'] == pytest.approx(100/3)


def test_old_episode_protocol_is_rejected(tmp_path):
    p = tmp_path / 'episodes/apollo_em/L4/straight/seed_000.json'
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({'status': 'complete'}))
    with pytest.raises(ValueError, match='Old evaluation protocol'):
        runner._load_rows(tmp_path, ['apollo_em'], ['L4'], ['straight'], [0])


def test_snapshot_uses_scene_pose_not_independent_native_pose(monkeypatch):
    import sys
    from types import ModuleType
    processing = ModuleType('highway_env.vehicle.koopman.data.processing')
    processing.to_si = lambda raw, units: (np.zeros((1, 5)), np.array([[100., 0., 0.]]),
                                           {'ax_mps2': [0.], 'ay_mps2': [0.]})
    processing.ltr_from_fz = lambda raw, sign: np.zeros(1)
    monkeypatch.setitem(sys.modules, processing.__name__, processing)
    env = SimpleNamespace(config={'TruckSim': {}}, controlled_vehicles=[
        SimpleNamespace(position=np.array([100. + 15. * i, 2.]), heading=.1 * i,
                        export_array=np.zeros(15)) for i in range(3)])
    poses, headings, _, _, _ = runner._snapshot(env)
    np.testing.assert_allclose(poses, [[100., 2.], [115., 2.], [130., 2.]])
    np.testing.assert_allclose(headings, [0., .1, .2])


def test_paired_physics_must_match():
    rows = [dict(method=m, physical_case='L4', scenario='straight', seed=0,
                 initial_state_signature='same', target_point_signature='same', planning_calls=46,
                 physical_sim_sha256='same', physical_dll_sha256='same',
                 vehicle_dimensions=[{'length_m': 8., 'width_m': 2.6, 'wheelbase_m': 5.5}],
                 requested_duration_s=5., payload_kg=3500., road_mu=.8) for m in METHODS]
    runner._validate_paired_rows(rows, METHODS, ['L4'], ['straight'], [0])
    rows[1]['vehicle_dimensions'] = [{'length_m': 5., 'width_m': 2.}]
    with pytest.raises(RuntimeError, match='Paired physical settings differ'):
        runner._validate_paired_rows(rows, METHODS, ['L4'], ['straight'], [0])

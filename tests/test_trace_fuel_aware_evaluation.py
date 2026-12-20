"""Regression tests for the TRACE three-chain fuel ablation."""
from __future__ import annotations

import importlib.util
from itertools import combinations
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

if importlib.util.find_spec('gymnasium') is None:
    package = types.ModuleType('highway_env')
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'highway_env')]
    sys.modules.setdefault('highway_env', package)

from data_pipeline.raw_expert_dataset import RawExpertDataset
from highway_env.vehicle.koopman.models.conditional_model import ConditionalKoopman
from highway_env.planner.diffusion.models.control import ControlDiffusionPlanner
from highway_env.planner.diffusion.common.execution import VehicleExecution
from highway_env.planner.diffusion.common.fuel import (
    FuelParameters, compute_fuel_objective,
)
from highway_env.planner.diffusion.config.experiment import load_mode_yaml
from evaluation.ablation.fuel_aware.validation import (
    DISPLAY_NAMES, REQUIRED_LABELS, check_checkpoint_compatibility,
)
from evaluation.ablation.fuel_aware.statistics import (
    parse_multi_checkpoint_specs, parse_seeds, summarize_records, summarize_multiseed,
)
from evaluation.ablation.fuel_aware.sampling import (
    parse_payloads, select_payload_samples, select_figure_samples,
)
from evaluation.ablation.fuel_aware.reporting import (
    latex_payload_table, _normal_sd_band, draw_payload_figure, draw_fuel_figure,
)
from evaluation.ablation.fuel_aware.runner import eval_payload_ablation

METHOD_SUBSETS = [subset for size in (1, 2, 3)
                  for subset in combinations(REQUIRED_LABELS, size)]

SMALL = dict(d_model=32, d_ffn=64, num_heads=4, num_modes=3,
             num_scene_layers=0, num_denoiser_layers=1, dropout=0.0)
CTRL = dict(horizon_steps=40, dt=0.1, inference_steps=2,
            num_train_timesteps=12, max_steer_rad=0.61)
FUEL = dict(empty_mass_kg=4455., rolling_resistance=.007,
            drag_coefficient=.6, frontal_area_m2=6.8,
            drivetrain_efficiency=.86, alpha0=.00156,
            alpha1=.00008, alpha2=1e-8)
ENGINE_MAP = 'highway_env/vehicle/parameters/maps/Engine_175kw_Diesel_3000RPM.csv'


def _k2_checkpoint(path):
    normalization = dict(state_mean=[0.] * 5, state_std=[1.] * 5,
                         control_mean=[0.] * 2, control_std=[1.] * 2)
    conditions = dict(condition_mean=[3500., .6], condition_std=[1000., .1])
    kwargs = dict(history_steps=5, latent_dim=8, hidden_dim=16)
    model = ConditionalKoopman('K2', condition_hidden=12,
                                **normalization, **conditions, **kwargs)
    torch.save(dict(model_type='K2', model_kwargs=kwargs,
                    normalization=normalization, condition_normalization=conditions,
                    condition_hidden=12, model_state=model.state_dict()), path)


def _k2_fuel_checkpoint(path):
    normalization = dict(state_mean=[0.] * 5, state_std=[1.] * 5,
                         control_mean=[0.] * 2, control_std=[1.] * 2)
    conditions = dict(condition_mean=[3500., .6], condition_std=[1000., .1])
    kwargs = dict(history_steps=5, latent_dim=8, hidden_dim=16,
                  fuel_enabled=True, engine_torque_map_path=ENGINE_MAP,
                  fuel_rpm_max=2500., fuel_density_kg_per_l=0.84,
                  fuel_rate_scale_lps=0.01, engine_torque_scale_nm=1000.)
    model = ConditionalKoopman('K2', condition_hidden=12,
                                **normalization, **conditions, **kwargs)
    torch.save(dict(model_type='K2', model_kwargs=kwargs,
                    normalization=normalization, condition_normalization=conditions,
                    condition_hidden=12, model_state=model.state_dict()), path)


def _dataset(root):
    shard_dir = root / 'episodes'
    split_dir = root / 'reports'
    shard_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    count = 2
    fields = {
        'ego_state': np.zeros((count, 14), dtype=np.float32),
        'agent_states': np.zeros((count, 16, 11), dtype=np.float32),
        'agent_valid_mask': np.zeros((count, 16), dtype=bool),
        'map_polylines': np.zeros((count, 8, 32, 10), dtype=np.float32),
        'map_valid_mask': np.zeros((count, 8), dtype=bool),
        'target_point': np.tile([[80., 0.]], (count, 1)).astype(np.float32),
        'target_lane_polyline': np.zeros((count, 32, 10), dtype=np.float32),
        'coarse_trajectories': np.zeros((count, 3, 8, 2), dtype=np.float32),
        'mode_valid_mask': np.ones((count, 3), dtype=bool),
        'expert_trajectory_xy': np.zeros((count, 8, 2), dtype=np.float32),
        'future_trajectory_dense': np.zeros((count, 40, 2), dtype=np.float32),
        'polynomial_future_xy': np.zeros((count, 40, 2), dtype=np.float32),
        'trucksim_future_poses': np.zeros((count, 40, 3), dtype=np.float32),
        'target_mode': np.zeros(count, dtype=np.int64),
        'target_semantic': np.zeros(count, dtype=np.int64),
        'dense_dt': np.full(count, .1, dtype=np.float32),
        'trajectory_horizon_s': np.full(count, 4., dtype=np.float32),
        'koopman_state_hist_si': np.zeros((count, 5, 5), dtype=np.float32),
        'koopman_control_hist_si': np.zeros((count, 4, 2), dtype=np.float32),
        'koopman_pose0_si': np.zeros((count, 3), dtype=np.float32),
        'koopman_payload_kg': np.full(count, 3500., dtype=np.float32),
        'koopman_road_mu': np.full(count, .6, dtype=np.float32),
        'koopman_ltr0': np.zeros(count, dtype=np.float32),
        'koopman_vx_init_kmh': np.full(count, 72., dtype=np.float32),
    }
    fields['ego_state'][:, 0] = 20.
    fields['koopman_state_hist_si'][:, :, 0] = 20.
    fields['target_lane_polyline'][:, :, 0] = np.linspace(-20., 120., 32)
    future_x = np.arange(1, 41, dtype=np.float32) * 2.0
    fields['future_trajectory_dense'][:, :, 0] = future_x[None, :]
    fields['polynomial_future_xy'][:, :, 0] = future_x[None, :]
    fields['trucksim_future_poses'][:, :, 0] = future_x[None, :]
    trucksim_y = 0.1 * np.sin(np.linspace(0.0, np.pi, 40, dtype=np.float32))
    fields['trucksim_future_poses'][:, :, 1] = trucksim_y[None, :]
    fields['trucksim_future_poses'][:, :, 2] = np.arctan2(
        np.gradient(trucksim_y), np.gradient(future_x))[None, :]
    fields['expert_trajectory_xy'][:, :, 0] = np.arange(1, 9) * 10.
    from tests.test_a1_online_runtime import _live_geometry
    fields.update(_live_geometry(batch=count))
    fields['episode_index'] = np.zeros(count, dtype=np.int32)
    fields['frame_index'] = np.arange(4, 4 + count)
    fields['ego_index'] = np.zeros(count, dtype=np.int32)
    fields['seed'] = np.zeros(count, dtype=np.int32)
    for key in ('coarse_trajectories', 'mode_valid_mask', 'target_mode', 'target_semantic'):
        fields.pop(key)
    np.savez(shard_dir / 'episode_000000.npz', **fields)
    (split_dir / 'manifest.json').write_text(json.dumps(dict(
        schema_version='trace_expert_raw_k2_v3', complete=True,
        trajectory={'dt_s': .1}, split_ratios=[0, 0, 1], split_seed=0,
        episode_files=[dict(name='episode_000000.npz', episode_index=0, samples=count)])))


def _save_planner(path, k2_path, *, seed, weight):
    """Legacy helper retained for the unrelated open-loop A1 pipeline test."""
    torch.manual_seed(seed)
    model = ControlDiffusionPlanner(
        SMALL, CTRL,
        execution_config=dict(model='koopman_k2', checkpoint=str(k2_path)),
        loss_config=dict(trajectory=dict(type='paper_mse', weight=1.),
                         fuel=dict(weight=weight, parameters=FUEL),
                         progress=dict(weight=.02 if weight else 0., minimum_progress_m=60.)),
    )
    torch.save(dict(model_config=SMALL, control_config=CTRL,
                    execution_config=model.execution_config,
                    loss_config=model.loss_config, anchors_config=model.anchors_config,
                    koopman_metadata=model.vehicle_model.koopman_metadata,
                    model_state=model.state_dict(), epoch=1), path)


def _save_ablation_planner(path, execution_checkpoint, *, source, relative_weight, seed):
    torch.manual_seed(seed)
    loss_config = dict(
        mode_selection='candidate_score',
        candidate_scoring=dict(
            feasibility_tolerance=1e-4, severity_tie_tolerance=1e-6,
            include_controlled_agents=True, jtp_config='configs/projection/jtp.yaml',
            efficiency=dict(fuel_weight=0., progress_weight=1.),
            severity_weights=dict(collision=1., ttc=1., road=1., stability=1.),
        ),
        training_scheme='anchor_consistent',
        anchor_consistency=dict(weight=.1),
        trajectory=dict(weight=1.),
        background_collision=dict(weight=1.),
        intertruck_collision=dict(weight=1.),
        ttc=dict(weight=1.),
        road_boundary=dict(weight=1.),
        safety=dict(vehicle_length_m=8., vehicle_width_m=2.6,
                    collision_margin_m=.1, ttc_threshold_s=1.,
                    softplus_temperature_m=.2, collision_distance_scale_m=1.,
                    ttc_distance_scale_m=5., road_distance_scale_m=1.),
        ltr=dict(weight=0., limit=.6),
        fuel=dict(weight=0., source=source, relative_weight=relative_weight,
                  relative_epsilon=1e-8, parameters=FUEL),
        progress=dict(weight=.02, minimum_progress_m=60.),
    )
    model = ControlDiffusionPlanner(
        SMALL, CTRL,
        execution_config=dict(model='koopman_k2', checkpoint=str(execution_checkpoint)),
        loss_config=loss_config,
    )
    model._validate_objectives()
    torch.save(dict(
        architecture='TRACE_control_diffusion_safety_v1',
        model_config=SMALL, control_config=CTRL,
        execution_config=model.execution_config,
        loss_config=model.loss_config, anchors_config=model.anchors_config,
        koopman_metadata=model.vehicle_model.koopman_metadata,
        model_state=model.state_dict(), epoch=1,
    ), path)


def _payload_dataset(tmp_path):
    root = tmp_path / 'dataset'
    _dataset(root)
    shard = root / 'episodes' / 'episode_000000.npz'
    with np.load(shard, allow_pickle=False) as archive:
        values = {key: np.asarray(archive[key]).copy() for key in archive.files}
    loads = [3500., 3500., 3500., 0., 7000., 0., 7000., 0., 7000.]
    expanded = {key: np.stack([value[i % len(value)] for i in range(len(loads))])
                for key, value in values.items()}
    expanded['koopman_payload_kg'] = np.asarray(loads, dtype=np.float32)
    np.savez(shard, **expanded)
    manifest_path = root / 'reports' / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['episode_files'][0]['samples'] = len(loads)
    manifest_path.write_text(json.dumps(manifest))
    return root


@pytest.mark.parametrize('methods', METHOD_SUBSETS)
def test_checkpoint_specs_accept_selected_paired_methods(methods):
    parsed = parse_multi_checkpoint_specs([
        f'{method}@{seed}={method}_{seed}.pt'
        for method in methods for seed in (0, 1)
    ])
    assert set(parsed) == {(method, str(seed)) for method in methods for seed in (0, 1)}


def test_checkpoint_specs_require_paired_methods():
    parsed = parse_multi_checkpoint_specs([
        'K2@0=k2_0.pt', 'K2_VT_CPFM@0=vt_0.pt', 'K2_FUEL@0=fuel_0.pt',
        'K2@1=k2_1.pt', 'K2_VT_CPFM@1=vt_1.pt', 'K2_FUEL@1=fuel_1.pt',
    ])
    assert ('K2_FUEL', '1') in parsed
    assert parse_seeds('0,1,2') == [0, 1, 2]
    with pytest.raises(ValueError, match='at least one'):
        parse_multi_checkpoint_specs([])
    with pytest.raises(ValueError, match='Duplicate'):
        parse_multi_checkpoint_specs(['K2=a.pt', 'K2=b.pt'])
    with pytest.raises(ValueError, match='Invalid method'):
        parse_multi_checkpoint_specs(['UNKNOWN=a.pt'])
    with pytest.raises(ValueError, match='Unpaired'):
        parse_multi_checkpoint_specs(['K2_VT_CPFM@0=a.pt', 'K2_FUEL@1=b.pt'])
    with pytest.raises(ValueError, match='Unpaired'):
        parse_multi_checkpoint_specs([
            'K2@0=a.pt', 'K2@1=b.pt', 'K2_VT_CPFM@0=c.pt', 'K2_VT_CPFM@1=d.pt',
            'K2_FUEL@0=e.pt',
        ])
    with pytest.raises(ValueError, match='unique'):
        parse_seeds('1,1')


def _metric_row(fuel, distance, progress, ade, fde):
    return dict(fuel_l=fuel, distance_m=distance, progress_m=progress,
                pvr=float(progress < 60), ade_m=ade, fde_m=fde,
                goal_terminal_error_m=1., speed_mae_proxy_kmh=.5,
                rms_longitudinal_jerk_m_s3=.1)


def test_pooled_fuel_and_multiseed_statistics():
    rows = [_metric_row(.01, 100., 50., 2., 3.),
            _metric_row(.09, 300., 80., 4., 5.)]
    summary = summarize_records(rows)
    assert summary['fuel_l_per_100km'] == pytest.approx(25.)
    assert summary['fuel_l_per_4s'] == pytest.approx(.05)
    assert summary['pvr_pct'] == pytest.approx(50.)
    nested = {method: {'0': {11: rows, 12: [rows[0]]}} for method in REQUIRED_LABELS}
    result, details = summarize_multiseed(nested)
    assert len(details) == 6
    assert result['K2']['std_basis'] == 'inference_seeds'
    nested = {method: {
        '0': {11: rows, 12: rows},
        '1': {11: [rows[0]], 12: [rows[0]]},
    } for method in REQUIRED_LABELS}
    result, _ = summarize_multiseed(nested)
    assert result['K2_FUEL']['std_basis'] == 'training_seeds'
    assert result['K2_FUEL']['fuel_l_per_100km_std_training'] > 0


def test_payload_sampling_and_normal_band(tmp_path):
    root = _payload_dataset(tmp_path)
    source = RawExpertDataset(root, split='test')
    subset, groups, available = select_payload_samples(
        source, [0., 3500., 7000.], max_samples=6, sample_seed=81)
    assert available == {0.: 3, 3500.: 3, 7000.: 3}
    assert [len(groups[value]) for value in [0., 3500., 7000.]] == [2, 2, 2]
    assert len(subset) == 6
    with pytest.raises(ValueError, match='No samples'):
        select_payload_samples(source, [0., 3500., 8000.])
    with pytest.raises(ValueError, match='three'):
        parse_payloads('0,3500')
    x = np.linspace(0, 80, 41)
    paths = np.stack([np.c_[x, np.full_like(x, value)] for value in [-2., 0., 2.]])
    mean, high, low = _normal_sd_band(paths)
    np.testing.assert_allclose(high[:, 1], 2., atol=1e-6)
    np.testing.assert_allclose(low[:, 1], -2., atol=1e-6)


def test_three_method_latex_table():
    metrics = ('fuel_l_per_100km', 'fuel_l_per_4s', 'progress_m', 'ade_m', 'fde_m')
    rows = [dict(payload_kg=payload, method=method,
                 **{key: 10. for key in metrics})
            for payload in (0., 3500., 7000.) for method in REQUIRED_LABELS]
    table = latex_payload_table(rows, [0., 3500., 7000.])
    assert table.count('K2 + VT-CPFM') == 3
    assert table.count(r'\textbf{K2-Fuel (Ours)}') == 3
    assert table.count(r'\textbf{10.00}') == 12


@pytest.mark.parametrize('methods', METHOD_SUBSETS)
def test_selected_method_statistics_and_reports(tmp_path, methods):
    payloads = (0., 3500., 7000.)
    groups = {payload: [2 * i, 2 * i + 1] for i, payload in enumerate(payloads)}
    records, traces = [], {}
    for payload, indices in groups.items():
        for idx in indices:
            traces[idx] = {}
            for method in methods:
                records.append(dict(
                    **_metric_row(.01, 80., 80., 1. + idx % 2, 2. + idx % 2),
                    sample_index=idx, original_sample_index=idx, method=method,
                    payload_kg=payload))
                xy = np.c_[np.linspace(0., 80., 41), np.zeros(41)]
                traces[idx][method] = [dict(
                    xy=xy, gt_xy=xy, speeds_kmh=np.full(41, 72.),
                    cumulative_fuel_l=np.linspace(0., .01, 41))]
    summary, details = summarize_multiseed({
        method: {'single': {0: [row for row in records if row['method'] == method]}}
        for method in reversed(methods)
    })
    assert list(summary) == list(methods)
    assert len(details) == len(methods)
    selected, selection_details = select_figure_samples(groups, payloads, records, traces)
    assert selected == {payload: indices[0] for payload, indices in groups.items()}
    for detail in selection_details.values():
        assert all(np.isfinite(value) for value in detail.values())
        if len(methods) == 1:
            assert detail['path_gap_m'] == detail['speed_gap_kmh'] == detail['fuel_spread_rate'] == 0.
    table = latex_payload_table([
        dict(payload_kg=payload, **summary[method])
        for payload in payloads for method in methods
    ], payloads)
    for method in REQUIRED_LABELS:
        label = DISPLAY_NAMES[method]
        if method == 'K2_FUEL':
            label = r'\textbf{' + label + '}'
        assert table.count(label + ' &') == (3 if method in methods else 0)
    curves = {payload: traces[idx] for payload, idx in selected.items()}
    draw_payload_figure(tmp_path / 'trajectories.pdf', curves, payloads, .1)
    draw_fuel_figure(tmp_path / 'fuel.pdf', curves, payloads, .1)
    for filename in ('trajectories.pdf', 'trajectories.png', 'fuel.pdf', 'fuel.png'):
        assert (tmp_path / filename).stat().st_size > 50


def test_fuel_objective_sources_and_gradient():
    speed = torch.full((2, 3, 41), 20., requires_grad=True)
    payload = torch.tensor([0., 3500.])
    params = FuelParameters(**FUEL)
    vt = compute_fuel_objective({'speeds': speed}, payload, 'vt_cpfm', params=params)
    vt.sum().backward()
    assert speed.grad is not None and torch.isfinite(speed.grad).all()
    assert vt.shape == (2, 3)
    native_volume = torch.full((2, 3, 40), .00001, requires_grad=True)
    cumulative = torch.cumsum(native_volume, dim=-1)
    native = compute_fuel_objective(
        {'speeds': speed.detach(), 'cumulative_fuel_l': cumulative},
        payload, 'koopman_fuel')
    native.sum().backward()
    assert native_volume.grad is not None and torch.isfinite(native_volume.grad).all()
    assert torch.equal(compute_fuel_objective({'speeds': speed.detach()}, payload, 'none'),
                       torch.zeros(2, 3))



def test_anchor_relative_fuel_objective_dispatches_all_sources():
    planner = ControlDiffusionPlanner.__new__(ControlDiffusionPlanner)
    torch.nn.Module.__init__(planner)
    planner.ctrl_cfg = SimpleNamespace(dt=0.1)
    payload = torch.tensor([0.0, 3500.0])
    valid = torch.ones((2, 3), dtype=torch.bool)
    speeds = torch.linspace(20.0, 24.0, 41).view(1, 1, 41).expand(2, 3, 41).clone()
    generated = {'speeds': speeds}
    anchor = {'speeds': speeds.detach() * 0.95}

    planner.loss_config = {'fuel': {'source': 'none', 'relative_epsilon': 1e-8}}
    disabled = planner._relative_fuel_objective(generated, anchor, payload, valid)
    assert disabled['loss'].item() == 0.0
    assert disabled['ratio'].item() == 0.0

    planner.loss_config = {'fuel': {'source': 'vt_cpfm', 'relative_epsilon': 1e-8,
                                    'parameters': FUEL}}
    vt = planner._relative_fuel_objective(generated, anchor, payload, valid)
    assert vt['generated_fuel'].shape == (2, 3)
    assert torch.isfinite(vt['loss'])

    direct_volume = torch.full((2, 3, 40), 0.0002)
    anchor_volume = torch.full((2, 3, 40), 0.0001)
    planner.loss_config = {'fuel': {'source': 'koopman_fuel', 'relative_epsilon': 1e-8}}
    direct = planner._relative_fuel_objective(
        {**generated, 'cumulative_fuel_l': torch.cumsum(direct_volume, dim=-1)},
        {**anchor, 'cumulative_fuel_l': torch.cumsum(anchor_volume, dim=-1)},
        payload, valid)
    assert torch.allclose(direct['ratio'], torch.tensor(2.0), atol=1e-6)
    assert torch.allclose(direct['improvement_pct'], torch.tensor(-100.0), atol=1e-5)

def test_vt_cpfm_execution_gradient_through_ordinary_k2(tmp_path):
    checkpoint = tmp_path / 'k2.pt'
    _k2_checkpoint(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    saved['model_state']['B'][0, 0] = .5
    torch.save(saved, checkpoint)
    execution = VehicleExecution(dict(model='koopman_k2', checkpoint=str(checkpoint)))
    assert not execution.koopman.fuel_enabled
    controls = torch.zeros(2, 3, 40, 2)
    controls[..., 0] = 1.0
    controls.requires_grad_()
    context = {
        'koopman_state_hist_si': torch.zeros(2, 5, 5),
        'koopman_control_hist_si': torch.zeros(2, 4, 2),
        'koopman_pose0_si': torch.zeros(2, 3),
        'koopman_payload_kg': torch.tensor([0., 3500.]),
        'koopman_road_mu': torch.tensor([.6, .6]),
    }
    context['koopman_state_hist_si'][:, :, 0] = 20.
    prediction = execution(controls, {}, context)
    objective = compute_fuel_objective(
        prediction, context['koopman_payload_kg'], 'vt_cpfm',
        params=FuelParameters(**FUEL))
    objective.mean().backward()
    assert controls.grad is not None and torch.isfinite(controls.grad).all()
    assert controls.grad.abs().sum() > 0


def test_k2_fuel_execution_readout_gradient(tmp_path):
    checkpoint = tmp_path / 'k2_fuel.pt'
    _k2_fuel_checkpoint(checkpoint)
    execution = VehicleExecution(dict(model='koopman_k2', checkpoint=str(checkpoint)))
    assert execution.koopman.fuel_enabled
    controls = (torch.randn(2, 3, 40, 2) * .1).requires_grad_()
    context = {
        'koopman_state_hist_si': torch.zeros(2, 5, 5),
        'koopman_control_hist_si': torch.zeros(2, 4, 2),
        'koopman_pose0_si': torch.zeros(2, 3),
        'koopman_payload_kg': torch.tensor([0., 3500.]),
        'koopman_road_mu': torch.tensor([.6, .6]),
    }
    context['koopman_state_hist_si'][:, :, 0] = 20.
    prediction = execution(controls, {}, context)
    assert prediction['fuel_rate_lps'].shape == (2, 3, 40)
    assert prediction['fuel_volume_l'].shape == (2, 3, 40)
    assert prediction['cumulative_fuel_l'].shape == (2, 3, 40)
    assert torch.allclose(
        prediction['cumulative_fuel_l'][..., -1],
        prediction['fuel_volume_l'].sum(dim=-1), atol=1e-7)
    anchor_controls = (controls.detach() * 0.35)
    with torch.no_grad():
        anchor_prediction = execution(anchor_controls, {}, context)
    planner = ControlDiffusionPlanner.__new__(ControlDiffusionPlanner)
    torch.nn.Module.__init__(planner)
    planner.loss_config = {'fuel': {'source': 'koopman_fuel', 'relative_epsilon': 1e-8}}
    planner.ctrl_cfg = SimpleNamespace(dt=0.1)
    relative = planner._relative_fuel_objective(
        prediction, anchor_prediction, context['koopman_payload_kg'],
        torch.ones((2, 3), dtype=torch.bool))
    relative['loss'].backward()
    assert controls.grad is not None and torch.isfinite(controls.grad).all()
    assert controls.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in execution.koopman.parameters())



def test_planner_control_head_gradient_flows_through_frozen_k2_fuel(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'k2_fuel_direct.pt'
    _k2_fuel_checkpoint(checkpoint)

    class _TestAnchorManager:
        bank_sha256 = 'test-bank'
        config = {'strategy': 'fixed'}

    monkeypatch.setattr(
        'highway_env.planner.fixed_anchor_manager.FixedAnchorManager',
        lambda *args, **kwargs: _TestAnchorManager(),
    )
    planner = ControlDiffusionPlanner(
        SMALL, CTRL,
        execution_config=dict(model='koopman_k2', checkpoint=str(checkpoint)),
        loss_config={
            'fuel': {'source': 'koopman_fuel', 'relative_weight': 0.1},
            'candidate_scoring': {'efficiency': {'fuel_weight': 0.0, 'progress_weight': 1.0}},
        },
        anchors_config={'strategy': 'fixed'},
    )

    batch, modes = 2, 3
    tokens = torch.randn(batch, modes, SMALL['d_model'])
    controls = torch.tanh(
        planner.denoiser.control_head(tokens).reshape(batch, modes, 40, 2)
    ) * planner.control_limits
    context = {
        'koopman_state_hist_si': torch.zeros(batch, 5, 5),
        'koopman_control_hist_si': torch.zeros(batch, 4, 2),
        'koopman_pose0_si': torch.zeros(batch, 3),
        'koopman_payload_kg': torch.tensor([0.0, 3500.0]),
        'koopman_road_mu': torch.tensor([0.6, 0.6]),
    }
    context['koopman_state_hist_si'][:, :, 0] = 20.0
    prediction = planner.vehicle_model(controls, {}, context)
    fuel_objective = compute_fuel_objective(
        prediction, context['koopman_payload_kg'], 'koopman_fuel'
    ).mean()
    fuel_objective.backward()

    grad = planner.denoiser.control_head[-1].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in planner.vehicle_model.koopman.parameters())

def test_fuel_ablation_configs_are_three_distinct_chains():
    configs = {name: load_mode_yaml(f'configs/train/fuel_ablation/{name}.yaml')
               for name in ('k2', 'k2_vt_cpfm', 'k2_fuel')}
    assert configs['k2_fuel']['execution']['checkpoint'] == configs['k2_vt_cpfm']['execution']['checkpoint']
    assert configs['k2']['losses']['fuel']['source'] == 'none'
    assert configs['k2_vt_cpfm']['losses']['fuel']['source'] == 'vt_cpfm'
    assert configs['k2_fuel']['losses']['fuel']['source'] == 'koopman_fuel'
    assert configs['k2']['losses']['candidate_scoring']['efficiency']['fuel_weight'] == 0.
    for name in ('k2_fuel', 'k2_vt_cpfm'):
        assert configs[name]['losses']['candidate_scoring']['efficiency']['fuel_weight'] == 1.


def test_three_yaml_configs_pass_planner_objective_validation(tmp_path, monkeypatch):
    ordinary = tmp_path / 'k2.pt'
    fuel = tmp_path / 'k2_fuel.pt'
    _k2_checkpoint(ordinary)
    _k2_fuel_checkpoint(fuel)
    class _TestAnchorManager:
        bank_sha256 = 'test-bank'
        config = {'strategy': 'fixed'}
    monkeypatch.setattr(
        'highway_env.planner.fixed_anchor_manager.FixedAnchorManager',
        lambda *args, **kwargs: _TestAnchorManager(),
    )
    for name, execution_checkpoint in (
        ('k2', ordinary), ('k2_vt_cpfm', ordinary), ('k2_fuel', fuel),
    ):
        config = load_mode_yaml(f'configs/train/fuel_ablation/{name}.yaml')
        config['execution']['checkpoint'] = str(execution_checkpoint)
        model = ControlDiffusionPlanner(
            config['model'], config['control'],
            execution_config=config['execution'],
            loss_config=config['losses'], anchors_config=config['anchors'],
        )
        model._validate_objectives()


def test_k2_fuel_checkpoint_compatibility_is_not_compared_by_full_hash():
    reference = dict(model_config={}, control_config={}, anchors_config={},
                     shared_loss_signature='loss', k2_structure_signature='structure',
                     execution_kind='koopman_k2', mode_selection='candidate_score',
                     k2_signature='ordinary-k2', fuel_enabled=False)
    check_checkpoint_compatibility(reference, reference, 'K2@single')
    check_checkpoint_compatibility(reference, {**reference}, 'K2_VT_CPFM@single')
    fuel = {**reference, 'k2_signature': 'fuel-k2-has-extra-heads', 'fuel_enabled': True}
    check_checkpoint_compatibility(reference, fuel, 'K2_FUEL@single')
    with pytest.raises(ValueError, match='same frozen K2'):
        check_checkpoint_compatibility(reference,
            {**reference, 'k2_signature': 'different'}, 'K2_VT_CPFM@single')


def test_two_method_runner_without_k2(tmp_path, monkeypatch):
    """Exercise orchestration with synthetic inference, independent of planner loading."""
    from unittest.mock import Mock
    from evaluation.ablation.fuel_aware import runner
    from evaluation.ablation.fuel_aware.validation import FUEL_SOURCES

    methods = ('K2_VT_CPFM', 'K2_FUEL')
    checkpoints = {}
    for method in reversed(methods):
        path = tmp_path / f'{method}.pt'
        path.write_bytes(method.encode())
        checkpoints[method] = path

    def load_checkpoint(path, **kwargs):
        method = path.stem
        losses = load_mode_yaml('configs/train/fuel_ablation/base.yaml')['losses']
        losses['fuel'].update(source=FUEL_SOURCES[method], relative_weight=.1)
        model = Mock(loss_config=losses)
        model.vehicle_model.kind = 'koopman_k2'
        model.vehicle_model.fuel_enabled = method == 'K2_FUEL'
        model.to.return_value = model
        return model, dict(model_config=SMALL, control_config=CTRL, anchors_config={})

    def infer(model, dataset, *, method, train_seed, seed, **kwargs):
        rows, traces = [], {}
        for idx in range(len(dataset)):
            shard, sample = dataset._index[idx]
            rows.append(dict(
                **_metric_row(.01, 80., 80., 1., 2.),
                fuel_l_per_100km=12.5, method=method, train_seed=train_seed,
                inference_seed=seed, sample_index=idx,
                original_sample_index=dataset.source_indices[idx],
                shard_name=dataset.shard_paths[shard].name, shard_sample_index=sample,
                payload_kg=float(dataset[idx][1]['koopman_payload_kg'].item()),
                road_mu=.6, initial_speed_kmh=72.))
            xy = np.c_[np.linspace(0., 80., 41), np.zeros(41)]
            traces[idx] = dict(xy=xy, gt_xy=xy, speeds_kmh=np.full(41, 72.),
                               cumulative_fuel_l=np.linspace(0., .01, 41))
        return rows, traces

    monkeypatch.setattr(runner, 'load_control_checkpoint', load_checkpoint)
    monkeypatch.setattr(runner, 'k2_signature', lambda model: str(model.vehicle_model.fuel_enabled))
    monkeypatch.setattr(runner, 'k2_structure_signature', lambda model: 'shared')
    monkeypatch.setattr(runner, '_infer_one', infer)
    result = eval_payload_ablation(
        checkpoints, yaml_config='configs/train/fuel_ablation/base.yaml',
        dataset_root=_payload_dataset(tmp_path), split='test', num_samples=3,
        device='cpu', inference_seeds=[0], output_dir=tmp_path / 'evaluation')
    assert list(result['summary']) == list(methods)
    assert len(result['summary_by_payload']) == 6
    assert result['manifest']['methods'] == list(methods)
    assert set(result['manifest']['method_names']) == set(methods)
    assert set(result['manifest']['fuel_objectives']) == set(methods)


@pytest.mark.parametrize('methods', METHOD_SUBSETS)
def test_end_to_end_selected_method_evaluation_smoke(tmp_path, methods):
    dataset_root = _payload_dataset(tmp_path)
    k2_checkpoint = tmp_path / 'execution_ordinary_k2.pt'
    k2_fuel_checkpoint = tmp_path / 'execution_k2_fuel.pt'
    _k2_checkpoint(k2_checkpoint)
    _k2_fuel_checkpoint(k2_fuel_checkpoint)
    checkpoints = {}
    for method, source, weight, execution_checkpoint, seed in (
        ('K2', 'none', 0., k2_checkpoint, 0),
        ('K2_VT_CPFM', 'vt_cpfm', .1, k2_checkpoint, 1),
        ('K2_FUEL', 'koopman_fuel', .1, k2_fuel_checkpoint, 2),
    ):
        if method not in methods:
            continue
        planner_checkpoint = tmp_path / f'planner_{method.lower()}.pt'
        _save_ablation_planner(planner_checkpoint, execution_checkpoint,
                               source=source, relative_weight=weight, seed=seed)
        checkpoints[method] = planner_checkpoint
    output = tmp_path / 'evaluation'
    result = eval_payload_ablation(
        checkpoints, yaml_config='configs/train/fuel_ablation/base.yaml',
        dataset_root=dataset_root, split='test', num_samples=3,
        batch_size=3, device='cpu', inference_seeds=[31],
        payloads=[0., 3500., 7000.], progress_threshold_m=60.,
        output_dir=output,
    )
    assert len(result['summary_by_payload']) == 3 * len(methods)
    assert list(result['summary']) == list(methods)
    manifest = result['manifest']
    assert manifest['methods'] == list(methods)
    assert set(manifest['method_names']) == set(methods)
    assert set(manifest['fuel_objectives']) == set(methods)
    table = (output / 'fuel_ablation_table.tex').read_text(encoding='utf-8')
    for method in REQUIRED_LABELS:
        label = DISPLAY_NAMES[method]
        if method == 'K2_FUEL':
            label = r'\textbf{' + label + '}'
        assert table.count(label + ' &') == (3 if method in methods else 0)
    if len(methods) == 1:
        for example in manifest['figure_examples'].values():
            assert example['path_gap_m'] == 0.
            assert example['speed_gap_kmh'] == 0.
            assert example['fuel_spread_rate'] == 0.
            assert all(np.isfinite(example[key]) for key in (
                'quality_score', 'combined_score', 'worst_ade_m', 'worst_fde_m'))
    for name in ('metrics_summary.csv', 'metrics_summary_by_payload.csv',
                 'metrics_per_sample.csv', 'fuel_ablation_table.tex',
                 'fuel_ablation.pdf', 'fuel_ablation.png',
                 'fuel_consumption.pdf', 'fuel_consumption.png',
                 'evaluation_manifest.json'):
        assert (output / name).stat().st_size > 50
    with (output / 'metrics_per_sample.csv').open(encoding='utf-8') as stream:
        import csv
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 * len(methods)
    assert {row['method'] for row in rows} == set(methods)
    native = [row['native_fuel_l'] for row in rows if row['method'] == 'K2_FUEL']
    assert all(value not in ('', 'None') for value in native)
    assert all(row['native_fuel_l'] == '' for row in rows if row['method'] != 'K2_FUEL')

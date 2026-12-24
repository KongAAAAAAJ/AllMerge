"""Install TRACE Control Smoothness Loss V1 without replacing V4/Frenet code."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import shutil

MODEL = 'highway_env/planner/diffusion/models/control.py'
TRAIN = 'highway_env/planner/diffusion/training/control.py'
HELPER = 'highway_env/planner/diffusion/common/control_smoothness.py'
TEST = 'tests/test_control_smoothness_v1.py'

HELPER_TEXT = '''"""Physical-unit first-difference regularization of generated control candidates."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class ControlSmoothnessConfig:
    # Missing block means the original objective, including old checkpoints.
    acceleration_rate_weight: float = 0.0
    steering_rate_weight: float = 0.0
    acceleration_rate_scale_mps3: float = 2.0
    steering_rate_scale_radps: float = 0.05

    def __post_init__(self):
        for key in ('acceleration_rate_weight', 'steering_rate_weight',
                    'acceleration_rate_scale_mps3', 'steering_rate_scale_radps'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'control_smoothness.{key} must be a finite number')
            if value < 0 or ('scale' in key and value == 0):
                raise ValueError(f'Invalid control_smoothness.{key}={value}')


def control_smoothness_objective(controls, valid_modes, dt, config):
    """Controls are SI [B,M,H,2]; only valid modes contribute to the mean."""
    if controls.ndim != 4 or controls.shape[-1] != 2 or controls.shape[-2] < 2:
        raise ValueError('Expected physical controls [B,M,H>=2,2]')
    if valid_modes.shape != controls.shape[:2] or valid_modes.dtype != torch.bool:
        raise ValueError('Expected boolean valid_modes [B,M]')
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')
    # Select before differencing: invalid padded modes cannot contaminate loss.
    valid_controls = controls[valid_modes]
    if valid_controls.shape[0] == 0:
        raise ValueError('Control smoothness requires at least one valid mode')
    # Compute in float32 or higher, avoiding reduced-precision differences.
    if valid_controls.dtype in (torch.float16, torch.bfloat16):
        valid_controls = valid_controls.float()
    rates = torch.diff(valid_controls, dim=-2) / dt
    a_loss = (rates[..., 0] / config.acceleration_rate_scale_mps3).square().mean()
    d_loss = (rates[..., 1] / config.steering_rate_scale_radps).square().mean()
    weighted = (config.acceleration_rate_weight * a_loss
                + config.steering_rate_weight * d_loss)
    # Disabled terms do not alter the previous optimization graph.
    if config.acceleration_rate_weight == 0 and config.steering_rate_weight == 0:
        weighted = controls.new_zeros(())
    return weighted, {
        'acceleration_rate_loss': a_loss.detach(),
        'steering_rate_loss': d_loss.detach(),
        'control_smoothness_loss': weighted.detach(),
        'acceleration_rate_rms': rates[..., 0].detach().square().mean().sqrt(),
        'steering_rate_rms': rates[..., 1].detach().square().mean().sqrt(),
    }


@torch.no_grad()
def execution_jerk_diagnostics(poses, dt):
    """Selected nominal K2 poses [B,H+1,3]; position jerk in terminal-node body axes.

    These monitoring scalars are not a training objective or a substitute for
    the formal V4 evaluation. No new K2 rollout is performed.
    """
    if poses.ndim != 3 or poses.shape[-1] != 3 or poses.shape[-2] < 4:
        raise ValueError('Expected selected poses [B,H+1>=4,3]')
    if poses.dtype in (torch.float16, torch.bfloat16):
        poses = poses.float()
    j = torch.diff(poses[..., :2], n=3, dim=-2) / dt**3
    yaw = poses[:, 3:, 2]
    c, s = yaw.cos(), yaw.sin()
    jx = c * j[..., 0] + s * j[..., 1]
    jy = -s * j[..., 0] + c * j[..., 1]
    return {
        'execution_longitudinal_jerk_rms': jx.square().mean().sqrt(),
        'execution_lateral_jerk_rms': jy.square().mean().sqrt(),
    }
'''

TEST_TEXT = '''"""Control Smoothness V1 unit tests (no TruckSim or checkpoint required)."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec('gymnasium') is None and 'highway_env' not in sys.modules:
    pkg = types.ModuleType('highway_env')
    pkg.__path__ = [str(ROOT / 'highway_env')]
    sys.modules['highway_env'] = pkg

from highway_env.planner.diffusion.common.control_smoothness import (
    ControlSmoothnessConfig, control_smoothness_objective, execution_jerk_diagnostics,
)
from learning.config import load_yaml_config


def test_constant_nonzero_commands_zero_loss():
    u = torch.tensor([1.0, .06]).expand(2, 3, 40, 2).clone().requires_grad_()
    w, m = control_smoothness_objective(u, torch.ones(2, 3, dtype=torch.bool), .1,
                                      ControlSmoothnessConfig(.1, .1))
    assert w.item() == 0
    w.backward()
    assert torch.equal(u.grad, torch.zeros_like(u))
    assert m['steering_rate_rms'].item() == 0


def test_si_rates_mask_and_gradient():
    t = torch.arange(40, dtype=torch.float64)
    u = torch.stack((.2*t, .005*t), -1).view(1, 1, 40, 2).repeat(2, 3, 1, 1)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    u[~mask] = float('nan')
    u.requires_grad_()
    w, m = control_smoothness_objective(u, mask, .1, ControlSmoothnessConfig(.1, .1))
    assert w.item() == pytest.approx(.2)
    assert m['acceleration_rate_loss'].item() == pytest.approx(1.)
    assert m['steering_rate_loss'].item() == pytest.approx(1.)
    assert m['acceleration_rate_rms'].item() == pytest.approx(2.)
    assert m['steering_rate_rms'].item() == pytest.approx(.05)
    w.backward()
    assert torch.isfinite(u.grad).all()
    assert torch.count_nonzero(u.grad[mask]) > 0
    assert torch.count_nonzero(u.grad[~mask]) == 0


def test_disabled_objective_keeps_baseline_and_diagnostics():
    u = torch.randn(2, 3, 40, 2, requires_grad=True)
    orig = u.square().mean()
    w, m = control_smoothness_objective(u, torch.ones(2,3,dtype=torch.bool), .1, ControlSmoothnessConfig())
    torch.testing.assert_close(orig + w, orig, rtol=0, atol=0)
    g1, = torch.autograd.grad(orig+w, u, retain_graph=True)
    g0, = torch.autograd.grad(orig, u)
    torch.testing.assert_close(g1, g0, rtol=0, atol=0)
    assert m['acceleration_rate_loss'] > 0


def test_jerk_monitor_units_rotation_and_no_gradient():
    t = torch.arange(41, dtype=torch.float64)*.1
    # Third derivative in world y is 3; yaw=pi/2 gives longitudinal=3
    p = torch.stack((torch.zeros_like(t), .5*t**3, torch.full_like(t, torch.pi/2)), -1)[None].requires_grad_()
    m = execution_jerk_diagnostics(p,.1)
    assert m['execution_longitudinal_jerk_rms'].item() == pytest.approx(3.)
    assert m['execution_lateral_jerk_rms'].item() == pytest.approx(0., abs=1e-10)
    assert not m['execution_longitudinal_jerk_rms'].requires_grad


@pytest.mark.parametrize('kw', [dict(acceleration_rate_weight=-1), dict(steering_rate_scale_radps=0),
                                 dict(acceleration_rate_scale_mps3=float('nan'))])
def test_invalid_config(kw):
    with pytest.raises(ValueError): ControlSmoothnessConfig(**kw)


@pytest.mark.parametrize('stem', ['k2_fuel','k2_vt_cpfm'])
def test_experiment_config_only_changes_smoothness_and_output(stem):
    base = ROOT/'configs/train/fuel_ablation'
    orig = load_yaml_config(base/(stem+'.yaml'))
    new = load_yaml_config(base/(stem+'_smooth_v1.yaml'))
    smooth = new['control']['losses'].pop('control_smoothness')
    assert ControlSmoothnessConfig(**smooth) == ControlSmoothnessConfig(.1,.1,2.,.05)
    assert new['control']['training']['output_dir'] != orig['control']['training']['output_dir']
    new['control']['training']['output_dir'] = orig['control']['training']['output_dir']
    assert orig == new

def test_actual_anchor_consistent_forward_adds_loss_and_keeps_existing_terms():
    from types import SimpleNamespace
    from highway_env.planner.diffusion.models.control import ControlDiffusionPlanner
    from highway_env.planner.diffusion.training.control import METRIC_KEYS

    # Exercise the real training objective with controlled stand-ins for the
    # neural sampler, frozen execution, and safety/fuel calculations.
    B, M, H = 2, 3, 40
    mask = torch.tensor([[True, True, False], [True, False, True]])
    t = torch.arange(H, dtype=torch.float64)
    u = torch.stack((.2 * t, .005 * t), -1).view(1,1,H,2).repeat(B,M,1,1).requires_grad_()
    anchor = torch.zeros_like(u)
    features = dict(ego_state=torch.zeros(B,14), mode_valid_mask=mask,
                    coarse_controls=anchor, coarse_trajectories=torch.zeros(B,M,8,2))
    for name in ('road_lane_geometry','road_lane_point_mask','road_lane_mask','road_lane_connections',
                 'road_current_lane_slot','road_target_lane_slot'):
        features[name] = torch.zeros(1)
    truth = torch.zeros(B,H,2)
    safety_targets = {'platoon_reference_poses': torch.zeros(B,2,H+1,3)}
    ctx = {'koopman_payload_kg':torch.zeros(B)}
    calls = []

    def rollout(c, *_):
        calls.append(c)
        xy = torch.cat((c.new_zeros(B,M,1,2), c.cumsum(dim=-2)*.1), -2)
        poses = torch.cat((xy, xy.new_zeros(B,M,H+1,1)), -1)
        return dict(poses=poses, speeds=xy[...,0], ltr=None)

    def safety(*_):
        keys = ('background_collision_loss','intertruck_collision_loss','ttc_loss','road_boundary_loss',
                'ttc_background_loss','ttc_intertruck_loss','safety_mode_count','background_collision_rate',
                'intertruck_collision_rate','ttc_background_violation_rate','ttc_intertruck_violation_rate',
                'road_violation_rate','background_min_gap_m','intertruck_min_gap_m','max_road_violation_m')
        return {k:u.new_zeros(()) for k in keys}

    def fuel(*_):
        z = u.new_zeros(())
        return dict(loss=z, ratio=z, improvement_pct=z, generated_fuel=u.new_zeros(B,M), anchor_fuel=u.new_zeros(B,M))

    p = SimpleNamespace(ctrl_cfg=SimpleNamespace(horizon_steps=H,dt=.1),
        loss_config={'anchor_consistency':{'weight':.1}},
        _prepare_anchors=lambda f,c:f, _sample_controls=lambda *a,**k:u,
        _all_predictions=rollout,
        _select_candidate_mode=lambda *a:dict(selected_mode=torch.zeros(B,dtype=torch.long),candidate_scores={}),
        _select_anchor_expert_mode=ControlDiffusionPlanner._select_anchor_expert_mode,
        _masked_mode_mean=ControlDiffusionPlanner._masked_mode_mean,
        _all_mode_safety_objectives=safety, _relative_fuel_objective=fuel,
        _weight=lambda name:0. if name in ('progress','ltr') else 1., _relative_fuel_weight=lambda:.1)
    fn = ControlDiffusionPlanner._forward_train_anchor_consistent
    p.control_smoothness = ControlSmoothnessConfig()
    base = fn(p, features, truth, safety_targets, context=ctx)
    p.control_smoothness = ControlSmoothnessConfig(.1,.1)
    improved = fn(p, features, truth, safety_targets, context=ctx)
    assert (improved['loss']-base['loss']).item() == pytest.approx(.2)
    assert improved['control_smoothness_loss'].item() == pytest.approx(.2)
    for k in METRIC_KEYS:
        assert k in improved
    for k in ('trajectory_loss','anchor_consistency_loss','fuel_loss','road_boundary_loss','selected_mode'):
        torch.testing.assert_close(base[k], improved[k])
    g1, = torch.autograd.grad(improved['loss'],u,retain_graph=True)
    g0, = torch.autograd.grad(base['loss'],u)
    assert torch.count_nonzero((g1-g0)[mask]) > 0
    assert torch.count_nonzero((g1-g0)[~mask]) == 0
    assert len(calls) == 4  # two existing rollouts each, no added K2 call

'''

CONFIG_TEXT = '''# Control Smoothness Loss V1. The original fuel-ablation configuration is preserved.
extends: {stem}.yaml

control:
  training:
    output_dir: G:/all_merge/outputs/compare/{stem}_a1_smooth_v1
  losses:
    control_smoothness:
      acceleration_rate_weight: 0.1
      steering_rate_weight: 0.1
      acceleration_rate_scale_mps3: 2.0
      steering_rate_scale_radps: 0.05
'''


def replace_once(s, old, new, where):
    count = s.count(old)
    if count != 1:
        raise ValueError(f'{where}: expected one matching code block, found {count}; no files changed')
    return s.replace(old, new, 1)


def plan(root):
    src = (root / MODEL).read_text(encoding='utf-8')
    tr = (root / TRAIN).read_text(encoding='utf-8')
    # Never replace the full source file with an older snapshot. These anchors
    # are independent of the Cartesian/Frenet predictor or JTP implementation.
    imp = 'from highway_env.planner.diffusion.common.vehicle_geometry import resolve_ego_body_geometry\n'
    src = replace_once(src, imp, imp + '''from highway_env.planner.diffusion.common.control_smoothness import (
    ControlSmoothnessConfig, control_smoothness_objective, execution_jerk_diagnostics,
)
''', MODEL + ': import')
    old = "        self.loss_config = dict(loss_config or {})\n"
    src = replace_once(src, old, old + '''        self.control_smoothness = ControlSmoothnessConfig(
            **self.loss_config.get('control_smoothness', {})
        )
''', MODEL + ': configuration')
    # Both existing objective families emit identical new diagnostics. V1's
    # new experiment configs use anchor_consistent. Existing weights default 0.
    for fn, next_fn in [('_forward_train_goal_endpoint', '_forward_train_anchor_consistent'),
                        ('_forward_train_anchor_consistent', 'infer_multimodal')]:
        a = src.index('    def ' + fn + '(')
        b = src.index('    def ' + next_fn + '(', a+1)
        body = src[a:b]
        mask = "features['mode_valid_mask'].bool()" if fn.endswith('goal_endpoint') else 'valid_modes'
        old = '        total = (\n'
        body = replace_once(body, old, '''        smoothness_loss, smoothness_metrics = control_smoothness_objective(
            controls_all, ''' + mask + ''', cfg.dt, self.control_smoothness,
        )
        total = (
''', fn + ': loss')
        old = "            + self._weight('progress') * progress_loss\n"
        body = replace_once(body, old, old + '            + smoothness_loss\n', fn + ': total')
        old = '        return output\n'
        body = replace_once(body, old, '''        output.update(smoothness_metrics)
        output.update(execution_jerk_diagnostics(selected_poses, cfg.dt))
        return output
''', fn + ': metrics')
        src = src[:a]+body+src[b:]
    old = "    'road_boundary_loss', 'ltr_loss', 'fuel_loss', 'progress_loss',\n"
    tr = replace_once(tr, old, old + '''    'acceleration_rate_loss', 'steering_rate_loss', 'control_smoothness_loss',
    'acceleration_rate_rms', 'steering_rate_rms',
    'execution_longitudinal_jerk_rms', 'execution_lateral_jerk_rms',
''', TRAIN + ': metrics')
    old = "        writer = csv.DictWriter(stream, fieldnames=list(history[0]))\n"
    tr = replace_once(tr, old, '''        # Preserve old history rows when resuming an unchanged legacy experiment.
        # New diagnostic columns are blank for epochs that never recorded them.
        fieldnames = list(dict.fromkeys(key for row in history for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
''', TRAIN + ': history')
    old = '''            f'fuel_gain={val_metrics["fuel_improvement_pct"]:.2f}% '\n'''
    tr = replace_once(tr, old, old + '''            f'smooth={val_metrics["control_smoothness_loss"]:.4f} '
            f'a_rate={val_metrics["acceleration_rate_rms"]:.3f}m/s^3 '
            f'delta_rate={val_metrics["steering_rate_rms"]:.4f}rad/s '
            f'jerk_x={val_metrics["execution_longitudinal_jerk_rms"]:.3f} '
            f'jerk_y={val_metrics["execution_lateral_jerk_rms"]:.3f} '
''', TRAIN + ': console')
    new_files = {HELPER: HELPER_TEXT, TEST: TEST_TEXT}
    for stem in ('k2_fuel', 'k2_vt_cpfm'):
        base = f'configs/train/fuel_ablation/{stem}.yaml'
        if not (root / base).is_file():
            raise FileNotFoundError(root / base)
        new_files[f'configs/train/fuel_ablation/{stem}_smooth_v1.yaml'] = CONFIG_TEXT.format(stem=stem)
    for name in new_files:
        if (root / name).exists():
            raise FileExistsError(f'{name} already exists; no files changed')
    files = {MODEL: src, TRAIN: tr, **new_files}
    for name, data in files.items():
        if name.endswith('.py'):
            compile(data, name, 'exec')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        files = plan(root)
    except (ValueError, OSError) as exc:
        print(f'[BLOCKED] {exc}')
        return 1
    print('[CHECK] All code insertion points verified.')
    if not (root / 'highway_env/planner/diffusion/common/background_prediction.py').exists():
        print('[WARNING] V4 Frenet module not found. Install V4 before formal comparative training.')
    for name in files:
        print('  ', name)
    if args.check_only:
        print('[CHECK ONLY] No files changed.')
        return 0
    backup = root / '.trace_backups' / ('control_smoothness_v1_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for name in (MODEL, TRAIN):
        dest = backup / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, dest)
    touched = []
    try:
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            touched.append(name)
            path.write_text(data, encoding='utf-8')
    except OSError:
        for name in touched:
            if name in (MODEL, TRAIN):
                shutil.copy2(backup/name, root/name)
            elif (root/name).exists():
                (root/name).unlink()
        raise
    print(f'[INSTALLED] {len(files)} files; originals backed up to {backup}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

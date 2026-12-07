"""Validation contracts for the three TRACE fuel execution chains."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from highway_env.planner.diffusion.common.fuel import FuelParameters
from highway_env.planner.diffusion.config.experiment import load_mode_yaml

REQUIRED_LABELS = ('K2', 'K2_VT_CPFM', 'K2_FUEL')
FUEL_SOURCES = {
    'K2': 'none',
    'K2_VT_CPFM': 'vt_cpfm',
    'K2_FUEL': 'koopman_fuel',
}
DISPLAY_NAMES = {
    'K2': 'K2',
    'K2_VT_CPFM': 'K2 + VT-CPFM',
    'K2_FUEL': 'K2-Fuel (Ours)',
}


def resolve_device(name: str) -> torch.device:
    return torch.device('cuda' if name == 'auto' and torch.cuda.is_available()
                        else 'cpu' if name == 'auto' else name)


def fuel_parameters_from_yaml(path: str | Path) -> FuelParameters:
    cfg = load_mode_yaml(path)
    if cfg['output_space'] != 'control':
        raise ValueError('Fuel evaluation requires output_space: control YAML')
    values = cfg.get('losses', {}).get('fuel', {}).get('parameters')
    if not isinstance(values, dict):
        raise ValueError('Set calibrated control.losses.fuel.parameters in YAML; '
                         'these must use litres/second at power in kW.')
    params = FuelParameters(**values)
    params.validate()
    return params


def checkpoint_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for part in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def _stable_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def k2_signature(model) -> str:
    if model.vehicle_model.kind != 'koopman_k2':
        raise ValueError('Fuel ablation requires koopman_k2 execution for every method')
    h = hashlib.sha256()
    for key, tensor in sorted(model.vehicle_model.koopman.state_dict().items()):
        h.update(key.encode('utf-8'))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def k2_structure_signature(model) -> str:
    metadata = model.vehicle_model.koopman_metadata
    kwargs = dict(metadata['model_kwargs'])
    for key in ('fuel_enabled', 'engine_torque_map_path', 'fuel_rate_map_path', 'fuel_rpm_max'):
        kwargs.pop(key, None)
    structure = {
        'model_type': metadata['model_type'],
        'model_kwargs': kwargs,
        'normalization': metadata['normalization'],
        'condition_normalization': metadata['condition_normalization'],
        'condition_hidden': metadata['condition_hidden'],
    }
    return _stable_hash(structure)


def shared_loss_signature(loss_cfg: dict) -> str:
    keys = ('training_scheme', 'anchor_consistency', 'trajectory',
            'background_collision', 'intertruck_collision', 'ttc',
            'road_boundary', 'safety', 'ltr', 'progress', 'candidate_scoring')
    return _stable_hash({key: loss_cfg[key] for key in keys})


def check_ablation_objectives(method: str, model, params: FuelParameters):
    """Require the frozen execution model and loss source assigned to each method."""
    if method not in FUEL_SOURCES:
        raise ValueError(f'Unknown fuel ablation method: {method}')
    loss_cfg = model.loss_config
    fuel_cfg = loss_cfg['fuel']
    source = str(fuel_cfg.get('source', 'vt_cpfm'))
    if source != FUEL_SOURCES[method]:
        raise ValueError(f'{method} requires fuel.source={FUEL_SOURCES[method]}, got {source}')
    if loss_cfg.get('training_scheme') != 'anchor_consistent':
        raise ValueError(f'{method} requires anchor_consistent training')
    if model.vehicle_model.kind != 'koopman_k2':
        raise ValueError(f'{method} requires Koopman K2 execution')
    if bool(model.vehicle_model.fuel_enabled) != (method == 'K2_FUEL'):
        raise ValueError(f'{method} uses the wrong frozen K2 execution checkpoint')
    if not math.isclose(float(loss_cfg['trajectory']['weight']), 1.0, abs_tol=1e-8):
        raise ValueError(f'{method}: expected trajectory.weight=1.0')
    if not math.isclose(float(loss_cfg['ltr']['weight']), 0.0, abs_tol=1e-8):
        raise ValueError(f'{method}: expected ltr.weight=0')
    if not math.isclose(float(fuel_cfg.get('weight', 0.0)), 0.0, abs_tol=1e-8):
        raise ValueError(f'{method}: anchor_consistent uses relative_weight; fuel.weight must be zero')
    relative_weight = float(fuel_cfg.get('relative_weight', 0.0))
    if method == 'K2':
        if relative_weight != 0:
            raise ValueError('K2 baseline requires fuel.relative_weight=0')
    elif relative_weight <= 0:
        raise ValueError(f'{method} requires a positive fuel.relative_weight')
    scoring_weight = float(loss_cfg['candidate_scoring']['efficiency'].get('fuel_weight', 0.0))
    if scoring_weight != 0:
        raise ValueError(f'{method}: candidate-scoring fuel preference must be disabled')
    if source == 'vt_cpfm':
        used = FuelParameters(**fuel_cfg['parameters'])
        used.validate()
        for field, value in vars(params).items():
            if not math.isclose(float(getattr(used, field)), float(value), rel_tol=1e-7, abs_tol=1e-10):
                raise ValueError(f'{method} fuel calibration {field} differs from evaluation YAML')


def check_checkpoint_compatibility(reference, current, label):
    """Check shared planner settings and the intended frozen-K2 relationship."""
    for key in ('model_config', 'control_config', 'anchors_config',
                'shared_loss_signature', 'k2_structure_signature',
                'execution_kind', 'mode_selection'):
        if current[key] != reference[key]:
            raise ValueError(f'{label}: {key} differs from reference checkpoint')
    if current['execution_kind'] != 'koopman_k2':
        raise ValueError(f'{label}: fuel ablation requires Koopman K2 execution')
    method = label.split('@', 1)[0]
    if method in ('K2', 'K2_VT_CPFM') and current['k2_signature'] != reference['k2_signature']:
        raise ValueError(f'{label}: K2 and K2 + VT-CPFM must share the same frozen K2 checkpoint')
    if method == 'K2_FUEL' and not current['fuel_enabled']:
        raise ValueError('K2_FUEL must use a fuel-enabled K2 checkpoint')
    if current['mode_selection'] != 'candidate_score':
        raise ValueError(f'{label}: unsupported candidate selection policy')

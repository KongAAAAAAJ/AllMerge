"""Episode-level train/val splits and 10-Hz supervised 4-s windows.

This module does not import collect, TruckSim or the native DLL. It reads only
independently verified/accepted .npz artifacts. Splits happen BEFORE extracting
possibly overlapping windows to avoid temporal leakage.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset


class Episode:
    def __init__(self, path, states, controls, poses, time_s, info, ltr=None,
                 engine_rpm=None, throttle=None, engine_torque=None,
                 fuel_rate=None, fuel_mass=None, trailer_poses=None,
                 ltr_cab=None, ltr_trailer=None):
        self.path = Path(path)
        self.states = states
        self.controls = controls
        self.poses = poses
        self.time_s = time_s
        self.info = info
        self.ltr = np.asarray(ltr, dtype=np.float32) if ltr is not None else np.full(len(states), np.nan, dtype=np.float32)
        self.engine_rpm = None if engine_rpm is None else np.asarray(engine_rpm, dtype=np.float32)
        self.throttle = None if throttle is None else np.asarray(throttle, dtype=np.float32)
        self.engine_torque = None if engine_torque is None else np.asarray(engine_torque, dtype=np.float32)
        self.fuel_rate = None if fuel_rate is None else np.asarray(fuel_rate, dtype=np.float32)
        self.fuel_mass = None if fuel_mass is None else np.asarray(fuel_mass, dtype=np.float32)
        self.trailer_poses = None if trailer_poses is None else np.asarray(trailer_poses, dtype=np.float32)
        self.ltr_cab = None if ltr_cab is None else np.asarray(ltr_cab, dtype=np.float32)
        self.ltr_trailer = None if ltr_trailer is None else np.asarray(ltr_trailer, dtype=np.float32)

    @property
    def id(self):
        return self.path.stem


def discover_episodes(roots, project_root, require_accepted=True, expected_dt=0.1,
                      strict=False, require_fuel=False, state_dim=5):
    """Snapshot completed files; skip staging/incomplete/invalid artifacts."""
    paths = {}
    for root in roots:
        p = Path(root)
        if not p.is_absolute(): p = Path(project_root) / p
        if not p.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {p}")
        for file in p.rglob('*.npz'):
            paths[file] = p
    episodes = []
    skipped = []
    for file in sorted(paths):
        if any(part.startswith('.') or part.lower() == 'staging' for part in file.relative_to(paths[file]).parts):
            continue
        try:
            if require_accepted:
                marker = file.with_suffix('.accepted.json')
                if not marker.is_file():
                    continue  # still collecting, or earlier unaccepted data
                accepted = json.loads(marker.read_text(encoding='utf-8'))
                if accepted.get('data_verified') is not True or accepted.get('status') != 'ok':
                    raise ValueError('Accepted marker is not verified/ok')
            with np.load(file, allow_pickle=False) as npz:
                if not bool(npz['train_eligible'].item()):
                    continue
                states = np.asarray(npz['state10_si'], dtype=np.float32)
                controls = np.asarray(npz['u_ref10_si'], dtype=np.float32)
                poses = np.asarray(npz['pose10_si'], dtype=np.float32)
                ts = np.asarray(npz['t10_s'], dtype=np.float64)
                if 'ltr10' not in npz:
                    raise ValueError('Missing TruckSim LTR label ltr10; paper K0 requires LTR supervision')
                ltr = np.asarray(npz['ltr10'], dtype=np.float32)
                trailer_poses = (np.asarray(npz['trailer_pose10_si'], dtype=np.float32)
                                 if 'trailer_pose10_si' in npz else None)
                ltr_cab = np.asarray(npz['ltr_cab10'], dtype=np.float32) if 'ltr_cab10' in npz else None
                ltr_trailer = np.asarray(npz['ltr_trailer10'], dtype=np.float32) if 'ltr_trailer10' in npz else None
                info = {k: npz[k].item() for k in ('model_id','payload_kg','road_mu','vx_init_kmh') if k in npz}
                info['reference_point'] = str(npz['reference_point'].item()) if 'reference_point' in npz else None
                info['excitation_sha256'] = str(npz['excitation_sha256'].item()) if 'excitation_sha256' in npz else None
                fuel_names = ('engine_rpm10', 'throttle10', 'engine_torque_nm10',
                              'fuel_rate_kgps10', 'fuel_mass_kg10')
                has_fuel = all(name in npz for name in fuel_names)
                if require_fuel and not has_fuel:
                    raise ValueError('Fuel-enabled K2 requires TruckSim fuel labels')
                if has_fuel:
                    engine_rpm = np.asarray(npz['engine_rpm10'], dtype=np.float32)
                    throttle = np.asarray(npz['throttle10'], dtype=np.float32)
                    engine_torque = np.asarray(npz['engine_torque_nm10'], dtype=np.float32)
                    fuel_rate = np.asarray(npz['fuel_rate_kgps10'], dtype=np.float32)
                    fuel_mass = np.asarray(npz['fuel_mass_kg10'], dtype=np.float32)
                else:
                    engine_rpm = throttle = engine_torque = fuel_rate = fuel_mass = None
            if states.ndim != 2 or states.shape != (len(ts),int(state_dim)):
                raise ValueError(f'state shape; expected [T,{int(state_dim)}]')
            if poses.shape != (len(ts),3): raise ValueError('pose shape')
            if int(state_dim) == 11 and trailer_poses is None:
                raise ValueError('K2-CabTrailer requires trailer_pose10_si')
            if trailer_poses is not None and (trailer_poses.shape != (len(ts),3) or not np.isfinite(trailer_poses).all()):
                raise ValueError('trailer pose shape/content')
            if int(state_dim) == 11 and info['reference_point'] != 'trucksim_sprung_mass_origin':
                raise ValueError('K2-CabTrailer data must use trucksim_sprung_mass_origin')
            if ltr_cab is not None and ltr_cab.shape != (len(ts),): raise ValueError('Cab LTR shape')
            if ltr_trailer is not None and ltr_trailer.shape != (len(ts),): raise ValueError('Trailer LTR shape')
            if ltr.shape != (len(ts),): raise ValueError('ltr shape')
            if not np.isfinite(ltr).any(): raise ValueError('No valid LTR samples for supervised K0')
            if controls.shape != (len(ts)-1,2): raise ValueError('control alignment')
            if engine_rpm is not None:
                if (engine_rpm.shape != (len(ts),) or
                        any(x.shape != (len(ts)-1,) for x in
                            (throttle, engine_torque, fuel_rate, fuel_mass))):
                    raise ValueError('fuel-label alignment')
                if not all(np.isfinite(x).all() for x in
                           (engine_rpm, throttle, engine_torque, fuel_rate, fuel_mass)):
                    raise ValueError('nonfinite fuel labels')
            if len(ts) < 2 or not np.allclose(np.diff(ts), expected_dt, rtol=0, atol=1e-5):
                raise ValueError('time alignment / dt mismatch')
            if not (np.isfinite(states).all() and np.isfinite(controls).all() and np.isfinite(poses).all()):
                raise ValueError('nonfinite states, controls, poses')
            episodes.append(Episode(file.resolve(), states, controls, poses, ts, info, ltr=ltr,
                                    engine_rpm=engine_rpm, throttle=throttle,
                                    engine_torque=engine_torque, fuel_rate=fuel_rate,
                                    fuel_mass=fuel_mass, trailer_poses=trailer_poses,
                                    ltr_cab=ltr_cab, ltr_trailer=ltr_trailer))
        except (OSError, KeyError, ValueError, RuntimeError, TypeError) as exc:
            skipped.append((str(file), str(exc)))
            if strict: raise ValueError(f"Rejected dataset {file}: {exc}") from exc
    if skipped:
        warnings.warn(f"Skipped {len(skipped)} corrupt/incomplete episode(s); first: {skipped[0]}")
    if not episodes:
        raise ValueError('No verified train-eligible episodes found. Check data.roots and accepted_only.')
    return episodes


def episode_split(episodes, val_fraction=.15, test_fraction=.10, seed=1234):
    if len(episodes) < 2:
        raise ValueError('Need at least TWO distinct accepted episodes to train/validate without leakage.')
    if not (0 < val_fraction < 1 and 0 <= test_fraction < 1 and val_fraction+test_fraction < 1):
        raise ValueError('Invalid train/validation/test ratios')
    order = np.random.default_rng(seed).permutation(len(episodes))
    n_val = max(1, int(round(len(order)*val_fraction)))
    n_test = int(round(len(order)*test_fraction)) if len(order) >= 3 else 0
    n_test = min(n_test, len(order)-n_val-1)
    n_val = min(n_val, len(order)-n_test-1)
    groups = {
        'train': [episodes[int(i)] for i in order[n_val+n_test:]],
        'val': [episodes[int(i)] for i in order[:n_val]],
        'test': [episodes[int(i)] for i in order[n_val:n_val+n_test]],
    }
    return groups


def compute_normalization(episodes):
    states = np.concatenate([ep.states for ep in episodes], axis=0).astype(np.float64)
    controls = np.concatenate([ep.controls for ep in episodes], axis=0).astype(np.float64)
    # Training data only. Fixed floor guards approximately constant channels.
    return {'state_mean': states.mean(axis=0).astype(np.float32).tolist(),
            'state_std': np.maximum(states.std(axis=0), 1e-4).astype(np.float32).tolist(),
            'control_mean': controls.mean(axis=0).astype(np.float32).tolist(),
            'control_std': np.maximum(controls.std(axis=0), 1e-4).astype(np.float32).tolist()}


class KoopmanWindowDataset(Dataset):
    def __init__(self, episodes, history_steps=5, horizon_steps=40, warmup_s=1.0,
                 window_stride=1, dt=0.1, include_fuel=False):
        self.episodes = list(episodes)
        self.history_steps = int(history_steps)
        self.horizon_steps = int(horizon_steps)
        self.include_fuel = bool(include_fuel)
        fuel_fields = ('engine_rpm', 'throttle', 'engine_torque', 'fuel_rate', 'fuel_mass')
        if self.include_fuel and any(
                any(getattr(ep, field) is None for field in fuel_fields)
                for ep in self.episodes):
            raise ValueError('Fuel-enabled K2 dataset contains episodes without fuel labels')
        if self.history_steps < 1 or self.horizon_steps < 1 or window_stride < 1:
            raise ValueError('Invalid history_steps, horizon_steps or window_stride')
        self.keys = []
        for ei, ep in enumerate(self.episodes):
            start = max(self.history_steps-1, int(math.ceil(warmup_s / dt - 1e-8)))
            latest = len(ep.states) - 1 - self.horizon_steps
            for s in range(start, latest+1, window_stride):
                self.keys.append((ei,s))

    def __len__(self): return len(self.keys)

    def __getitem__(self, i):
        ei, k = self.keys[i]
        ep = self.episodes[ei]
        h, t = self.history_steps, self.horizon_steps
        return {
            'state_hist': torch.from_numpy(ep.states[k-h+1:k+1].copy()),
            'control_hist': torch.from_numpy(ep.controls[k-h+1:k].copy()),
            'future_controls': torch.from_numpy(ep.controls[k:k+t].copy()),
            'target_states': torch.from_numpy(ep.states[k:k+t+1].copy()),
            'target_poses': torch.from_numpy(ep.poses[k:k+t+1].copy()),
            'conditions': torch.tensor([float(ep.info['payload_kg']), float(ep.info['road_mu'])], dtype=torch.float32),
            'target_ltr': torch.from_numpy(np.nan_to_num(ep.ltr[k:k+t+1], nan=0.0, posinf=0.0, neginf=0.0).copy()),
            'ltr_valid': torch.from_numpy(np.isfinite(ep.ltr[k:k+t+1]).copy()),
            **({'target_trailer_poses': torch.from_numpy(ep.trailer_poses[k:k+t+1].copy())}
               if ep.trailer_poses is not None else {}),
            **({'target_ltr_cab': torch.from_numpy(ep.ltr_cab[k:k+t+1].copy()),
                'target_ltr_trailer': torch.from_numpy(ep.ltr_trailer[k:k+t+1].copy())}
               if ep.ltr_cab is not None and ep.ltr_trailer is not None else {}),
            **({
                'target_engine_rpm': torch.from_numpy(ep.engine_rpm[k:k+t+1].copy()),
                'target_throttle': torch.from_numpy(ep.throttle[k:k+t].copy()),
                'target_engine_torque_nm': torch.from_numpy(ep.engine_torque[k:k+t].copy()),
                'target_fuel_rate_kgps': torch.from_numpy(ep.fuel_rate[k:k+t].copy()),
                'target_fuel_mass_kg': torch.from_numpy(ep.fuel_mass[k:k+t].copy()),
            } if self.include_fuel else {}),
        }


def describe_splits(splits, history_steps, horizon_steps, warmup_s, window_stride, dt):
    result = {}
    for name, episodes in splits.items():
        ds = KoopmanWindowDataset(episodes,history_steps,horizon_steps,warmup_s,window_stride,dt)
        result[name] = {'episodes': len(episodes), 'windows': len(ds),
                        'ids': [str(ep.path) for ep in episodes]}
    return result

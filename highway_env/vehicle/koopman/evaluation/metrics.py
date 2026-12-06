"""Episode-level Cab and Cab/Trailer Koopman evaluation metrics."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

PAPER_COLUMNS = ('ADE (m)', 'FDE (m)', 'Yaw Rate RMSE (rad/s)',
                 'Roll RMSE (deg)', 'LTR RMSE')
TRUCKDRIVE_COLUMNS = (
    'Trailer ADE (m)', 'Trailer FDE (m)',
    'Trailer Yaw Rate RMSE (rad/s)', 'Trailer Roll RMSE (deg)',
    'Trailer Roll Rate RMSE (rad/s)', 'Trailer Lateral Velocity RMSE (m/s)',
    'Articulation RMSE (deg)', 'Articulation Rate RMSE (rad/s)',
    'Trailer Yaw RMSE (deg)',
)
MODELS = ('EDMDc', 'Parametric EDMDc', 'K0', 'K1-P', 'K1-F', 'K2')


def get_errors(pred_states, true_states, pred_poses, true_poses,
               pred_ltr=None, true_ltr=None, ltr_valid=None,
               true_trailer_poses=None, pred_trailer_poses=None):
    """Return future-state errors in physical units, omitting the initial sample."""
    pred_states = np.asarray(pred_states)
    true_states = np.asarray(true_states)
    pred_poses = np.asarray(pred_poses)
    true_poses = np.asarray(true_poses)
    if (pred_states.shape != true_states.shape or pred_states.ndim != 3
            or pred_states.shape[-1] not in (5, 11)
            or pred_poses.shape != true_poses.shape
            or pred_poses.shape != (pred_states.shape[0], pred_states.shape[1], 3)):
        raise ValueError('Prediction/target shapes must be [B,T,5|11] and [B,T,3]')
    if not all(np.isfinite(value).all() for value in
               (pred_states, true_states, pred_poses, true_poses)):
        raise ValueError('Nonfinite prediction or ground truth')

    position_error = np.linalg.norm(pred_poses[..., :2] - true_poses[..., :2], axis=-1)
    result = {
        'position_error': position_error,
        'yaw_sq': (pred_states[:, 1:, 2] - true_states[:, 1:, 2]) ** 2,
        'roll_sq': np.rad2deg(pred_states[:, 1:, 3] - true_states[:, 1:, 3]) ** 2,
    }

    if pred_states.shape[-1] == 11:
        if true_trailer_poses is None or pred_trailer_poses is None:
            raise ValueError('K2-CabTrailer evaluation requires predicted and true Trailer poses')
        true_trailer_poses = np.asarray(true_trailer_poses)
        pred_trailer_poses = np.asarray(pred_trailer_poses)
        if true_trailer_poses.shape != pred_poses.shape or pred_trailer_poses.shape != pred_poses.shape:
            raise ValueError('Cab/Trailer pose shapes must match [B,T,3]')
        if not np.isfinite(true_trailer_poses).all() or not np.isfinite(pred_trailer_poses).all():
            raise ValueError('Nonfinite Trailer pose prediction or ground truth')
        trailer_position_error = np.linalg.norm(
            pred_trailer_poses[..., :2] - true_trailer_poses[..., :2], axis=-1)
        trailer_yaw_error = np.arctan2(
            np.sin(pred_trailer_poses[:, 1:, 2] - true_trailer_poses[:, 1:, 2]),
            np.cos(pred_trailer_poses[:, 1:, 2] - true_trailer_poses[:, 1:, 2]))
        articulation_error = np.arctan2(
            np.sin(pred_states[:, 1:, 10] - true_states[:, 1:, 10]),
            np.cos(pred_states[:, 1:, 10] - true_states[:, 1:, 10]))
        pred_articulation_rate = pred_states[:, 1:, 2] - pred_states[:, 1:, 7]
        true_articulation_rate = true_states[:, 1:, 2] - true_states[:, 1:, 7]
        result.update({
            'trailer_position_error': trailer_position_error,
            'trailer_yaw_sq': np.rad2deg(trailer_yaw_error) ** 2,
            'trailer_yaw_rate_sq': (pred_states[:, 1:, 7] - true_states[:, 1:, 7]) ** 2,
            'trailer_roll_sq': np.rad2deg(pred_states[:, 1:, 8] - true_states[:, 1:, 8]) ** 2,
            'trailer_roll_rate_sq': (pred_states[:, 1:, 9] - true_states[:, 1:, 9]) ** 2,
            'trailer_lateral_velocity_sq': (pred_states[:, 1:, 6] - true_states[:, 1:, 6]) ** 2,
            'articulation_sq': np.rad2deg(articulation_error) ** 2,
            'articulation_rate_sq': (pred_articulation_rate - true_articulation_rate) ** 2,
        })

    if true_ltr is None:
        raise ValueError('No LTR labels')
    pred_ltr = np.asarray(pred_ltr)
    true_ltr = np.asarray(true_ltr)
    if pred_ltr.shape != position_error.shape or true_ltr.shape != position_error.shape:
        raise ValueError('LTR shape mismatch')
    mask = np.asarray(ltr_valid, dtype=bool) if ltr_valid is not None else np.isfinite(true_ltr)
    if mask.shape != position_error.shape:
        raise ValueError('LTR validity mask shape mismatch')
    mask = mask[:, 1:] & np.isfinite(pred_ltr[:, 1:]) & np.isfinite(true_ltr[:, 1:])
    result['ltr_sq'] = (pred_ltr[:, 1:] - true_ltr[:, 1:]) ** 2
    result['ltr_valid'] = mask
    return result


def summarize_episode_errors(errors, episode_id):
    pe = errors['position_error']
    out = {
        'episode_id': str(episode_id), 'windows': int(pe.shape[0]),
        'ADE (m)': float(pe[:, 1:].mean()),
        'FDE (m)': float(pe[:, -1].mean()),
        'Yaw Rate RMSE (rad/s)': float(np.sqrt(errors['yaw_sq'].mean())),
        'Roll RMSE (deg)': float(np.sqrt(errors['roll_sq'].mean())),
        'LTR RMSE': None,
        'curve': pe.mean(axis=0).tolist(),
    }
    if np.any(errors['ltr_valid']):
        out['LTR RMSE'] = float(np.sqrt(errors['ltr_sq'][errors['ltr_valid']].mean()))
    if 'trailer_position_error' in errors:
        trailer = errors['trailer_position_error']
        out.update({
            'Trailer ADE (m)': float(trailer[:, 1:].mean()),
            'Trailer FDE (m)': float(trailer[:, -1].mean()),
            'Trailer Yaw Rate RMSE (rad/s)': float(np.sqrt(errors['trailer_yaw_rate_sq'].mean())),
            'Trailer Roll RMSE (deg)': float(np.sqrt(errors['trailer_roll_sq'].mean())),
            'Trailer Roll Rate RMSE (rad/s)': float(np.sqrt(errors['trailer_roll_rate_sq'].mean())),
            'Trailer Lateral Velocity RMSE (m/s)': float(np.sqrt(errors['trailer_lateral_velocity_sq'].mean())),
            'Articulation RMSE (deg)': float(np.sqrt(errors['articulation_sq'].mean())),
            'Articulation Rate RMSE (rad/s)': float(np.sqrt(errors['articulation_rate_sq'].mean())),
            'Trailer Yaw RMSE (deg)': float(np.sqrt(errors['trailer_yaw_sq'].mean())),
        })
    return out


def summarize_all(episodes):
    if not episodes:
        raise ValueError('No tested episodes')
    table = {}
    for key in PAPER_COLUMNS + TRUCKDRIVE_COLUMNS:
        values = [episode[key] for episode in episodes if key in episode and episode[key] is not None]
        if values:
            table[key] = float(np.mean(values)) if len(values) == len(episodes) else None
    curves = np.asarray([episode['curve'] for episode in episodes], dtype=np.float64)
    return table, curves.mean(axis=0)


def save_table_row(path, model, table):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [key for key in PAPER_COLUMNS + TRUCKDRIVE_COLUMNS if key in table]
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Model', *columns])
        writer.writerow([model, *['' if table[key] is None else f'{table[key]:.9g}' for key in columns]])


def save_episodes(path, episodes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ['episode_id', 'windows'] + [key for key in PAPER_COLUMNS + TRUCKDRIVE_COLUMNS
                                        if any(key in episode for episode in episodes)]
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({key: episode.get(key) for key in keys} for episode in episodes)


def save_position_curve(path, curve, dt):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'position_error_m'])
        writer.writerows((i * dt, float(value)) for i, value in enumerate(curve))


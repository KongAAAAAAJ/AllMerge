"""TruckSim consistency metrics, evaluated on native TruckDrive 5 Hz observations."""
from __future__ import annotations
import numpy as np


def _summary(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return {'mean': float(np.mean(x)), 'median': float(np.median(x)),
            'p95': float(np.quantile(x, .95)), 'max': float(np.max(x))}


def _pose_errors(gt, sim):
    gt, sim = np.asarray(gt, dtype=np.float64), np.asarray(sim, dtype=np.float64)
    if gt.shape != sim.shape or gt.ndim != 2 or gt.shape[1] != 3:
        raise ValueError('Ground-truth and simulated poses must share shape [T, 3]')
    position = np.linalg.norm(sim[:, :2] - gt[:, :2], axis=1)
    heading = (sim[:, 2] - gt[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return position, np.rad2deg(heading)


def compute_metrics(payload: dict, simulation: dict, *, reference_offsets_verified: bool):
    cab_pos, cab_heading = _pose_errors(payload['cab_gt_local'], simulation['cab_pose_local'])
    trailer_pos, trailer_heading = _pose_errors(payload['trailer_gt_local'], simulation['trailer_pose_local'])
    native = np.asarray(payload.get('native_observation_mask', np.ones(len(cab_pos), bool)), dtype=bool)
    if native.shape != cab_pos.shape or not native[0] or int(native[1:].sum()) < 1:
        raise ValueError('native observation mask must align with the 41-state trajectory and include current state')
    future_native = native.copy(); future_native[0] = False
    obs_idx = np.flatnonzero(native)
    last_obs = int(obs_idx[-1])

    speed_error = np.asarray(simulation['cab_vx_mps']) - np.asarray(payload['speed_gt_mps'])
    articulation_error = (
        np.asarray(simulation['articulation_rad']) - np.asarray(payload['articulation_gt_rad']) + np.pi
    ) % (2 * np.pi) - np.pi

    # Estimate lateral velocity only between native observation instants. This
    # avoids treating linearly interpolated 10 Hz points as independent truth.
    gt_lateral_speed = np.full(len(cab_pos), np.nan, dtype=np.float64)
    gt_lateral_speed[0] = float(np.asarray(payload['initial_motion_body'])[1])
    gt = np.asarray(payload['cab_gt_local'], dtype=np.float64)
    for prev_i, cur_i in zip(obs_idx[:-1], obs_idx[1:]):
        dt = float((cur_i - prev_i) * .1)
        if dt <= 0:
            continue
        delta_xy = (gt[cur_i, :2] - gt[prev_i, :2]) / dt
        yaw_mid = gt[prev_i, 2] + .5 * ((gt[cur_i, 2] - gt[prev_i, 2] + np.pi) % (2*np.pi) - np.pi)
        gt_lateral_speed[cur_i] = float(delta_xy @ np.array([-np.sin(yaw_mid), np.cos(yaw_mid)]))
    lateral_speed_error = np.asarray(simulation['cab_vy_mps']) - gt_lateral_speed

    acceleration_error = np.asarray(simulation['cab_ax_mps2']) - np.r_[np.nan, np.asarray(payload['controls'])[:, 0]]
    steering_error = np.asarray(simulation['front_steer_rad']) - np.r_[np.nan, np.asarray(payload['controls'])[:, 1]]

    return {
        'frame_index': int(payload['frame_index']),
        'samples_simulated': int(len(cab_pos)),
        'samples_native_observed': int(native.sum()),
        'native_observation_rate': float(native.mean()),
        'horizon_s': float((len(cab_pos) - 1) * .1),
        'native_observed_horizon_s': float(last_obs * .1),
        'cab_ade_m': float(np.mean(cab_pos[future_native])),
        'cab_fde_m': float(cab_pos[last_obs]),
        'cab_position_error_m': _summary(cab_pos[future_native]),
        'cab_heading_error_deg': _summary(np.abs(cab_heading[future_native])),
        'trailer_ade_m': float(np.mean(trailer_pos[future_native])),
        'trailer_fde_m': float(trailer_pos[last_obs]),
        'trailer_position_error_m': _summary(trailer_pos[future_native]),
        'trailer_heading_error_deg': _summary(np.abs(trailer_heading[future_native])),
        'speed_error_mps': _summary(np.abs(speed_error[future_native])),
        'lateral_speed_error_mps': _summary(np.abs(lateral_speed_error[future_native])),
        'articulation_error_deg': _summary(np.abs(np.rad2deg(articulation_error[future_native]))),
        'acceleration_tracking_error_mps2': _summary(np.abs(acceleration_error[1:])),
        'steering_tracking_error_deg': _summary(np.abs(np.rad2deg(steering_error[1:]))),
        'reference_offsets_verified': bool(reference_offsets_verified),
        'interpretation': ('Reference-point offsets are verified.' if reference_offsets_verified else
            'Diagnostic only: Cab/Trailer exported-reference offsets are still provisional.'),
    }, {
        'native_observation_mask': native,
        'cab_position_error_m': cab_pos,
        'cab_heading_error_deg': cab_heading,
        'trailer_position_error_m': trailer_pos,
        'trailer_heading_error_deg': trailer_heading,
        'speed_error_mps': speed_error,
        'lateral_speed_error_mps': lateral_speed_error,
        'articulation_error_rad': articulation_error,
        'acceleration_tracking_error_mps2': acceleration_error,
        'steering_tracking_error_rad': steering_error,
    }

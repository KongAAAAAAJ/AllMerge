"""Trajectory and control tracking metrics for one TruckDrive window."""
from __future__ import annotations

import numpy as np


def _summary(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
        "max": float(np.max(x)),
    }


def _pose_errors(gt, sim):
    gt, sim = np.asarray(gt, dtype=np.float64), np.asarray(sim, dtype=np.float64)
    if gt.shape != sim.shape or gt.ndim != 2 or gt.shape[1] != 3:
        raise ValueError("Ground-truth and simulated poses must share shape [T, 3]")
    position = np.linalg.norm(sim[:, :2] - gt[:, :2], axis=1)
    heading = (sim[:, 2] - gt[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return position, np.rad2deg(heading)


def compute_metrics(payload: dict, simulation: dict, *, reference_offsets_verified: bool):
    cab_pos, cab_heading = _pose_errors(payload["cab_gt_local"], simulation["cab_pose_local"])
    trailer_pos, trailer_heading = _pose_errors(payload["trailer_gt_local"], simulation["trailer_pose_local"])
    speed_error = np.asarray(simulation["cab_vx_mps"]) - np.asarray(payload["speed_gt_mps"])
    dt = 0.1
    delta_xy = np.diff(np.asarray(payload["cab_gt_local"])[:, :2], axis=0) / dt
    yaw = np.asarray(payload["cab_gt_local"])[:, 2]
    yaw_mid = yaw[:-1] + 0.5 * ((yaw[1:] - yaw[:-1] + np.pi) % (2 * np.pi) - np.pi)
    gt_lateral_speed = np.r_[
        float(np.asarray(payload["initial_motion_body"])[1]),
        np.sum(delta_xy * np.column_stack((-np.sin(yaw_mid), np.cos(yaw_mid))), axis=1),
    ]
    lateral_speed_error = np.asarray(simulation["cab_vy_mps"]) - gt_lateral_speed
    articulation_error = (
        np.asarray(simulation["articulation_rad"]) - np.asarray(payload["articulation_gt_rad"])
        + np.pi
    ) % (2 * np.pi) - np.pi
    acceleration_error = np.asarray(simulation["cab_ax_mps2"]) - np.r_[
        np.nan, np.asarray(payload["controls"])[:, 0]
    ]
    steering_error = np.asarray(simulation["front_steer_rad"]) - np.r_[
        np.nan, np.asarray(payload["controls"])[:, 1]
    ]
    return {
        "frame_index": int(payload["frame_index"]),
        "samples": int(len(cab_pos)),
        "horizon_s": float((len(cab_pos) - 1) * 0.1),
        "cab_ade_m": float(np.mean(cab_pos[1:])),
        "cab_fde_m": float(cab_pos[-1]),
        "cab_position_error_m": _summary(cab_pos[1:]),
        "cab_heading_error_deg": _summary(np.abs(cab_heading[1:])),
        "trailer_ade_m": float(np.mean(trailer_pos[1:])),
        "trailer_fde_m": float(trailer_pos[-1]),
        "trailer_position_error_m": _summary(trailer_pos[1:]),
        "trailer_heading_error_deg": _summary(np.abs(trailer_heading[1:])),
        "speed_error_mps": _summary(np.abs(speed_error[1:])),
        "lateral_speed_error_mps": _summary(np.abs(lateral_speed_error[1:])),
        "articulation_error_deg": _summary(np.abs(np.rad2deg(articulation_error[1:]))),
        "acceleration_tracking_error_mps2": _summary(np.abs(acceleration_error[1:])),
        "steering_tracking_error_deg": _summary(np.abs(np.rad2deg(steering_error[1:]))),
        "reference_offsets_verified": bool(reference_offsets_verified),
        "interpretation": (
            "Reference-point offsets are verified."
            if reference_offsets_verified else
            "Diagnostic only: Cab/Trailer exported-reference offsets are still provisional."
        ),
    }, {
        "cab_position_error_m": cab_pos,
        "cab_heading_error_deg": cab_heading,
        "trailer_position_error_m": trailer_pos,
        "trailer_heading_error_deg": trailer_heading,
        "speed_error_mps": speed_error,
        "lateral_speed_error_mps": lateral_speed_error,
        "articulation_error_rad": articulation_error,
        "acceleration_tracking_error_mps2": acceleration_error,
        "steering_tracking_error_rad": steering_error,
    }

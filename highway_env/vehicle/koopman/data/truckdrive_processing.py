"""SI conversion and labels for the TruckDrive 3-in/37-out Cab/Trailer model."""
from __future__ import annotations

import numpy as np

from highway_env.vehicle.koopman.data.processing import G0, resample

SIGNALS = (
    "Ax", "Ay", "Vx", "Vy", "Xo", "Yo", "Roll", "AVx", "Pitch", "AVy",
    "Yaw", "AVz", "AV_Eng", "Steer_L1", "Steer_R1",
    "Fz_L1", "Fz_L2", "Fz_R1", "Fz_R2", "Fz_L3", "Fz_R3",
    "Fz_L4", "Fz_R4", "Fz_L5", "Fz_R5",
    "Ax_2", "Ay_2", "Vx_2", "Vy_2", "Xo_2", "Yo_2", "Roll_2",
    "AVx_2", "Pitch_2", "AVy_2", "Yaw_2", "AVz_2",
)

LEFT_FZ = (15, 16, 19, 21, 23)
RIGHT_FZ = (17, 18, 20, 22, 24)


def _raw_matrix(raw):
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 37:
        raise ValueError(f"Expected TruckDrive Export array [T,37], received {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("TruckDrive Export array contains non-finite values")
    return values


def _euler_rates(roll, pitch, p, q, r):
    cosine = np.cos(pitch)
    if np.any(np.abs(cosine) < 1e-3):
        raise ValueError("Cab/Trailer Euler conversion is near the pitch singularity")
    roll_rate = p + (q * np.sin(roll) + r * np.cos(roll)) * np.tan(pitch)
    yaw_rate = (q * np.sin(roll) + r * np.cos(roll)) / cosine
    return roll_rate, yaw_rate


def _ltr(raw, left_indices, right_indices, sign):
    left = raw[:, left_indices] * sign
    right = raw[:, right_indices] * sign
    left_sum = left.sum(axis=1)
    right_sum = right.sum(axis=1)
    total = left_sum + right_sum
    valid = (left >= 0).all(axis=1) & (right >= 0).all(axis=1) & (total > 1e-6)
    result = np.full(len(raw), np.nan, dtype=np.float64)
    result[valid] = (right_sum[valid] - left_sum[valid]) / total[valid]
    return result


def to_si(raw, times, wheel_load_sign=1.0):
    """Convert the 37 TruckSim exports to an 11D Cab/Trailer SI state.

    Dynamic states and poses use each body's TruckSim sprung-mass reference
    origin (Xo/Yo and Xo_2/Yo_2). No unverified P1 bounding-box offset is used.
    """
    raw = _raw_matrix(raw)
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (len(raw),) or np.any(np.diff(times) <= 0):
        raise ValueError("TruckDrive sample times must be strictly increasing and match raw exports")
    if float(wheel_load_sign) not in (-1.0, 1.0):
        raise ValueError("wheel_load_sign must be +1 or -1")

    cab_roll, cab_pitch = np.deg2rad(raw[:, 6]), np.deg2rad(raw[:, 8])
    cab_p, cab_q, cab_r = np.deg2rad(raw[:, 7]), np.deg2rad(raw[:, 9]), np.deg2rad(raw[:, 11])
    cab_roll_rate, cab_yaw_rate = _euler_rates(cab_roll, cab_pitch, cab_p, cab_q, cab_r)

    trailer_roll, trailer_pitch = np.deg2rad(raw[:, 31]), np.deg2rad(raw[:, 33])
    trailer_p, trailer_q, trailer_r = (
        np.deg2rad(raw[:, 32]), np.deg2rad(raw[:, 34]), np.deg2rad(raw[:, 36]))
    trailer_roll_rate, trailer_yaw_rate = _euler_rates(
        trailer_roll, trailer_pitch, trailer_p, trailer_q, trailer_r)

    cab_yaw = np.unwrap(np.deg2rad(raw[:, 10]))
    trailer_yaw = np.unwrap(np.deg2rad(raw[:, 35]))
    articulation = np.unwrap(cab_yaw - trailer_yaw)

    state = np.column_stack((
        raw[:, 2] / 3.6, raw[:, 3] / 3.6, cab_yaw_rate, cab_roll, cab_roll_rate,
        raw[:, 27] / 3.6, raw[:, 28] / 3.6, trailer_yaw_rate,
        trailer_roll, trailer_roll_rate, articulation,
    ))
    cab_pose = np.column_stack((raw[:, 4], raw[:, 5], cab_yaw))
    trailer_pose = np.column_stack((raw[:, 29], raw[:, 30], trailer_yaw))

    ltr_cab = _ltr(raw, (15, 16), (17, 18), float(wheel_load_sign))
    ltr_trailer = _ltr(raw, (19, 21, 23), (20, 22, 24), float(wheel_load_sign))
    ltr_combination = _ltr(raw, LEFT_FZ, RIGHT_FZ, float(wheel_load_sign))
    extra = {
        "ax_mps2": raw[:, 0] * G0,
        "ay_mps2": raw[:, 1] * G0,
        "cab_pitch_rad": cab_pitch,
        "cab_body_p_radps": cab_p,
        "cab_body_q_radps": cab_q,
        "cab_body_r_radps": cab_r,
        "cab_yaw_rate_euler_radps": cab_yaw_rate,
        "trailer_ax_mps2": raw[:, 25] * G0,
        "trailer_ay_mps2": raw[:, 26] * G0,
        "trailer_pitch_rad": trailer_pitch,
        "trailer_body_p_radps": trailer_p,
        "trailer_body_q_radps": trailer_q,
        "trailer_body_r_radps": trailer_r,
        "trailer_yaw_rate_euler_radps": trailer_yaw_rate,
        "articulation_rate_radps": cab_yaw_rate - trailer_yaw_rate,
        "engine_rpm": raw[:, 12],
        "delta_front_rad": np.deg2rad(0.5 * (raw[:, 13] + raw[:, 14])),
        "wheel_fz_n": raw[:, 15:25].copy(),
    }
    return state, cab_pose, trailer_pose, ltr_combination, ltr_cab, ltr_trailer, extra

def _interp_finite(times, values, target_times):
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    return np.interp(target_times, np.asarray(times)[valid], values[valid],
                     left=np.nan, right=np.nan) if valid.any() else np.full(len(target_times), np.nan)


def resample_truckdrive(times, state, cab_pose, trailer_pose, ltr, ltr_cab,
                        ltr_trailer, u_native, u_reference, target_dt):
    result = resample(times, state, cab_pose, np.nan_to_num(ltr, nan=0.0),
                      u_native, u_reference, dt=target_dt)
    target_times = result["t10_s"]
    result["ltr10"] = _interp_finite(times, ltr, target_times)
    result["trailer_pose10_si"] = np.column_stack([
        np.interp(target_times, times, trailer_pose[:, i]) for i in range(3)
    ])
    result["ltr_cab10"] = _interp_finite(times, ltr_cab, target_times)
    result["ltr_trailer10"] = _interp_finite(times, ltr_trailer, target_times)
    result["articulation10_rad"] = result["state10_si"][:, 10]
    result["articulation_rate10_radps"] = (
        result["state10_si"][:, 2] - result["state10_si"][:, 7])
    return result


def audit_npz(path):
    with np.load(path, allow_pickle=False) as data:
        times = data["t10_s"]
        count = len(times)
        state = data["state10_si"]
        cab_pose = data["pose10_si"]
        trailer_pose = data["trailer_pose10_si"]
        native = data["u_native10"]
        reference = data["u_ref10_si"]
        ltr = data["ltr10"]
        issues = []
        if state.shape != (count, 11): issues.append("state10_si must be [T,11]")
        if cab_pose.shape != (count, 3): issues.append("pose10_si must be [T,3]")
        if trailer_pose.shape != (count, 3): issues.append("trailer_pose10_si must be [T,3]")
        if "reference_point" not in data or str(data["reference_point"].item()) != "trucksim_sprung_mass_origin": issues.append("reference_point must be trucksim_sprung_mass_origin")
        if native.shape != (count - 1, 3): issues.append("u_native10 alignment")
        if reference.shape != (count - 1, 2): issues.append("u_ref10_si alignment")
        for name in ("ltr10", "ltr_cab10", "ltr_trailer10"):
            if data[name].shape != (count,): issues.append(f"{name} shape")
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0): issues.append("time sequence")
        if not all(np.isfinite(values).all() for values in
                   (state, cab_pose, trailer_pose, native, reference)):
            issues.append("non-finite state, pose or control")
        if not np.isfinite(ltr).any(): issues.append("no valid combination LTR labels")
        finite_ltr = ltr[np.isfinite(ltr)]
        if finite_ltr.size and np.any(np.abs(finite_ltr) > 1.0001): issues.append("combination LTR outside [-1,1]")
        if np.any(native[:, 0] < -1e-6) or np.any(native[:, 0] > 1.000001):
            issues.append("native throttle import outside [0,1]")
        fuel_names = ("engine_rpm10", "throttle10", "engine_torque_nm10",
                      "fuel_rate_kgps10", "fuel_mass_kg10", "throttle_raw01",
                      "engine_torque_nm_raw", "fuel_rate_kgps_raw", "fuel_mass_kg_raw")
        if not all(name in data for name in fuel_names):
            issues.append("incomplete fuel labels")
        else:
            expected = {
                "engine_rpm10": (count,), "throttle10": (count - 1,),
                "engine_torque_nm10": (count - 1,), "fuel_rate_kgps10": (count - 1,),
                "fuel_mass_kg10": (count - 1,),
                "throttle_raw01": (len(data["t_raw_s"]) - 1,),
                "engine_torque_nm_raw": (len(data["t_raw_s"]) - 1,),
                "fuel_rate_kgps_raw": (len(data["t_raw_s"]) - 1,),
                "fuel_mass_kg_raw": (len(data["t_raw_s"]) - 1,),
            }
            for name, shape in expected.items():
                if data[name].shape != shape: issues.append(f"{name} shape")
                elif not np.isfinite(data[name]).all(): issues.append(f"{name} non-finite")
            if np.any(data["throttle10"] < 0) or np.any(data["throttle10"] > 1):
                issues.append("throttle10 outside [0,1]")
            if np.any(data["fuel_rate_kgps10"] < 0) or np.any(data["fuel_mass_kg10"] < 0):
                issues.append("negative fuel labels")
            if count > 1:
                dt = float(np.median(np.diff(times)))
                if not np.allclose(data["fuel_mass_kg10"], data["fuel_rate_kgps10"] * dt,
                                   rtol=1e-4, atol=1e-8):
                    issues.append("fuel mass/rate interval consistency")
    return {"path": str(path), "valid": not issues, "issues": issues, "steps": count - 1}

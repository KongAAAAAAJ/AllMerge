"""TruckDrive actuator feedforward and feedback controller.

The feedforward map is populated by ``scripts/truckdrive_calibration/fit.py``.
It is specific to the selected TruckDrive TruckSim dataset and must not be
copied from the legacy 4.455-t vehicle model.
"""
from __future__ import annotations

import numpy as np


class _PID:
    def __init__(self, cfg: dict, dt: float, output_limit: float | None = None):
        self.kp = float(cfg["kp"])
        self.ki = float(cfg["ki"])
        self.kd = float(cfg["kd"])
        self.dt = float(dt)
        self.output_limit = None if output_limit is None else abs(float(output_limit))
        self.integral = 0.0
        self.previous_error = None

    def reset(self):
        self.integral = 0.0
        self.previous_error = None

    def update(self, reference: float, measured: float) -> float:
        error = float(reference - measured)
        derivative = 0.0 if self.previous_error is None else (error - self.previous_error) / self.dt
        candidate_integral = self.integral + error * self.dt
        raw = self.kp * error + self.ki * candidate_integral + self.kd * derivative
        output = raw
        if self.output_limit is not None:
            output = float(np.clip(raw, -self.output_limit, self.output_limit))
        # Conditional integration: do not wind farther into saturation.
        if self.output_limit is None or abs(raw) <= self.output_limit or error * raw < 0.0:
            self.integral = candidate_integral
        self.previous_error = error
        return float(output)


class TruckDriveActuatorController:
    REQUIRED_EXPORTS = (
        "cab_ax_g", "cab_vx_kmh", "cab_steer_left_deg", "cab_steer_right_deg",
    )

    def __init__(self, config: dict, *, dt: float = 0.1, allow_uncalibrated: bool = False):
        if not bool(config.get("calibrated", False)) and not allow_uncalibrated:
            raise ValueError(
                "TruckDrive actuator parameters are not closed-loop validated. "
                "Use allow_uncalibrated=True only for the calibration debug workflow."
            )
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("Actuator update interval must be positive")
        longitudinal = config["longitudinal"]
        lateral = config["lateral"]
        required = (
            longitudinal.get("kp"), longitudinal.get("ki"), longitudinal.get("kd"),
            longitudinal.get("throttle_pct_per_mps2"),
            longitudinal.get("brake_mpa_per_mps2"),
            lateral.get("kp"), lateral.get("ki"), lateral.get("kd"),
            lateral.get("steering_ratio"),
        )
        if any(value is None for value in required):
            raise ValueError("TruckDrive actuator YAML contains unfilled calibration values")
        numeric = np.asarray(required, dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise ValueError("TruckDrive actuator calibration values must be finite")
        if float(lateral["steering_ratio"]) <= 0.0:
            raise ValueError("Steering ratio must be positive")
        if float(longitudinal["throttle_pct_per_mps2"]) <= 0.0:
            raise ValueError("Throttle conversion gain must be positive")
        if float(longitudinal["brake_mpa_per_mps2"]) <= 0.0:
            raise ValueError("Brake conversion gain must be positive")

        self.longitudinal_pid = _PID(
            longitudinal, self.dt, longitudinal.get("pid_output_limit_mps2", 2.0)
        )
        self.lateral_pid = _PID(
            lateral, self.dt, lateral.get("pid_output_limit_rad", 0.08)
        )
        self.throttle_gain = float(longitudinal["throttle_pct_per_mps2"])
        self.brake_gain = float(longitudinal["brake_mpa_per_mps2"])
        self.accel_intercept = float(longitudinal.get("accel_intercept_mps2", 0.0))
        self.accel_speed_slope = float(
            longitudinal.get("accel_speed_slope_mps2_per_mps", 0.0)
        )
        self.reference_speed_mps = float(longitudinal.get("reference_speed_mps", 0.0))
        self.throttle_offset_pct = float(longitudinal.get("throttle_offset_pct", 0.0))
        self.brake_offset_mpa = float(longitudinal.get("brake_offset_mpa", 0.0))
        self.max_throttle_pct = float(longitudinal["max_throttle_pct"])
        self.max_brake_mpa = float(longitudinal["max_brake_mpa"])
        self.steering_ratio = float(lateral["steering_ratio"])
        self.steering_sign = float(lateral.get("steering_sign", 1.0))
        if self.steering_sign not in (-1.0, 1.0):
            raise ValueError("steering_sign must be +1 or -1")
        self.steering_zero_offset_deg = float(lateral.get("steering_zero_offset_deg", 0.0))
        self.max_steering_wheel_deg = float(lateral["max_steering_wheel_deg"])
        self.max_steering_rate_deg_s = float(lateral["max_steering_rate_deg_s"])
        if min(self.max_throttle_pct, self.max_brake_mpa,
               self.max_steering_wheel_deg, self.max_steering_rate_deg_s) <= 0.0:
            raise ValueError("Actuator amplitude and rate limits must be positive")
        self.previous_steering_command = None

    def reset(self):
        self.longitudinal_pid.reset()
        self.lateral_pid.reset()
        self.previous_steering_command = None

    def compute(self, reference_control, measured_exports: dict) -> dict[str, float]:
        ref = np.asarray(reference_control, dtype=np.float64)
        if ref.shape != (2,) or not np.isfinite(ref).all():
            raise ValueError("Reference control must be [acceleration_mps2, front_steer_rad]")
        missing = set(self.REQUIRED_EXPORTS) - set(measured_exports)
        if missing:
            raise ValueError(f"Actuator feedback exports are missing: {sorted(missing)}")

        ax_actual = float(measured_exports["cab_ax_g"]) * 9.80665
        vx_actual = float(measured_exports["cab_vx_kmh"]) / 3.6
        steering_actual_rad = np.deg2rad(
            0.5 * (float(measured_exports["cab_steer_left_deg"])
                   + float(measured_exports["cab_steer_right_deg"]))
        )
        if not np.isfinite([ax_actual, vx_actual, steering_actual_rad]).all():
            raise ValueError("TruckDrive actuator feedback is non-finite")

        ax_ref, delta_ref = float(ref[0]), float(ref[1])
        ax_command = ax_ref + self.longitudinal_pid.update(ax_ref, ax_actual)
        base_ax = self.accel_intercept + self.accel_speed_slope * (
            vx_actual - self.reference_speed_mps
        )
        if ax_command >= base_ax:
            throttle = (ax_command - base_ax) * self.throttle_gain + self.throttle_offset_pct
            throttle = float(np.clip(max(throttle, 0.0), 0.0, self.max_throttle_pct))
            brake = 0.0
        else:
            brake = (base_ax - ax_command) * self.brake_gain + self.brake_offset_mpa
            brake = float(np.clip(max(brake, 0.0), 0.0, self.max_brake_mpa))
            throttle = 0.0

        delta_command = delta_ref + self.lateral_pid.update(delta_ref, steering_actual_rad)
        road_wheel_deg = float(np.rad2deg(delta_command) - self.steering_zero_offset_deg)
        steering_wheel_deg = float(self.steering_sign * self.steering_ratio * road_wheel_deg)
        steering_wheel_deg = float(np.clip(
            steering_wheel_deg,
            -self.max_steering_wheel_deg,
            self.max_steering_wheel_deg,
        ))
        if self.previous_steering_command is not None:
            max_change = self.max_steering_rate_deg_s * self.dt
            steering_wheel_deg = float(np.clip(
                steering_wheel_deg,
                self.previous_steering_command - max_change,
                self.previous_steering_command + max_change,
            ))
        self.previous_steering_command = steering_wheel_deg
        return {
            "throttle_pct": throttle,
            "brake_mpa": brake,
            "steering_wheel_deg": steering_wheel_deg,
            "ax_command_mps2": float(ax_command),
            "ax_feedforward_bias_mps2": float(base_ax),
            "front_steer_command_rad": float(delta_command),
        }

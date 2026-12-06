"""TruckDrive-specific reference-control to native actuator conversion.

The controller is parameterized independently from the legacy 4.455-t truck
inverse-dynamics model.  Its gains and conversion scales must be calibrated for
the TruckDrive tractor-semitrailer before results are treated as physical.
"""
from __future__ import annotations

import numpy as np


class _PID:
    def __init__(self, cfg: dict, dt: float):
        self.kp = float(cfg["kp"])
        self.ki = float(cfg["ki"])
        self.kd = float(cfg["kd"])
        self.dt = float(dt)
        self.integral = 0.0
        self.previous_error = None

    def reset(self):
        self.integral = 0.0
        self.previous_error = None

    def update(self, reference: float, measured: float) -> float:
        error = float(reference - measured)
        derivative = 0.0 if self.previous_error is None else (error - self.previous_error) / self.dt
        self.integral += error * self.dt
        self.previous_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative


class TruckDriveActuatorController:
    REQUIRED_EXPORTS = (
        "cab_ax_g", "cab_steer_left_deg", "cab_steer_right_deg",
    )

    def __init__(self, config: dict, *, dt: float = 0.1):
        if not bool(config.get("calibrated", False)):
            raise ValueError(
                "TruckDrive actuator parameters are not calibrated. Set actuator.calibrated=true "
                "only after filling the TruckDrive-specific controller parameters."
            )
        self.dt = float(dt)
        longitudinal = config["longitudinal"]
        lateral = config["lateral"]
        required = (
            longitudinal["kp"], longitudinal["ki"], longitudinal["kd"],
            longitudinal["throttle_pct_per_mps2"], longitudinal["brake_mpa_per_mps2"],
            lateral["kp"], lateral["ki"], lateral["kd"], lateral["steering_ratio"],
        )
        if any(value is None for value in required):
            raise ValueError("TruckDrive actuator YAML contains unfilled calibration values")
        numeric = np.asarray(required, dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise ValueError("TruckDrive actuator calibration values must be finite")
        if self.dt <= 0.0:
            raise ValueError("Actuator update interval must be positive")
        if float(lateral["steering_ratio"]) <= 0.0:
            raise ValueError("Steering ratio must be positive")
        if float(longitudinal["throttle_pct_per_mps2"]) <= 0.0:
            raise ValueError("Throttle conversion gain must be positive")
        if float(longitudinal["brake_mpa_per_mps2"]) <= 0.0:
            raise ValueError("Brake conversion gain must be positive")

        self.longitudinal_pid = _PID(longitudinal, self.dt)
        self.lateral_pid = _PID(lateral, self.dt)
        self.throttle_gain = float(longitudinal["throttle_pct_per_mps2"])
        self.brake_gain = float(longitudinal["brake_mpa_per_mps2"])
        self.max_throttle_pct = float(longitudinal["max_throttle_pct"])
        self.max_brake_mpa = float(longitudinal["max_brake_mpa"])
        self.steering_ratio = float(lateral["steering_ratio"])
        self.max_steering_wheel_deg = float(lateral["max_steering_wheel_deg"])
        self.max_steering_rate_deg_s = float(lateral["max_steering_rate_deg_s"])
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
        steering_actual_rad = np.deg2rad(
            0.5 * (float(measured_exports["cab_steer_left_deg"])
                   + float(measured_exports["cab_steer_right_deg"]))
        )
        if not np.isfinite([ax_actual, steering_actual_rad]).all():
            raise ValueError("TruckDrive actuator feedback is non-finite")

        ax_ref, delta_ref = float(ref[0]), float(ref[1])
        ax_command = ax_ref + self.longitudinal_pid.update(ax_ref, ax_actual)
        throttle = float(np.clip(max(ax_command, 0.0) * self.throttle_gain,
                                 0.0, self.max_throttle_pct))
        brake = float(np.clip(max(-ax_command, 0.0) * self.brake_gain,
                              0.0, self.max_brake_mpa))

        delta_command = delta_ref + self.lateral_pid.update(delta_ref, steering_actual_rad)
        steering_wheel_deg = float(
            np.rad2deg(delta_command) * self.steering_ratio
        )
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
            "front_steer_command_rad": float(delta_command),
        }

"""TruckSim-map fuel and engine-torque label generation for Koopman collection."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np


class BilinearMap:
    """A two-dimensional map indexed by engine speed (rpm) and throttle [0, 1]."""

    def __init__(self, rpm_axis, throttle_axis, values, name="map"):
        self.rpm_axis = np.asarray(rpm_axis, dtype=np.float64)
        self.throttle_axis = np.asarray(throttle_axis, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        self.name = str(name)
        if (self.values.shape != (len(self.rpm_axis), len(self.throttle_axis)) or
                len(self.rpm_axis) < 2 or len(self.throttle_axis) < 2):
            raise ValueError(f"{self.name}: invalid map dimensions")
        if (not np.isfinite(self.rpm_axis).all() or
                not np.isfinite(self.throttle_axis).all() or
                not np.isfinite(self.values).all()):
            raise ValueError(f"{self.name}: map contains nonfinite values")
        if np.any(np.diff(self.rpm_axis) <= 0) or np.any(np.diff(self.throttle_axis) <= 0):
            raise ValueError(f"{self.name}: map axes must be strictly increasing")

    @classmethod
    def from_csv(cls, path, name=None):
        path = Path(path)
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            header = next(csv.reader(stream))
        throttle_axis = np.asarray([float(value) for value in header[1:]], dtype=np.float64)
        data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
        return cls(data[:, 0], throttle_axis, data[:, 1:],
                   name=name or path.stem)

    @classmethod
    def from_dict(cls, data, name="map"):
        return cls(data["rpm_axis"], data["throttle_axis"], data["values"], name=name)

    def as_dict(self):
        return {"rpm_axis": self.rpm_axis.tolist(),
                "throttle_axis": self.throttle_axis.tolist(),
                "values": self.values.tolist()}

    @property
    def sha256(self):
        canonical = np.concatenate((self.rpm_axis, self.throttle_axis,
                                    self.values.reshape(-1))).astype("<f8", copy=False)
        return hashlib.sha256(canonical.tobytes()).hexdigest()

    def evaluate(self, rpm, throttle):
        rpm, throttle = np.broadcast_arrays(
            np.asarray(rpm, dtype=np.float64),
            np.asarray(throttle, dtype=np.float64))
        r = np.clip(rpm, self.rpm_axis[0], self.rpm_axis[-1])
        a = np.clip(throttle, self.throttle_axis[0], self.throttle_axis[-1])
        i = np.clip(np.searchsorted(self.rpm_axis, r, side="right") - 1,
                    0, len(self.rpm_axis) - 2)
        j = np.clip(np.searchsorted(self.throttle_axis, a, side="right") - 1,
                    0, len(self.throttle_axis) - 2)
        r0, r1 = self.rpm_axis[i], self.rpm_axis[i + 1]
        a0, a1 = self.throttle_axis[j], self.throttle_axis[j + 1]
        wr = (r - r0) / (r1 - r0)
        wa = (a - a0) / (a1 - a0)
        v00 = self.values[i, j]
        v10 = self.values[i + 1, j]
        v01 = self.values[i, j + 1]
        v11 = self.values[i + 1, j + 1]
        return ((1.0 - wr) * (1.0 - wa) * v00 +
                wr * (1.0 - wa) * v10 +
                (1.0 - wr) * wa * v01 +
                wr * wa * v11)


def load_fuel_calibration(project_root, config, engine_torque_map_path, engine_map):
    """Load the TruckSim torque and fuel-rate maps once in the collection parent."""
    if config["fuel_rate_unit"] != "kg/s":
        raise ValueError("Fuel Rate Map output must be configured in kg/s")
    root = Path(project_root)
    fuel_path = Path(config["fuel_rate_map_path"])
    if not fuel_path.is_absolute():
        fuel_path = root / fuel_path
    torque_path = Path(engine_torque_map_path)
    if not torque_path.is_absolute():
        torque_path = root / torque_path
    fuel_map = BilinearMap.from_csv(fuel_path, "fuel_rate")
    torque_map = BilinearMap.from_csv(torque_path, "engine_torque")
    if (not np.allclose(torque_map.rpm_axis, engine_map[:, 0]) or
            not np.allclose(torque_map.values, engine_map[:, 1:])):
        raise ValueError("Reference controller engine map differs from the torque-label map")
    return torque_map, fuel_map


def interval_fuel_labels(times, engine_rpm, throttle_pct, torque_map, fuel_map,
                         fuel_rpm_max=2500.0):
    """Build interval-average torque/fuel labels using ZOH throttle and trapezoidal integration.

    ``throttle_pct[k]`` is applied over ``[times[k], times[k+1])``.
    Fuel rate is kg/s and interval fuel mass is kg.
    """
    times = np.asarray(times, dtype=np.float64)
    rpm = np.asarray(engine_rpm, dtype=np.float64)
    throttle = np.clip(np.asarray(throttle_pct, dtype=np.float64) / 100.0, 0.0, 1.0)
    if len(times) != len(rpm) or len(throttle) != len(times) - 1:
        raise ValueError("Fuel-label time, RPM and throttle arrays are not transition-aligned")
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError("Fuel-label timestamps must be strictly increasing")
    if not (np.isfinite(times).all() and np.isfinite(rpm).all() and
            np.isfinite(throttle).all()):
        raise ValueError("Fuel-label inputs contain nonfinite values")

    rpm_fuel = np.minimum(rpm, float(fuel_rpm_max))
    fuel_start = fuel_map.evaluate(rpm_fuel[:-1], throttle)
    fuel_end = fuel_map.evaluate(rpm_fuel[1:], throttle)
    fuel_rate = 0.5 * (fuel_start + fuel_end)
    fuel_mass = fuel_rate * dt

    torque_start = torque_map.evaluate(rpm[:-1], throttle)
    torque_end = torque_map.evaluate(rpm[1:], throttle)
    torque = 0.5 * (torque_start + torque_end)

    return {
        "throttle_raw01": throttle,
        "engine_torque_nm_raw": torque,
        "fuel_rate_kgps_raw": fuel_rate,
        "fuel_mass_kg_raw": fuel_mass,
    }

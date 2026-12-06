"""Named Import/Export mapping for the TruckDrive 3-in / 37-out model."""
from __future__ import annotations

import numpy as np


REQUIRED_IMPORTS = ("throttle_pct", "brake_mpa", "steering_wheel_deg")


class TruckDriveSignalAdapter:
    def __init__(self, io_config: dict, *, n_import: int = 3, n_export: int = 37):
        self.n_import = int(n_import)
        self.n_export = int(n_export)
        imports = io_config["imports"]
        self.import_indices = {str(k): int(v) for k, v in imports.items()}
        if set(self.import_indices) != set(REQUIRED_IMPORTS):
            raise ValueError(f"Import mapping must contain exactly {REQUIRED_IMPORTS}")
        if len(set(self.import_indices.values())) != len(REQUIRED_IMPORTS):
            raise ValueError("Import indices must be unique")
        if any(i < 0 or i >= self.n_import for i in self.import_indices.values()):
            raise ValueError("Import index is outside the configured Import dimension")

        self.export_indices = {}
        for name, index in io_config.get("exports", {}).items():
            if index is None:
                continue
            value = int(index)
            if value < 0 or value >= self.n_export:
                raise ValueError(f"Export index for {name} is outside [0, {self.n_export})")
            self.export_indices[str(name)] = value
        if len(set(self.export_indices.values())) != len(self.export_indices):
            raise ValueError("Mapped Export indices must be unique")

    def validate_exports(self, required_names) -> None:
        missing = sorted(set(required_names) - set(self.export_indices))
        if missing:
            raise ValueError(
                "TruckDrive Export mapping is incomplete. Assign the actual TruckSim "
                f"37-channel indices for: {', '.join(missing)}"
            )

    def pack_imports(self, command: dict) -> np.ndarray:
        values = {
            "throttle_pct": float(command["throttle_pct"]) / 100.0,
            "brake_mpa": float(command["brake_mpa"]),
            "steering_wheel_deg": float(command["steering_wheel_deg"]),
        }
        if not np.isfinite(list(values.values())).all():
            raise ValueError("TruckDrive actuator command contains non-finite values")
        result = np.zeros(self.n_import, dtype=np.float64)
        for name, value in values.items():
            result[self.import_indices[name]] = value
        return result

    def decode_exports(self, raw_exports) -> dict[str, float]:
        values = np.asarray(raw_exports, dtype=np.float64)
        if values.shape != (self.n_export,) or not np.isfinite(values).all():
            raise ValueError(f"Expected a finite raw Export vector of shape ({self.n_export},)")
        return {name: float(values[index]) for name, index in self.export_indices.items()}

    def export_vector(self, raw_exports, names) -> np.ndarray:
        decoded = self.decode_exports(raw_exports)
        self.validate_exports(names)
        return np.asarray([decoded[name] for name in names], dtype=np.float64)

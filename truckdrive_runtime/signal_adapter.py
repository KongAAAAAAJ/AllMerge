"""Explicit named Import/Export mapping for TruckDrive TruckSim datasets.

The VehicleSim VS API returns positional vectors, not semantic channel names.
Every Export alias therefore requires a user-verified zero-based index.  The
adapter intentionally preserves unmapped raw channels for audit and calibration.
"""
from __future__ import annotations

import numpy as np


REQUIRED_IMPORTS = ("throttle_pct", "brake_mpa", "steering_wheel_deg")


def _entry(value, *, default_scale=1.0, default_offset=0.0):
    if isinstance(value, dict):
        if "index" not in value:
            raise ValueError("I/O mapping object must contain an 'index'")
        return {
            "index": int(value["index"]),
            "scale": float(value.get("scale", default_scale)),
            "offset": float(value.get("offset", default_offset)),
        }
    return {"index": int(value), "scale": float(default_scale), "offset": float(default_offset)}


class TruckDriveSignalAdapter:
    """Convert named physical commands to native Imports and decode Exports."""

    def __init__(self, io_config: dict, *, n_import: int = 3, n_export: int = 37):
        self.n_import = int(n_import)
        self.n_export = int(n_export)
        if self.n_import < 1 or self.n_export < 1:
            raise ValueError("Import and Export dimensions must be positive")
        imports = io_config["imports"]
        if set(imports) != set(REQUIRED_IMPORTS):
            raise ValueError(f"Import mapping must contain exactly {REQUIRED_IMPORTS}")
        scales = io_config.get("import_scales", {})
        offsets = io_config.get("import_offsets", {})
        self.import_entries = {
            str(k): _entry(v, default_scale=scales.get(k, 1.0),
                           default_offset=offsets.get(k, 0.0))
            for k, v in imports.items()
        }
        self.import_indices = {k: v["index"] for k, v in self.import_entries.items()}
        if len(set(self.import_indices.values())) != len(REQUIRED_IMPORTS):
            raise ValueError("Import indices must be unique")
        if any(i < 0 or i >= self.n_import for i in self.import_indices.values()):
            raise ValueError("Import index is outside the active TruckSim Import dimension")
        for name, item in self.import_entries.items():
            if not np.isfinite([item["scale"], item["offset"]]).all() or item["scale"] == 0:
                raise ValueError(f"Invalid Import scale/offset for {name}")

        self.export_entries = {}
        for name, raw in io_config.get("exports", {}).items():
            if raw is None:
                continue
            item = _entry(raw)
            if item["index"] < 0 or item["index"] >= self.n_export:
                raise ValueError(
                    f"Export index for {name} is outside [0, {self.n_export})"
                )
            if not np.isfinite([item["scale"], item["offset"]]).all():
                raise ValueError(f"Invalid Export scale/offset for {name}")
            self.export_entries[str(name)] = item
        self.export_indices = {k: v["index"] for k, v in self.export_entries.items()}
        if len(set(self.export_indices.values())) != len(self.export_indices):
            raise ValueError("Mapped Export indices must be unique; use one canonical name per channel")

        self.import_limits = io_config.get("import_limits", {})

    def validate_exports(self, required_names) -> None:
        missing = sorted(set(required_names) - set(self.export_entries))
        if missing:
            raise ValueError(
                "TruckDrive Export mapping is incomplete. Run the raw I/O probe, verify the active "
                "TruckSim Export Variables list, and assign zero-based indices for: "
                + ", ".join(missing)
            )

    def pack_imports(self, command: dict) -> np.ndarray:
        values = {name: float(command[name]) for name in REQUIRED_IMPORTS}
        if not np.isfinite(list(values.values())).all():
            raise ValueError("TruckDrive actuator command contains non-finite values")
        result = np.zeros(self.n_import, dtype=np.float64)
        for name, value in values.items():
            limits = self.import_limits.get(name)
            if limits is not None:
                lo, hi = float(limits[0]), float(limits[1])
                if value < lo - 1e-9 or value > hi + 1e-9:
                    raise ValueError(f"{name}={value:g} outside configured physical limits [{lo}, {hi}]")
            item = self.import_entries[name]
            result[item["index"]] = value * item["scale"] + item["offset"]
        return result

    def decode_exports(self, raw_exports) -> dict[str, float]:
        values = np.asarray(raw_exports, dtype=np.float64)
        if values.shape != (self.n_export,) or not np.isfinite(values).all():
            raise ValueError(
                f"Expected a finite raw Export vector of shape ({self.n_export},), got {values.shape}"
            )
        return {
            name: float(values[item["index"]] * item["scale"] + item["offset"])
            for name, item in self.export_entries.items()
        }

    def raw_export_record(self, raw_exports) -> dict[str, float]:
        values = np.asarray(raw_exports, dtype=np.float64)
        if values.shape != (self.n_export,) or not np.isfinite(values).all():
            raise ValueError(f"Expected a finite raw Export vector of shape ({self.n_export},)")
        return {f"export_{i:02d}": float(v) for i, v in enumerate(values)}

    def export_vector(self, raw_exports, names) -> np.ndarray:
        decoded = self.decode_exports(raw_exports)
        self.validate_exports(names)
        return np.asarray([decoded[name] for name in names], dtype=np.float64)

"""Named Import/Export mapping for the TruckDrive 3-in / 37-out model.

Channel entries use one canonical schema:
    name:
      index: <zero-based TruckSim channel index>
      scale: <multiplicative conversion>
      offset: <additive conversion>

Import values are converted as ``native = command * scale + offset``.
Export values are converted as ``signal = native * scale + offset``.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


REQUIRED_IMPORTS = ("throttle_pct", "brake_mpa", "steering_wheel_deg")


class TruckDriveSignalAdapter:
    def __init__(self, io_config: dict, *, n_import: int = 3, n_export: int = 37):
        self.n_import = int(n_import)
        self.n_export = int(n_export)
        if self.n_import <= 0 or self.n_export <= 0:
            raise ValueError("TruckSim Import/Export dimensions must be positive")

        imports = io_config.get("imports")
        if not isinstance(imports, Mapping):
            raise ValueError("io.imports must be a mapping of signal names to channel specifications")
        if set(imports) != set(REQUIRED_IMPORTS):
            raise ValueError(f"Import mapping must contain exactly {REQUIRED_IMPORTS}")

        self.import_indices: dict[str, int] = {}
        self.import_scales: dict[str, float] = {}
        self.import_offsets: dict[str, float] = {}
        for name, spec in imports.items():
            index, scale, offset = self._parse_channel_spec(name, spec, self.n_import)
            self.import_indices[str(name)] = index
            self.import_scales[str(name)] = scale
            self.import_offsets[str(name)] = offset
        if len(set(self.import_indices.values())) != len(REQUIRED_IMPORTS):
            raise ValueError("Import indices must be unique")

        self.export_indices: dict[str, int] = {}
        self.export_scales: dict[str, float] = {}
        self.export_offsets: dict[str, float] = {}
        exports = io_config.get("exports", {})
        if not isinstance(exports, Mapping):
            raise ValueError("io.exports must be a mapping of signal names to channel specifications")
        for name, spec in exports.items():
            if spec is None:
                continue
            index, scale, offset = self._parse_channel_spec(name, spec, self.n_export)
            self.export_indices[str(name)] = index
            self.export_scales[str(name)] = scale
            self.export_offsets[str(name)] = offset
        if len(set(self.export_indices.values())) != len(self.export_indices):
            raise ValueError("Mapped Export indices must be unique")

        self.import_limits: dict[str, tuple[float, float]] = {}
        limits = io_config.get("import_limits", {}) or {}
        if not isinstance(limits, Mapping):
            raise ValueError("io.import_limits must be a mapping")
        for name, bounds in limits.items():
            if name not in self.import_indices:
                raise ValueError(f"Import limit specified for unknown signal: {name}")
            bound = np.asarray(bounds, dtype=np.float64)
            if bound.shape != (2,) or not np.isfinite(bound).all() or bound[0] > bound[1]:
                raise ValueError(f"Invalid Import limits for {name}: expected [minimum, maximum]")
            self.import_limits[str(name)] = (float(bound[0]), float(bound[1]))

    @staticmethod
    def _parse_channel_spec(name: str, spec, dimension: int) -> tuple[int, float, float]:
        if not isinstance(spec, Mapping):
            raise TypeError(
                f"I/O mapping for '{name}' must be a mapping with index, scale and offset"
            )
        if "index" not in spec:
            raise ValueError(f"I/O mapping for '{name}' is missing index")
        try:
            index = int(spec["index"])
            scale = float(spec.get("scale", 1.0))
            offset = float(spec.get("offset", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid I/O mapping values for '{name}': {exc}") from exc
        if index < 0 or index >= dimension:
            raise ValueError(f"I/O index for '{name}' is outside [0, {dimension})")
        if not np.isfinite([scale, offset]).all() or scale == 0.0:
            raise ValueError(f"I/O scale/offset for '{name}' must be finite and scale nonzero")
        return index, scale, offset

    def validate_exports(self, required_names) -> None:
        missing = sorted(set(required_names) - set(self.export_indices))
        if missing:
            raise ValueError(
                "TruckDrive Export mapping is incomplete. Assign the actual TruckSim "
                f"37-channel indices for: {', '.join(missing)}"
            )

    def pack_imports(self, command: dict) -> np.ndarray:
        values = {
            "throttle_pct": float(command["throttle_pct"]),
            "brake_mpa": float(command["brake_mpa"]),
            "steering_wheel_deg": float(command["steering_wheel_deg"]),
        }
        if not np.isfinite(list(values.values())).all():
            raise ValueError("TruckDrive actuator command contains non-finite values")
        result = np.zeros(self.n_import, dtype=np.float64)
        for name, value in values.items():
            if name in self.import_limits:
                lower, upper = self.import_limits[name]
                value = float(np.clip(value, lower, upper))
            result[self.import_indices[name]] = (
                value * self.import_scales[name] + self.import_offsets[name]
            )
        return result

    def decode_exports(self, raw_exports) -> dict[str, float]:
        values = np.asarray(raw_exports, dtype=np.float64)
        if values.shape != (self.n_export,) or not np.isfinite(values).all():
            raise ValueError(f"Expected a finite raw Export vector of shape ({self.n_export},)")
        return {
            name: float(values[index] * self.export_scales[name] + self.export_offsets[name])
            for name, index in self.export_indices.items()
        }

    def export_vector(self, raw_exports, names) -> np.ndarray:
        decoded = self.decode_exports(raw_exports)
        self.validate_exports(names)
        return np.asarray([decoded[name] for name in names], dtype=np.float64)

"""Load and validate the TruckDrive-specific TruckSim runtime configuration."""
from __future__ import annotations

from pathlib import Path

import yaml

from .actuator_controller import TruckDriveActuatorController
from .signal_adapter import TruckDriveSignalAdapter
from .state_adapter import TruckDriveStateAdapter


DIAGNOSTIC_REQUIRED_EXPORTS = (
    "cab_x_m", "cab_y_m", "cab_yaw_deg", "cab_vx_kmh", "cab_vy_kmh",
    "cab_ax_g", "cab_steer_left_deg", "cab_steer_right_deg",
    "trailer_x_m", "trailer_y_m", "trailer_yaw_deg",
)
CALIBRATION_REQUIRED_EXPORTS = (
    "cab_ax_g", "cab_vx_kmh", "cab_steer_left_deg", "cab_steer_right_deg",
)


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return config


def resolve_project_path(value: str, project_root: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return Path(project_root).resolve() / path


def load_vehicle_config(path: str | Path) -> dict:
    config = load_yaml(path)
    trucksim = config["trucksim"]
    n_import = trucksim.get("expected_n_import", 3)
    n_export = trucksim.get("expected_n_export", None)
    if n_import is not None and int(n_import) != 3:
        raise ValueError("TruckDrive runtime requires exactly 3 Import Variables")
    if n_export is not None and int(n_export) < 1:
        raise ValueError("expected_n_export must be positive or null for auto-detection")
    return config


def make_signal_adapter(config: dict, *, n_import=None, n_export=None):
    trucksim = config["trucksim"]
    ni = int(n_import if n_import is not None else trucksim.get("expected_n_import", 3))
    ne = n_export if n_export is not None else trucksim.get("expected_n_export", None)
    if ne is None:
        raise ValueError("Actual n_export is required to construct the Export adapter")
    return TruckDriveSignalAdapter(config["io"], n_import=ni, n_export=int(ne))


def validate_diagnostic_config(config: dict) -> list[str]:
    issues = []
    trucksim = config["trucksim"]
    n_import = int(trucksim.get("expected_n_import", 3))
    n_export = trucksim.get("expected_n_export")
    if n_export is None:
        issues.append("trucksim.expected_n_export is null; set it to the active dataset Export count after probing")
        return issues
    try:
        adapter = TruckDriveSignalAdapter(
            config["io"], n_import=n_import, n_export=int(n_export)
        )
        adapter.validate_exports(DIAGNOSTIC_REQUIRED_EXPORTS)
    except (KeyError, TypeError, ValueError) as exc:
        issues.append(f"TruckDrive I/O mapping: {exc}")

    actuator = config["actuator"]
    if not actuator.get("calibrated", False):
        issues.append("actuator.calibrated is false; finish open-loop fitting and closed-loop validation first")
    try:
        TruckDriveActuatorController(actuator, dt=float(actuator["update_dt_s"]))
    except (KeyError, TypeError, ValueError) as exc:
        issues.append(f"Actuator configuration: {exc}")

    try:
        state_adapter = TruckDriveStateAdapter(config)
        if not state_adapter.offsets_verified:
            issues.append("Cab/Trailer exported-reference offsets are provisional")
    except (KeyError, TypeError, ValueError) as exc:
        issues.append(f"Reference-point configuration: {exc}")
    return issues

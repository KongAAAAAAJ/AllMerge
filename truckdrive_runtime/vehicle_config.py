"""Load and validate the TruckDrive-only TruckSim runtime configuration."""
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
    if int(trucksim["expected_n_import"]) != 3:
        raise ValueError("TruckDrive runtime requires exactly 3 Import Variables")
    if int(trucksim["expected_n_export"]) != 37:
        raise ValueError("TruckDrive runtime requires exactly 37 Export Variables")
    return config


def validate_diagnostic_config(config: dict) -> list[str]:
    """Validate runtime wiring and numeric parameters, not calibration status.

    The actuator calibration has already been completed and its values are
    stored in the runtime YAML.  No `calibrated` flag or closed-loop approval
    switch is consulted here.  Provisional Cab/Trailer reference offsets are
    recorded in metrics metadata and do not prevent response-level execution.
    """
    issues: list[str] = []
    trucksim = config["trucksim"]
    try:
        adapter = TruckDriveSignalAdapter(
            config["io"],
            n_import=int(trucksim["expected_n_import"]),
            n_export=int(trucksim["expected_n_export"]),
        )
        adapter.validate_exports(DIAGNOSTIC_REQUIRED_EXPORTS)
    except (KeyError, TypeError, ValueError) as exc:
        issues.append(f"TruckDrive I/O mapping: {exc}")

    try:
        actuator = config["actuator"]
        TruckDriveActuatorController(actuator, dt=float(actuator["update_dt_s"]))
    except (KeyError, TypeError, ValueError) as exc:
        issues.append(f"Actuator runtime parameters: {exc}")

    try:
        TruckDriveStateAdapter(config)
    except (KeyError, TypeError, ValueError) as exc:
        issues.append(f"Reference-point configuration: {exc}")
    return issues

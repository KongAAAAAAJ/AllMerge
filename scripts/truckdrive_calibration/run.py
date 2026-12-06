"""TruckDrive actuator calibration and TruckSim consistency workflow.

Run from the AllMerge project root:
  python -m scripts.truckdrive_calibration.run probe --help
  python -m scripts.truckdrive_calibration.run open-loop --help
  python -m scripts.truckdrive_calibration.run fit --help
  python -m scripts.truckdrive_calibration.run closed-loop --help
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from truckdrive_runtime.backend import TruckSimBackend
from truckdrive_runtime.signal_adapter import TruckDriveSignalAdapter
from truckdrive_runtime.vehicle_config import load_vehicle_config
from truckdrive_runtime.actuator_controller import TruckDriveActuatorController
from truckdrive_runtime.calibration import fit_actuator_csv, write_fit_outputs

DEFAULT_VEHICLE_CONFIG = PROJECT_ROOT / "configs/vehicles/truckdrive_calibration_v2.yaml"
DEFAULT_OPEN_LOOP_PROFILE = PROJECT_ROOT / "configs/calibration/truckdrive_actuator_open_loop.yaml"


def _read_yaml(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def _make_backend(vehicle_config, *, raw_probe=False):
    cfg = vehicle_config["trucksim"]
    expected_export = None if raw_probe else cfg.get("expected_n_export", None)
    return TruckSimBackend(
        cfg["simfile"], cfg["dll"],
        expected_n_import=(int(cfg.get("expected_n_import", 3))
                           if cfg.get("expected_n_import", 3) is not None else None),
        expected_n_export=(int(expected_export) if expected_export is not None else None),
    )


def _adapter(vehicle_config, backend, *, raw_only=False):
    io_config = dict(vehicle_config["io"])
    if raw_only:
        io_config["exports"] = {}
    return TruckDriveSignalAdapter(
        io_config, n_import=backend.n_import, n_export=backend.n_export
    )


def _native_terminate(vehicle_config, override=False):
    return bool(override or vehicle_config["trucksim"].get("native_terminate", False))


def _csv_write(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _raw_row(raw, n_export):
    return {f"export_{i:02d}": float(raw[i]) for i in range(n_export)}


def _mapped_row(adapter, raw):
    return {f"signal__{name}": value for name, value in adapter.decode_exports(raw).items()}


def command_probe(args):
    config = load_vehicle_config(args.config)
    backend = _make_backend(config, raw_probe=True)
    output = Path(args.output).resolve()
    native_terminate = _native_terminate(config, args.native_terminate)
    rows = []
    try:
        raw = backend.start(vx_init_kmh=args.vx_init_kmh,
                            statements=config["trucksim"].get("initial_statements", {}))
        adapter = _adapter(config, backend, raw_only=True)
        dt = backend.dt
        duration = float(args.seconds)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("--seconds must be positive")
        nsteps = int(np.ceil(duration / dt))
        command = {
            "throttle_pct": float(args.throttle_pct),
            "brake_mpa": float(args.brake_mpa),
            "steering_wheel_deg": float(args.steering_wheel_deg),
        }
        imports = adapter.pack_imports(command)
        rows.append({"time_s": backend.current_time, **command,
                     **_raw_row(raw, backend.n_export)})
        for _ in range(nsteps):
            raw = backend.step(imports)
            rows.append({"time_s": backend.current_time, **command,
                         **_raw_row(raw, backend.n_export)})
        summary = {
            "simfile": str(Path(config["trucksim"]["simfile"])),
            "dll": str(Path(config["trucksim"]["dll"])),
            "n_import": backend.n_import,
            "n_export": backend.n_export,
            "solver_dt_s": dt,
            "samples": len(rows),
            "import_mapping": adapter.import_indices,
            "export_mapping_count": len(adapter.export_indices),
            "export_mapping_note": "Raw export_NN columns preserve native order; semantic names are not inferred.",
        }
    finally:
        backend.close(native_terminate=native_terminate)

    fields = list(rows[0].keys())
    _csv_write(output, rows, fields)
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    raw_matrix = np.asarray([[row[f"export_{i:02d}"] for i in range(summary["n_export"])]
                             for row in rows], dtype=np.float64)
    stats = []
    for i in range(raw_matrix.shape[1]):
        col = raw_matrix[:, i]
        stats.append({"index": i, "min": float(np.min(col)),
                      "max": float(np.max(col)), "range": float(np.ptp(col)),
                      "mean": float(np.mean(col))})
    output.with_name(output.stem + "_export_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[OK] raw Import/Export probe saved: {output}")
    return 0


def _build_open_loop_segments(profile):
    segments = []
    baseline = float(profile["baseline_s"])
    hold = float(profile["hold_s"])
    segments.append(("baseline", 0.0, 0.0, 0.0, baseline))
    for level in profile["throttle_levels_pct"]:
        segments.append(("throttle", float(level), 0.0, 0.0, hold))
        segments.append(("baseline", 0.0, 0.0, 0.0, baseline))
    for level in profile["brake_levels_mpa"]:
        segments.append(("brake", 0.0, float(level), 0.0, hold))
        segments.append(("baseline", 0.0, 0.0, 0.0, baseline))
    for level in profile["steering_wheel_levels_deg"]:
        segments.append(("steering", 0.0, 0.0, float(level), hold))
        segments.append(("baseline", 0.0, 0.0, 0.0, baseline))
    return segments


def command_open_loop(args):
    config = load_vehicle_config(args.config)
    profile = _read_yaml(args.profile)
    backend = _make_backend(config)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    native_terminate = _native_terminate(config, args.native_terminate)
    rows = []
    segments = _build_open_loop_segments(profile)
    try:
        raw = backend.start(
            vx_init_kmh=float(profile["initial_speed_kmh"]),
            statements=config["trucksim"].get("initial_statements", {}),
        )
        adapter = _adapter(config, backend)
        max_throttle = float(profile["max_throttle_pct"])
        max_brake = float(profile["max_brake_mpa"])
        max_steer = float(profile["max_abs_steering_wheel_deg"])
        neutral_imports = adapter.pack_imports({"throttle_pct": 0.0, "brake_mpa": 0.0, "steering_wheel_deg": 0.0})
        rows.append({
            "time_s": backend.current_time, "phase": "baseline",
            "segment_elapsed_s": 0.0, "segment_duration_s": float(profile["baseline_s"]),
            "command_throttle_pct": 0.0, "command_brake_mpa": 0.0,
            "command_steering_wheel_deg": 0.0,
            "native_import_0": float(neutral_imports[0]), "native_import_1": float(neutral_imports[1]), "native_import_2": float(neutral_imports[2]),
            **_raw_row(raw, backend.n_export), **_mapped_row(adapter, raw),
        })
        for phase, throttle, brake, steer, duration in segments:
            if throttle < 0 or throttle > max_throttle:
                raise ValueError(f"Throttle step {throttle:g}% exceeds open-loop safety cap {max_throttle:g}%")
            if brake < 0 or brake > max_brake:
                raise ValueError(f"Brake step {brake:g} MPa exceeds open-loop safety cap {max_brake:g} MPa")
            if abs(steer) > max_steer:
                raise ValueError(f"Steering step {steer:g} deg exceeds open-loop safety cap ±{max_steer:g} deg")
            command = {
                "throttle_pct": throttle,
                "brake_mpa": brake,
                "steering_wheel_deg": steer,
            }
            imports = adapter.pack_imports(command)
            nsteps = max(1, int(round(float(duration) / backend.dt)))
            for k in range(nsteps):
                raw = backend.step(imports)
                rows.append({
                    "time_s": backend.current_time,
                    "phase": phase,
                    "segment_elapsed_s": float((k + 1) * backend.dt),
                    "segment_duration_s": float(duration),
                    "command_throttle_pct": throttle,
                    "command_brake_mpa": brake,
                    "command_steering_wheel_deg": steer,
                    "native_import_0": float(imports[0]),
                    "native_import_1": float(imports[1]),
                    "native_import_2": float(imports[2]),
                    **_raw_row(raw, backend.n_export),
                    **_mapped_row(adapter, raw),
                })
        summary = {
            "simfile": str(config["trucksim"]["simfile"]),
            "dll": str(config["trucksim"]["dll"]),
            "n_import": backend.n_import,
            "n_export": backend.n_export,
            "solver_dt_s": backend.dt,
            "samples": len(rows),
            "import_mapping": adapter.import_indices,
            "export_mapping": adapter.export_indices,
            "profile": str(Path(args.profile)),
            "native_terminate": native_terminate,
        }
    finally:
        backend.close(native_terminate=native_terminate)

    _csv_write(output, rows, list(rows[0].keys()))
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[OK] open-loop actuator data saved: {output}")
    if not all(f"signal__{name}" in rows[0] for name in (
        "cab_ax_g", "cab_vx_kmh", "cab_steer_left_deg", "cab_steer_right_deg"
    )):
        print("[BLOCKED FOR FIT] Map cab_ax_g, cab_vx_kmh, cab_steer_left_deg and "
              "cab_steer_right_deg to verified TruckSim Export indices, then rerun open-loop.")
    return 0



def command_inspect_exports(args):
    """Rank raw positional Export channels by their response to each input."""
    from truckdrive_runtime.calibration import read_csv_columns
    columns = read_csv_columns(args.csv)
    required = ("command_throttle_pct", "command_brake_mpa",
                "command_steering_wheel_deg")
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError("CSV lacks excitation columns: " + ", ".join(missing))
    throttle = columns["command_throttle_pct"]
    brake = columns["command_brake_mpa"]
    steer = columns["command_steering_wheel_deg"]
    rows = []
    export_keys = sorted((k for k in columns if k.startswith("export_")),
                         key=lambda x: int(x.split("_")[1]))
    for key in export_keys:
        y = np.asarray(columns[key], dtype=np.float64)
        def corr(x):
            if np.std(x) < 1e-10 or np.std(y) < 1e-10:
                return 0.0
            return float(np.corrcoef(x, y)[0, 1])
        rows.append({
            "export_index": int(key.split("_")[1]),
            "min": float(np.min(y)), "max": float(np.max(y)),
            "range": float(np.ptp(y)), "std": float(np.std(y)),
            "corr_throttle": corr(throttle),
            "corr_brake": corr(brake),
            "corr_steering": corr(steer),
        })
    rows.sort(key=lambda r: r["range"], reverse=True)
    output = Path(args.output).resolve()
    _csv_write(output, rows, list(rows[0].keys()) if rows else ["export_index"])
    print(f"[OK] Export channel response ranking: {output}")
    print("Top channels by variation:")
    for row in rows[:min(12, len(rows))]:
        print("  idx={export_index:02d} range={range:.6g} corr(T/B/S)=({corr_throttle:+.3f}, {corr_brake:+.3f}, {corr_steering:+.3f})".format(**row))
    print("Note: this ranking is diagnostic only. Confirm signal identity and units against the active TruckSim Export Variables list before assigning aliases.")
    return 0


def command_fit(args):
    vehicle_config = load_vehicle_config(args.config)
    actuator, report = fit_actuator_csv(
        args.csv, minimum_r2=float(args.minimum_r2), settle_fraction=float(args.settle_fraction)
    )
    # Keep project-configured actuator caps and update cadence. The fit stage
    # estimates gains/dynamics; it must not silently widen operating limits.
    base = vehicle_config["actuator"]
    actuator["update_dt_s"] = float(base["update_dt_s"])
    for section, keys in {
        "longitudinal": ("max_throttle_pct", "max_brake_mpa", "pid_output_limit_mps2"),
        "lateral": ("max_steering_wheel_deg", "max_steering_rate_deg_s", "pid_output_limit_rad"),
    }.items():
        for key in keys:
            if key in base.get(section, {}):
                actuator[section][key] = float(base[section][key])
    report["configured_limits"] = {
        "max_throttle_pct": actuator["longitudinal"]["max_throttle_pct"],
        "max_brake_mpa": actuator["longitudinal"]["max_brake_mpa"],
        "max_steering_wheel_deg": actuator["lateral"]["max_steering_wheel_deg"],
        "max_steering_rate_deg_s": actuator["lateral"]["max_steering_rate_deg_s"],
        "update_dt_s": actuator["update_dt_s"],
    }
    report_path, candidate_path = write_fit_outputs(actuator, report, args.output_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[OK] fit report: {report_path}")
    print(f"[OK] candidate actuator YAML: {candidate_path}")
    print("[NEXT] Run closed-loop debug with this candidate. Keep calibrated=false until the "
          "closed-loop tracking and saturation checks pass.")
    return 0


def _default_closed_loop_stages():
    return [
        {"name": "hold", "acceleration_mps2": 0.0, "front_steer_rad": 0.0, "duration_s": 1.0},
        {"name": "accel_1", "acceleration_mps2": 0.4, "front_steer_rad": 0.0, "duration_s": 2.0},
        {"name": "coast", "acceleration_mps2": 0.0, "front_steer_rad": 0.0, "duration_s": 2.0},
        {"name": "brake_1", "acceleration_mps2": -0.3, "front_steer_rad": 0.0, "duration_s": 2.0},
        {"name": "steer_left", "acceleration_mps2": 0.0, "front_steer_rad": 0.015, "duration_s": 2.0},
        {"name": "steer_right", "acceleration_mps2": 0.0, "front_steer_rad": -0.015, "duration_s": 2.0},
        {"name": "return", "acceleration_mps2": 0.0, "front_steer_rad": 0.0, "duration_s": 1.0},
    ]


def command_closed_loop(args):
    config = load_vehicle_config(args.config)
    candidate_doc = _read_yaml(args.candidate)
    actuator_cfg = candidate_doc.get("actuator", candidate_doc)
    config["actuator"] = actuator_cfg
    if args.profile:
        profile = _read_yaml(args.profile)
        stages = profile["stages"]
        initial_speed = float(profile.get("initial_speed_kmh", 25.0))
        target_dt = float(profile.get("controller_update_dt_s", actuator_cfg["update_dt_s"]))
    else:
        stages = _default_closed_loop_stages()
        initial_speed = float(args.initial_speed_kmh)
        target_dt = float(actuator_cfg["update_dt_s"])
    if abs(target_dt - float(actuator_cfg["update_dt_s"])) > 1e-9:
        raise ValueError(
            "Closed-loop profile controller_update_dt_s must match actuator.update_dt_s; "
            "retune the controller if the update rate changes."
        )

    backend = _make_backend(config)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    native_terminate = _native_terminate(config, args.native_terminate)
    rows = []
    try:
        raw = backend.start(vx_init_kmh=initial_speed,
                            statements=config["trucksim"].get("initial_statements", {}))
        adapter = _adapter(config, backend)
        adapter.validate_exports(TruckDriveActuatorController.REQUIRED_EXPORTS)
        ratio = target_dt / backend.dt
        n_substeps = int(round(ratio))
        if n_substeps < 1 or abs(n_substeps * backend.dt - target_dt) > 1e-7:
            raise ValueError(
                f"TruckSim solver dt={backend.dt:g}s must divide controller dt={target_dt:g}s exactly"
            )
        controller = TruckDriveActuatorController(
            actuator_cfg, dt=target_dt, allow_uncalibrated=True
        )
        t0 = backend.current_time
        for stage in stages:
            ax_ref = float(stage["acceleration_mps2"])
            steer_ref = float(stage["front_steer_rad"])
            duration = float(stage["duration_s"])
            if not np.isfinite([ax_ref, steer_ref, duration]).all() or duration <= 0:
                raise ValueError(f"Invalid closed-loop stage: {stage}")
            n_control = max(1, int(round(duration / target_dt)))
            for _ in range(n_control):
                measured = adapter.decode_exports(raw)
                command = controller.compute([ax_ref, steer_ref], measured)
                native_imports = adapter.pack_imports(command)
                for _ in range(n_substeps):
                    raw = backend.step(native_imports)
                measured_after = adapter.decode_exports(raw)
                row = {
                    "time_s": backend.current_time,
                    "stage": str(stage["name"]),
                    "reference_acceleration_mps2": ax_ref,
                    "measured_acceleration_mps2": measured_after["cab_ax_g"] * 9.80665,
                    "reference_front_steer_rad": steer_ref,
                    "measured_front_steer_rad": np.deg2rad(0.5 * (
                        measured_after["cab_steer_left_deg"] + measured_after["cab_steer_right_deg"]
                    )),
                    "measured_speed_mps": measured_after["cab_vx_kmh"] / 3.6,
                    "command_throttle_pct": command["throttle_pct"],
                    "command_brake_mpa": command["brake_mpa"],
                    "command_steering_wheel_deg": command["steering_wheel_deg"],
                    "native_import_0": float(native_imports[0]),
                    "native_import_1": float(native_imports[1]),
                    "native_import_2": float(native_imports[2]),
                    **_raw_row(raw, backend.n_export),
                    **_mapped_row(adapter, raw),
                }
                rows.append(row)
        metrics = _closed_loop_metrics(rows)
        metadata = {
            "initial_speed_kmh": initial_speed,
            "solver_dt_s": backend.dt,
            "controller_update_dt_s": target_dt,
            "samples": len(rows),
            "native_terminate": native_terminate,
            "candidate_only": not bool(actuator_cfg.get("calibrated", False)),
            "metrics": metrics,
        }
    finally:
        backend.close(native_terminate=native_terminate)

    _csv_write(output, rows, list(rows[0].keys()))
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"[OK] closed-loop debug saved: {output}")
    _try_plot_closed_loop(rows, output.with_suffix(".png"))
    return 0


def _closed_loop_metrics(rows):
    ax_error = np.asarray([r["measured_acceleration_mps2"] - r["reference_acceleration_mps2"] for r in rows])
    steer_error = np.rad2deg(np.asarray([
        r["measured_front_steer_rad"] - r["reference_front_steer_rad"] for r in rows
    ]))
    return {
        "acceleration_mae_mps2": float(np.mean(np.abs(ax_error))),
        "acceleration_rmse_mps2": float(np.sqrt(np.mean(ax_error ** 2))),
        "acceleration_max_abs_error_mps2": float(np.max(np.abs(ax_error))),
        "steering_mae_deg": float(np.mean(np.abs(steer_error))),
        "steering_rmse_deg": float(np.sqrt(np.mean(steer_error ** 2))),
        "steering_max_abs_error_deg": float(np.max(np.abs(steer_error))),
        "throttle_saturation_fraction": float(np.mean(np.asarray([r["command_throttle_pct"] for r in rows]) >= 34.999)),
        "brake_saturation_fraction": float(np.mean(np.asarray([r["command_brake_mpa"] for r in rows]) >= 1.999)),
    }


def _try_plot_closed_loop(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("[WARN] matplotlib unavailable; CSV and JSON metrics were saved without plots")
        return
    t = np.asarray([r["time_s"] for r in rows])
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(t, [r["reference_acceleration_mps2"] for r in rows], label="reference")
    axes[0].plot(t, [r["measured_acceleration_mps2"] for r in rows], label="TruckSim")
    axes[0].set_ylabel("Longitudinal acceleration (m/s²)")
    axes[0].grid(True); axes[0].legend()
    axes[1].plot(t, np.rad2deg([r["reference_front_steer_rad"] for r in rows]), label="reference")
    axes[1].plot(t, np.rad2deg([r["measured_front_steer_rad"] for r in rows]), label="TruckSim")
    axes[1].set_ylabel("Front wheel angle (deg)"); axes[1].set_xlabel("Time (s)")
    axes[1].grid(True); axes[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
    print(f"[OK] closed-loop plot: {path}")


def command_consistency(args):
    command = [sys.executable, "-m", "diagnostics.truckdrive_consistency.run_consistency",
               "--config", str(args.diagnostic_config),
               "--vehicle-config", str(args.config)]
    if args.preflight_only:
        command.append("--preflight-only")
    if args.num_windows is not None:
        command.extend(["--num-windows", str(args.num_windows)])
    if args.output_root:
        command.extend(["--output-root", str(args.output_root)])
    print("[RUN]", " ".join(command))
    return subprocess.call(command, cwd=PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("probe", help="Run a raw Import/Export count and channel probe")
    p.add_argument("--config", default=str(DEFAULT_VEHICLE_CONFIG))
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--vx-init-kmh", type=float, default=20.0)
    p.add_argument("--throttle-pct", type=float, default=0.0)
    p.add_argument("--brake-mpa", type=float, default=0.0)
    p.add_argument("--steering-wheel-deg", type=float, default=0.0)
    p.add_argument("--output", default="outputs/truckdrive_calibration/io_probe.csv")
    p.add_argument("--native-terminate", action="store_true")
    p.set_defaults(func=command_probe)

    p = sub.add_parser("open-loop", help="Collect open-loop throttle/brake/steering steps")
    p.add_argument("--config", default=str(DEFAULT_VEHICLE_CONFIG))
    p.add_argument("--profile", default=str(DEFAULT_OPEN_LOOP_PROFILE))
    p.add_argument("--output", default="outputs/truckdrive_calibration/open_loop.csv")
    p.add_argument("--native-terminate", action="store_true")
    p.set_defaults(func=command_open_loop)

    p = sub.add_parser("inspect-exports", help="Rank raw Export channels by excitation response")
    p.add_argument("--csv", required=True, help="Open-loop CSV containing export_NN columns")
    p.add_argument("--output", default="outputs/truckdrive_calibration/export_channel_ranking.csv")
    p.set_defaults(func=command_inspect_exports)

    p = sub.add_parser("fit", help="Fit actuator feedforward and first-order dynamics")
    p.add_argument("--config", default=str(DEFAULT_VEHICLE_CONFIG))
    p.add_argument("--csv", required=True)
    p.add_argument("--output-dir", default="outputs/truckdrive_calibration/fit")
    p.add_argument("--minimum-r2", type=float, default=0.35)
    p.add_argument("--settle-fraction", type=float, default=0.5)
    p.set_defaults(func=command_fit)

    p = sub.add_parser("closed-loop", help="Run closed-loop actuator tracking debug")
    p.add_argument("--config", default=str(DEFAULT_VEHICLE_CONFIG))
    p.add_argument("--candidate", required=True, help="actuator_candidate.yaml from the fit stage")
    p.add_argument("--profile", default=None, help="Optional YAML with stages and timing")
    p.add_argument("--initial-speed-kmh", type=float, default=25.0)
    p.add_argument("--output", default="outputs/truckdrive_calibration/closed_loop.csv")
    p.add_argument("--native-terminate", action="store_true")
    p.set_defaults(func=command_closed_loop)

    p = sub.add_parser("consistency", help="Run P3 TruckDrive-to-TruckSim trajectory consistency")
    p.add_argument("--config", default=str(DEFAULT_VEHICLE_CONFIG))
    p.add_argument("--diagnostic-config", default=str(PROJECT_ROOT / "configs/diagnostics/truckdrive_consistency.yaml"))
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--num-windows", type=int, default=None)
    p.add_argument("--output-root", default=None)
    p.set_defaults(func=command_consistency)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

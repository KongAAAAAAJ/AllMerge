"""Optional P3 TruckDrive-to-TruckSim consistency diagnostic.

This module is never imported by the formal training or evaluation entrypoints.
Each selected window is replayed in a fresh child process because the current
TruckSim 2016.1 DLL lifecycle is treated as one-shot by the existing project.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from truckdrive_runtime import (
    TruckDriveActuatorController,
    TruckDriveSignalAdapter,
    TruckDriveStateAdapter,
    TruckSimBackend,
)
from truckdrive_runtime.vehicle_config import (
    DIAGNOSTIC_REQUIRED_EXPORTS,
    load_vehicle_config,
    validate_diagnostic_config,
)
from .metrics import compute_metrics
from .visualization import save_diagnostics
from .window_selector import load_scene_pair, select_windows, window_payload


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIAGNOSTIC_CONFIG = PROJECT_ROOT / "configs/diagnostics/truckdrive_consistency.yaml"
DEFAULT_VEHICLE_CONFIG = PROJECT_ROOT / "configs/vehicles/truckdrive_calibration_v2.yaml"


def _load_diagnostic_config(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _load_runtime_parts(vehicle_config):
    trucksim = vehicle_config["trucksim"]
    signal = TruckDriveSignalAdapter(
        vehicle_config["io"],
        n_import=int(trucksim["expected_n_import"]),
        n_export=int(trucksim["expected_n_export"]),
    )
    signal.validate_exports(DIAGNOSTIC_REQUIRED_EXPORTS)
    actuator_cfg = vehicle_config["actuator"]
    controller = TruckDriveActuatorController(
        actuator_cfg, dt=float(actuator_cfg["update_dt_s"])
    )
    state_adapter = TruckDriveStateAdapter(vehicle_config)
    return signal, controller, state_adapter


def _run_window(payload, vehicle_config, diagnostic_config, output_dir):
    trucksim_cfg = vehicle_config["trucksim"]
    simfile = trucksim_cfg["simfile"]
    dll_path = trucksim_cfg["dll"]
    signal, controller, state_adapter = _load_runtime_parts(vehicle_config)
    backend = TruckSimBackend(
        simfile,
        dll_path,
        expected_n_import=int(trucksim_cfg["expected_n_import"]),
        expected_n_export=int(trucksim_cfg["expected_n_export"]),
    )

    target_dt = float(diagnostic_config["dataset"]["dt_s"])
    controller_dt = float(diagnostic_config["simulation"]["controller_update_dt_s"])
    if abs(controller_dt - target_dt) > 1e-9:
        raise ValueError("Controller update interval must match the P2 control sampling interval")
    target_steps = int(diagnostic_config["dataset"]["horizon_steps"])
    initial_speed_kmh = float(payload["speed_gt_mps"][0]) * 3.6
    native_exports = []
    native_commands = []
    backend.start(
        vx_init_kmh=initial_speed_kmh,
        statements=trucksim_cfg.get("initial_statements", {}),
    )
    solver_dt = backend.dt
    steps_per_target = int(round(target_dt / solver_dt))
    if steps_per_target < 1 or abs(steps_per_target * solver_dt - target_dt) > 1e-7:
        backend.close(native_terminate=False)
        raise ValueError(
            f"TruckSim solver dt={solver_dt:g}s must divide target dt={target_dt:g}s exactly"
        )

    try:
        raw = backend.get_exports()
        native_exports.append(raw.copy())
        for k in range(target_steps):
            measured = signal.decode_exports(raw)
            command = controller.compute(payload["controls"][k], measured)
            imports = signal.pack_imports(command)
            native_commands.append([
                command["throttle_pct"], command["brake_mpa"],
                command["steering_wheel_deg"],
            ])
            for _ in range(steps_per_target):
                raw = backend.step(imports)
            native_exports.append(raw.copy())
    finally:
        backend.close(native_terminate=bool(trucksim_cfg.get("native_terminate", False)))

    raw_exports = np.stack(native_exports)
    decoded = [signal.decode_exports(row) for row in raw_exports]

    def column(name):
        return np.asarray([row[name] for row in decoded], dtype=np.float64)

    cab_raw = np.column_stack((
        column("cab_x_m"), column("cab_y_m"), np.deg2rad(column("cab_yaw_deg")),
    ))
    trailer_raw = np.column_stack((
        column("trailer_x_m"), column("trailer_y_m"), np.deg2rad(column("trailer_yaw_deg")),
    ))
    cab_local, trailer_local = state_adapter.pose_sequences_to_local(
        cab_raw, trailer_raw, payload["cab_gt_local"][0]
    )
    cab_vx = column("cab_vx_kmh") / 3.6
    cab_vy = column("cab_vy_kmh") / 3.6
    cab_ax = column("cab_ax_g") * 9.80665
    front_steer = np.deg2rad(
        0.5 * (column("cab_steer_left_deg") + column("cab_steer_right_deg"))
    )
    articulation = (cab_local[:, 2] - trailer_local[:, 2] + np.pi) % (2 * np.pi) - np.pi
    simulation = {
        "cab_pose_local": cab_local,
        "trailer_pose_local": trailer_local,
        "cab_vx_mps": cab_vx,
        "cab_vy_mps": cab_vy,
        "cab_ax_mps2": cab_ax,
        "front_steer_rad": front_steer,
        "articulation_rad": articulation,
    }
    for optional_name in ("cab_ay_g", "cab_roll_deg", "cab_roll_rate_deg_s",
                          "cab_pitch_deg", "cab_yaw_rate_deg_s",
                          "trailer_roll_deg", "trailer_roll_rate_deg_s",
                          "trailer_pitch_deg", "trailer_yaw_rate_deg_s", "engine_rpm"):
        if optional_name in decoded[0]:
            simulation[optional_name] = column(optional_name)
    metrics, errors = compute_metrics(
        payload, simulation,
        reference_offsets_verified=state_adapter.offsets_verified,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trucksim_exports.npz",
        trucksim_raw_exports=raw_exports,
        trucksim_native_commands=np.asarray(native_commands, dtype=np.float64),
        trucksim_cab_pose_local=cab_local,
        trucksim_trailer_pose_local=trailer_local,
        trucksim_cab_vx_mps=cab_vx,
        trucksim_cab_vy_mps=cab_vy,
        trucksim_cab_ax_mps2=cab_ax,
        trucksim_front_steer_rad=front_steer,
        trucksim_articulation_rad=articulation,
        truckdrive_cab_gt_local=payload["cab_gt_local"],
        truckdrive_trailer_gt_local=payload["trailer_gt_local"],
        reconstructed_controls=payload["controls"],
        **{f"trucksim_{name}": value for name, value in simulation.items()
           if name not in {"cab_pose_local", "trailer_pose_local", "cab_vx_mps", "cab_vy_mps",
                           "cab_ax_mps2", "front_steer_rad", "articulation_rad"}},
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_diagnostics(payload, simulation, errors, output / "plots")
    metadata = {
        "scene_frame_index": int(payload["frame_index"]),
        "simfile": str(Path(simfile)),
        "dll": str(Path(dll_path)),
        "initial_speed_kmh": initial_speed_kmh,
        "solver_dt_s": solver_dt,
        "controller_update_dt_s": target_dt,
        "n_import": int(trucksim_cfg["expected_n_import"]),
        "n_export": int(trucksim_cfg["expected_n_export"]),
        "reference_offsets_verified": state_adapter.offsets_verified,
        "truckdrive_nominal_payload_kg": 0.0,
        "truckdrive_nominal_road_mu": 0.8,
        "trucksim_road_mu": trucksim_cfg.get("declared_road_mu"),
        "note": "The SIM filename includes MU02, but the physical road friction must be verified in TruckSim; it is not inferred by this script.",
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


def _worker(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    vehicle_config = load_vehicle_config(job["vehicle_config"])
    diagnostic_config = _load_diagnostic_config(job["diagnostic_config"])
    p1, p2, _, _ = load_scene_pair(job["p1_root"], job["p2_root"], job["scene_id"])
    selected = {
        "frame_index": int(job["frame_index"]),
        "p1_row": int(job["p1_row"]),
        "p2_row": int(job["p2_row"]),
    }
    payload = window_payload(p1, p2, selected)
    metrics = _run_window(payload, vehicle_config, diagnostic_config, job["output_dir"])
    print(json.dumps(metrics, ensure_ascii=False))


def _preflight(args):
    diagnostic_config = _load_diagnostic_config(args.config)
    vehicle_config = load_vehicle_config(args.vehicle_config)
    p1_root = args.p1_root or diagnostic_config["dataset"]["p1_root"]
    p2_root = args.p2_root or diagnostic_config["dataset"]["p2_root"]
    scene_id = args.scene_id or diagnostic_config["dataset"]["scene_id"]
    p1, p2, p1_manifest, p2_manifest = load_scene_pair(p1_root, p2_root, scene_id)
    selection_cfg = dict(diagnostic_config["selection"])
    if args.num_windows is not None:
        selection_cfg["num_windows"] = int(args.num_windows)
    selected, eligible = select_windows(
        p1, p2, selection_cfg,
        frame_indices=args.frame_indices,
    )
    issues = validate_diagnostic_config(vehicle_config)
    report = {
        "scene_id": scene_id,
        "p1_schema": p1_manifest["schema_version"],
        "p2_schema": p2_manifest["schema_version"],
        "p1_windows": int(len(p1["frame_index"])),
        "p2_windows": int(len(p2["frame_index"])),
        "eligible_windows": int(eligible),
        "selected_windows": [
            {k: v for k, v in item.items() if k not in {"p1_row", "p2_row"}}
            for item in selected
        ],
        "runtime_configuration_issues": issues,
        "trucksim_dll_invoked": False,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_DIAGNOSTIC_CONFIG))
    parser.add_argument("--vehicle-config", default=str(DEFAULT_VEHICLE_CONFIG))
    parser.add_argument("--p1-root", default=None)
    parser.add_argument("--p2-root", default=None)
    parser.add_argument("--scene-id", default=None)
    parser.add_argument("--num-windows", type=int, default=None)
    parser.add_argument("--frame-indices", type=lambda x: [int(v) for v in x.split(",")], default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--worker-job", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_job:
        _worker(args.worker_job)
        return 0
    if args.preflight_only:
        return _preflight(args)

    diagnostic_config = _load_diagnostic_config(args.config)
    vehicle_config = load_vehicle_config(args.vehicle_config)
    issues = validate_diagnostic_config(vehicle_config)
    if issues:
        print("[BLOCKED] TruckDrive Runtime configuration is incomplete:")
        for issue in issues:
            print("  - " + issue)
        print("[BLOCKED] No TruckSim DLL was loaded and no simulation was started.")
        return 2

    p1_root = args.p1_root or diagnostic_config["dataset"]["p1_root"]
    p2_root = args.p2_root or diagnostic_config["dataset"]["p2_root"]
    scene_id = args.scene_id or diagnostic_config["dataset"]["scene_id"]
    p1, p2, _, _ = load_scene_pair(p1_root, p2_root, scene_id)
    selection_cfg = dict(diagnostic_config["selection"])
    if args.num_windows is not None:
        selection_cfg["num_windows"] = int(args.num_windows)
    selected, eligible = select_windows(
        p1, p2, selection_cfg, frame_indices=args.frame_indices,
    )

    output_root = Path(args.output_root or diagnostic_config["simulation"]["output_root"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "scene_id": scene_id,
        "eligible_windows": eligible,
        "selected_windows": [],
        "completed_windows": [],
        "failed_windows": [],
        "diagnostic_only": True,
    }
    for item in selected:
        frame = int(item["frame_index"])
        window_dir = output_root / scene_id / f"frame_{frame:06d}"
        job = {
            "scene_id": scene_id,
            "frame_index": frame,
            "p1_row": int(item["p1_row"]),
            "p2_row": int(item["p2_row"]),
            "p1_root": str(Path(p1_root).resolve()),
            "p2_root": str(Path(p2_root).resolve()),
            "vehicle_config": str(Path(args.vehicle_config).resolve()),
            "diagnostic_config": str(Path(args.config).resolve()),
            "output_dir": str(window_dir),
        }
        job_path = output_root / f"worker_job_{frame:06d}.json"
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
        command = [
            sys.executable, "-m", "diagnostics.truckdrive_consistency.run_consistency",
            "--worker-job", str(job_path),
        ]
        result = subprocess.run(
            command, cwd=str(PROJECT_ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        (output_root / f"worker_{frame:06d}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (output_root / f"worker_{frame:06d}.stderr.log").write_text(result.stderr, encoding="utf-8")
        summary["selected_windows"].append(frame)
        metrics_path = window_dir / "metrics.json"
        if result.returncode == 0 and metrics_path.is_file():
            summary["completed_windows"].append(json.loads(metrics_path.read_text(encoding="utf-8")))
            print(f"[PASS] scene={scene_id} frame={frame}")
        else:
            summary["failed_windows"].append({"frame_index": frame, "returncode": result.returncode})
            print(f"[FAIL] scene={scene_id} frame={frame}; see worker logs")
        job_path.unlink()

    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[SUMMARY] completed={len(summary['completed_windows'])}/{len(selected)}")
    return 0 if not summary["failed_windows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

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
    # Persist execution evidence before the first DLL call. flush() is enough
    # for process termination (not a system-wide power loss).
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "native_execution_trace.jsonl").open("w", encoding="utf-8", buffering=1) as trace:
        def emit(event, **fields):
            trace.write(json.dumps({"event": event, **fields}, ensure_ascii=False, allow_nan=False) + "\n")
            trace.flush()
        return _execute_window(payload, vehicle_config, diagnostic_config, output_dir, emit)


def _execute_window(payload, vehicle_config, diagnostic_config, output_dir, emit):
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
    emit("before_start", frame_index=int(payload["frame_index"]),
         initial_speed_kmh=initial_speed_kmh, simfile=str(simfile), dll=str(dll_path),
         expected_n_import=int(trucksim_cfg["expected_n_import"]),
         expected_n_export=int(trucksim_cfg["expected_n_export"]),
         initial_statements=trucksim_cfg.get("initial_statements", {}))
    backend.start(
        vx_init_kmh=initial_speed_kmh,
        statements=trucksim_cfg.get("initial_statements", {}),
    )
    solver_dt = backend.dt
    emit("after_start", solver_dt_s=solver_dt, time_s=float(backend.current_time),
         n_import=int(backend.n_import), n_export=int(backend.n_export))
    steps_per_target = int(round(target_dt / solver_dt))
    if steps_per_target < 1 or abs(steps_per_target * solver_dt - target_dt) > 1e-7:
        backend.close(native_terminate=False)
        raise ValueError(
            f"TruckSim solver dt={solver_dt:g}s must divide target dt={target_dt:g}s exactly"
        )

    try:
        raw = backend.get_exports()
        native_exports.append(raw.copy())
        emit("initial_exports", raw_exports=raw.tolist())
        for k in range(target_steps):
            measured = signal.decode_exports(raw)
            command = controller.compute(payload["controls"][k], measured)
            imports = signal.pack_imports(command)
            native_commands.append([
                command["throttle_pct"], command["brake_mpa"],
                command["steering_wheel_deg"],
            ])
            emit("control", control_index=k, time_s=float(backend.current_time),
                 reference_control=np.asarray(payload["controls"][k]).tolist(),
                 measured=measured, command=command, native_imports=imports.tolist())
            for j in range(steps_per_target):
                native_step = k * steps_per_target + j + 1
                emit("before_step", native_step=native_step, control_index=k,
                     time_s=float(backend.current_time),
                     next_time_s=float(backend.current_time + solver_dt),
                     native_imports=imports.tolist())
                raw = backend.step(imports)
                emit("after_step", native_step=native_step, control_index=k,
                     time_s=float(backend.current_time))
            native_exports.append(raw.copy())
            emit("control_complete", control_index=k, time_s=float(backend.current_time),
                 raw_exports=raw.tolist())
    finally:
        emit("before_close", time_s=float(backend.current_time))
        backend.close(native_terminate=bool(trucksim_cfg.get("native_terminate", False)))
        emit("after_close", time_s=float(backend.current_time))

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
    emit("metrics_saved")
    # Visualization is intentionally performed by the parent process after
    # this native TruckSim worker has exited. Do not load Matplotlib in the
    # process that owns the TruckSim DLL.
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
    emit("window_complete")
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


def _inspect_worker_completion(window_dir: str | Path, expected_native_steps: int) -> dict:
    """Determine simulation completion from durable artifacts, independently
    of the worker process exit code.

    A TruckSim native DLL can report a Windows heap-corruption exit during
    interpreter teardown even after the requested simulation and all outputs
    have completed. Such a case is recorded as a worker-exit warning, not as
    an incomplete simulation.
    """
    root = Path(window_dir)
    trace_path = root / "native_execution_trace.jsonl"
    required = {
        "metrics": root / "metrics.json",
        "exports": root / "trucksim_exports.npz",
        "metadata": root / "metadata.json",
    }
    events = []
    if trace_path.is_file():
        with trace_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    after_steps = sum(event.get("event") == "after_step" for event in events)
    event_names = [event.get("event") for event in events]
    missing_artifacts = [name for name, path in required.items() if not path.is_file()]
    has_complete_marker = "window_complete" in event_names
    has_close = "after_close" in event_names
    complete = (
        has_complete_marker
        and has_close
        and after_steps == int(expected_native_steps)
        and not missing_artifacts
    )
    return {
        "simulation_complete": bool(complete),
        "after_step_count": int(after_steps),
        "expected_native_steps": int(expected_native_steps),
        "has_after_close": bool(has_close),
        "has_window_complete": bool(has_complete_marker),
        "missing_artifacts": missing_artifacts,
        "last_event": event_names[-1] if event_names else None,
    }


def _render_saved_diagnostics(payload: dict, window_dir: str | Path) -> None:
    """Render plots in the parent process, after the TruckSim DLL worker exits."""
    root = Path(window_dir)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    with np.load(root / "trucksim_exports.npz", allow_pickle=False) as saved:
        simulation = {
            "cab_pose_local": saved["trucksim_cab_pose_local"].copy(),
            "trailer_pose_local": saved["trucksim_trailer_pose_local"].copy(),
            "cab_vx_mps": saved["trucksim_cab_vx_mps"].copy(),
            "cab_vy_mps": saved["trucksim_cab_vy_mps"].copy(),
            "cab_ax_mps2": saved["trucksim_cab_ax_mps2"].copy(),
            "front_steer_rad": saved["trucksim_front_steer_rad"].copy(),
            "articulation_rad": saved["trucksim_articulation_rad"].copy(),
        }
        optional_names = (
            "cab_ay_g", "cab_roll_deg", "cab_roll_rate_deg_s",
            "cab_pitch_deg", "cab_yaw_rate_deg_s",
            "trailer_roll_deg", "trailer_roll_rate_deg_s",
            "trailer_pitch_deg", "trailer_yaw_rate_deg_s", "engine_rpm",
        )
        for name in optional_names:
            key = f"trucksim_{name}"
            if key in saved.files:
                simulation[name] = saved[key].copy()

    _, errors = compute_metrics(
        payload,
        simulation,
        reference_offsets_verified=bool(metadata.get("reference_offsets_verified", False)),
    )
    # Import Matplotlib only in the parent process, which never loads TruckSim.
    from .visualization import save_diagnostics
    save_diagnostics(payload, simulation, errors, root / "plots")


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
        "worker_exit_errors": [],
        "postprocess_errors": [],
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
        metadata_path = window_dir / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            solver_dt = float(metadata["solver_dt_s"])
            control_dt = float(metadata["controller_update_dt_s"])
            steps_per_control = int(round(control_dt / solver_dt))
            expected_native_steps = len(window_payload(p1, p2, item)["controls"]) * steps_per_control
        else:
            expected_native_steps = -1

        completion = _inspect_worker_completion(window_dir, expected_native_steps)
        if completion["simulation_complete"] and metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            summary["completed_windows"].append(metrics)
            summary.setdefault("completion_evidence", []).append({
                "frame_index": frame,
                **completion,
                "worker_returncode": int(result.returncode),
            })
            if result.returncode != 0:
                summary["worker_exit_errors"].append({
                    "frame_index": frame,
                    "returncode": int(result.returncode),
                    "returncode_hex": f"0x{(int(result.returncode) & 0xffffffff):08X}",
                    "stage": "after_window_complete",
                    "note": "TruckSim simulation and durable artifacts completed; worker exited abnormally during process teardown.",
                })
                print(f"[COMPLETE_WITH_EXIT_WARNING] scene={scene_id} frame={frame}; "
                      f"simulation complete ({completion['after_step_count']}/{expected_native_steps} native steps); "
                      f"worker returncode={result.returncode} "
                      f"(0x{(int(result.returncode) & 0xffffffff):08X})")
            else:
                print(f"[PASS] scene={scene_id} frame={frame}")

            # Plotting runs in this parent process, after the native DLL worker
            # has exited, so Matplotlib never shares a process with TruckSim.
            try:
                payload = window_payload(p1, p2, item)
                _render_saved_diagnostics(payload, window_dir)
            except Exception as exc:
                summary["postprocess_errors"].append({
                    "frame_index": frame,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"[PLOT_WARNING] scene={scene_id} frame={frame}: {type(exc).__name__}: {exc}")
        else:
            summary["failed_windows"].append({
                "frame_index": frame,
                "returncode": int(result.returncode),
                "returncode_hex": f"0x{(int(result.returncode) & 0xffffffff):08X}",
                **completion,
            })
            print(f"[FAIL] scene={scene_id} frame={frame}; returncode={result.returncode}; "
                  f"trace={window_dir / 'native_execution_trace.jsonl'}")
        job_path.unlink()

    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[SUMMARY] completed={len(summary['completed_windows'])}/{len(selected)}; "
        f"worker_exit_warnings={len(summary['worker_exit_errors'])}; "
        f"failed={len(summary['failed_windows'])}"
    )
    # A post-completion native process-exit warning is kept separate from a
    # simulation failure. Return nonzero only when the requested simulation
    # itself did not complete.
    return 0 if not summary["failed_windows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

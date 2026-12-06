"""Independent data collection for the TruckDrive Cab/Trailer Koopman model."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from highway_env.vehicle.koopman.data.collect import (
    Excitation, excitation_fingerprint, validate_excitation_config, json_write,
)
from highway_env.vehicle.koopman.data.fuel import BilinearMap, interval_fuel_labels
from highway_env.vehicle.koopman.data.processing import resample_engine_fuel
from highway_env.vehicle.koopman.data.truckdrive_processing import (
    SIGNALS, audit_npz, resample_truckdrive, to_si,
)
from truckdrive_runtime import (
    TruckDriveActuatorController, TruckDriveSignalAdapter, TruckSimBackend,
)
from truckdrive_runtime.vehicle_config import load_vehicle_config, resolve_project_path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT / "configs/koopman/collect_truckdrive.yaml"
REQUIRED_EXPORTS = (
    "cab_ax_g", "cab_ay_g", "cab_vx_kmh", "cab_vy_kmh", "cab_x_m", "cab_y_m",
    "cab_roll_deg", "cab_roll_rate_deg_s", "cab_pitch_deg", "cab_pitch_rate_deg_s",
    "cab_yaw_deg", "cab_yaw_rate_deg_s", "engine_rpm", "cab_steer_left_deg",
    "cab_steer_right_deg", "fz_l1_n", "fz_l2_n", "fz_r1_n", "fz_r2_n",
    "fz_l3_n", "fz_r3_n", "fz_l4_n", "fz_r4_n", "fz_l5_n", "fz_r5_n",
    "trailer_ax_g", "trailer_ay_g", "trailer_vx_kmh", "trailer_vy_kmh",
    "trailer_x_m", "trailer_y_m", "trailer_roll_deg", "trailer_roll_rate_deg_s",
    "trailer_pitch_deg", "trailer_pitch_rate_deg_s", "trailer_yaw_deg",
    "trailer_yaw_rate_deg_s",
)


def read_config(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _vehicle_parts(cfg, project_root, require_files=False):
    vehicle_path = resolve_project_path(cfg["truckdrive"]["vehicle_config"], project_root)
    vehicle = load_vehicle_config(vehicle_path)
    trucksim = vehicle["trucksim"]
    signal = TruckDriveSignalAdapter(
        vehicle["io"], n_import=int(trucksim["expected_n_import"]),
        n_export=int(trucksim["expected_n_export"]),
    )
    signal.validate_exports(REQUIRED_EXPORTS)
    actuator_cfg = vehicle["actuator"]
    controller = TruckDriveActuatorController(
        actuator_cfg, dt=float(actuator_cfg["update_dt_s"])
    )
    if require_files:
        for name in ("simfile", "dll"):
            path = Path(trucksim[name]).expanduser()
            if not path.is_file():
                raise FileNotFoundError(path)
    return vehicle_path, vehicle, signal, controller


def validate_config(cfg, project_root, *, require_collection=False):
    excitation = cfg["excitation"]
    if excitation.get("mode", "reference") != "reference":
        raise ValueError("TruckDrive Koopman collection requires reference-control excitation")
    if float(excitation["controller_dt_s"]) != float(excitation["target_dt_s"]):
        raise ValueError("controller_dt_s must equal target_dt_s")
    duration_steps = float(excitation["duration_s"]) / float(excitation["target_dt_s"])
    if not np.isclose(duration_steps, round(duration_steps), atol=1e-8):
        raise ValueError("duration_s must be an integer multiple of target_dt_s")
    validate_excitation_config(excitation)
    patterns = excitation["patterns"]
    if len(set(patterns)) != len(patterns) or not patterns:
        raise ValueError("excitation.patterns must be nonempty and unique")
    seeds = cfg["batch"]["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(int(x) < 0 for x in seeds):
        raise ValueError("batch.seeds must contain unique nonnegative integers")
    if not cfg["truckdrive"]["speed_tiers_kmh"]:
        raise ValueError("truckdrive.speed_tiers_kmh must be nonempty")
    for speed in cfg["truckdrive"]["speed_tiers_kmh"].values():
        if not 0 < float(speed) <= 180:
            raise ValueError("TruckDrive initial speeds must be in (0,180] km/h")

    vehicle_path, vehicle, signal, controller = _vehicle_parts(
        cfg, project_root, require_files=require_collection)
    if not np.isclose(float(vehicle["actuator"]["update_dt_s"]),
                      float(excitation["controller_dt_s"]), atol=1e-9):
        raise ValueError("TruckDrive actuator.update_dt_s must match excitation.controller_dt_s")
    fuel_cfg = cfg["fuel_labels"]
    torque_path = resolve_project_path(fuel_cfg["engine_torque_map_path"], project_root)
    fuel_path = resolve_project_path(fuel_cfg["fuel_rate_map_path"], project_root)
    BilinearMap.from_csv(torque_path, "engine_torque")
    BilinearMap.from_csv(fuel_path, "fuel_rate")

    condition = cfg["truckdrive"]
    road_mu = condition.get("road_mu")
    if condition.get("reference_point") != "trucksim_sprung_mass_origin":
        raise ValueError("TruckDrive K2 collection must use trucksim_sprung_mass_origin")
    if require_collection:
        if road_mu is None:
            raise ValueError("Set truckdrive.road_mu to the value verified in the TruckSim .sim model")
        if not 0 < float(road_mu) <= 1:
            raise ValueError("truckdrive.road_mu must be in (0,1]")
    if float(condition["payload_kg"]) < 0:
        raise ValueError("truckdrive.payload_kg must be nonnegative")
    return vehicle_path, vehicle, signal, controller


def build_runs(cfg):
    excite = cfg["excitation"]
    model_id = str(cfg["truckdrive"]["model_id"])
    for speed_tier, speed in cfg["truckdrive"]["speed_tiers_kmh"].items():
        for pattern in excite["patterns"]:
            for seed in cfg["batch"]["seeds"]:
                run_id = f"{model_id}_{speed_tier}__{pattern}_seed{int(seed):03d}"
                yield {
                    "id": run_id, "model_id": model_id, "speed_tier": str(speed_tier),
                    "vx_init_kmh": float(speed), "pattern": str(pattern), "seed": int(seed),
                    "excitation_sha256": excitation_fingerprint(
                        excite, pattern, int(seed), episode_key=run_id),
                }


def _load_maps(cfg, project_root):
    fuel_cfg = cfg["fuel_labels"]
    torque = BilinearMap.from_csv(
        resolve_project_path(fuel_cfg["engine_torque_map_path"], project_root), "engine_torque")
    fuel = BilinearMap.from_csv(
        resolve_project_path(fuel_cfg["fuel_rate_map_path"], project_root), "fuel_rate")
    return torque, fuel


def run_worker(cfg, job, output_dir, project_root):
    vehicle_path, vehicle, signal, controller = _vehicle_parts(
        cfg, project_root, require_files=True)
    trucksim_cfg = vehicle["trucksim"]
    backend = TruckSimBackend(
        trucksim_cfg["simfile"], trucksim_cfg["dll"],
        expected_n_import=int(trucksim_cfg["expected_n_import"]),
        expected_n_export=int(trucksim_cfg["expected_n_export"]),
    )
    dt_target = float(cfg["excitation"]["target_dt_s"])
    controller_dt = float(cfg["excitation"]["controller_dt_s"])
    initial_raw = backend.start(
        vx_init_kmh=float(job["vx_init_kmh"]),
        statements=trucksim_cfg.get("initial_statements", {}),
    )
    solver_dt = backend.dt
    steps_per_control = int(round(controller_dt / solver_dt))
    if steps_per_control < 1 or not np.isclose(steps_per_control * solver_dt, controller_dt, atol=1e-8):
        backend.close(native_terminate=False)
        raise ValueError(f"TruckSim solver dt={solver_dt:g}s must divide controller_dt_s={controller_dt:g}s")
    if not np.isclose(dt_target, controller_dt, atol=1e-9):
        backend.close(native_terminate=False)
        raise ValueError("TruckDrive data collection requires identical controller and target intervals")

    raw_exports = [initial_raw.copy()]
    raw_times = [float(backend.current_time)]
    native_imports = []
    reference_controls = []
    native_commands = []
    controller.reset()
    generator = Excitation(cfg["excitation"], job["pattern"], job["seed"], episode_key=job["id"])
    target_steps = int(round(float(cfg["excitation"]["duration_s"]) / controller_dt))
    try:
        for k in range(target_steps):
            reference = generator.targets(k * controller_dt)
            command = controller.compute(reference, signal.decode_exports(raw_exports[-1]))
            imports = signal.pack_imports(command)
            native_commands.append((command["throttle_pct"], command["brake_mpa"],
                                    command["steering_wheel_deg"]))
            for _ in range(steps_per_control):
                native_imports.append(imports.copy())
                reference_controls.append(reference.copy())
                raw = backend.step(imports)
                raw_exports.append(raw)
                raw_times.append(float(backend.current_time))
    finally:
        backend.close(native_terminate=bool(trucksim_cfg.get("native_terminate", False)))

    raw = np.asarray(raw_exports, dtype=np.float64)
    times = np.asarray(raw_times, dtype=np.float64)
    native = np.asarray(native_imports, dtype=np.float64)
    reference = np.asarray(reference_controls, dtype=np.float64)
    actual_initial_speed = float(raw[0, 2])
    tolerance = float(cfg["truckdrive"].get("initial_speed_tolerance_kmh", 2.0))
    if abs(actual_initial_speed - float(job["vx_init_kmh"])) > tolerance:
        raise ValueError(
            f"TruckDrive initial speed mismatch: requested={job['vx_init_kmh']:.3f}, "
            f"measured={actual_initial_speed:.3f} km/h"
        )

    state, cab_pose, trailer_pose, ltr, ltr_cab, ltr_trailer, extra = to_si(
        raw, times, wheel_load_sign=float(cfg["units"].get("wheel_load_sign", 1.0)))
    processed = resample_truckdrive(
        times, state, cab_pose, trailer_pose, ltr, ltr_cab, ltr_trailer,
        native, reference, dt_target)
    torque_map, fuel_map = _load_maps(cfg, project_root)
    fuel_raw = interval_fuel_labels(
        times, extra["engine_rpm"], native[:, 0] * 100.0,
        torque_map, fuel_map, fuel_rpm_max=float(cfg["fuel_labels"].get("rpm_max", 2500.0)))
    fuel_10hz = resample_engine_fuel(times, processed["t10_s"], extra["engine_rpm"], fuel_raw)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_eligible = cfg["truckdrive"].get("road_mu") is not None
    metadata = {
        "schema_version": "trace_truckdrive_k2_cabtrailer_v2",
        "run_id": job["id"], "model_id": job["model_id"],
        "payload_kg": float(cfg["truckdrive"]["payload_kg"]),
        "road_mu": float(cfg["truckdrive"]["road_mu"]),
        "vx_init_kmh": actual_initial_speed,
        "solver_dt_s": solver_dt, "controller_dt_s": controller_dt,
        "target_dt_s": dt_target, "native_terminate": bool(trucksim_cfg.get("native_terminate", False)),
        "simfile": str(trucksim_cfg["simfile"]), "dll": str(trucksim_cfg["dll"]),
        "vehicle_config": str(vehicle_path),
        "reference_point": "trucksim_sprung_mass_origin",
        "state_order": [
            "cab_vx_mps", "cab_vy_mps", "cab_yaw_rate_euler_radps",
            "cab_roll_rad", "cab_roll_rate_euler_radps",
            "trailer_vx_mps", "trailer_vy_mps", "trailer_yaw_rate_euler_radps",
            "trailer_roll_rad", "trailer_roll_rate_euler_radps", "articulation_rad",
        ],
        "articulation_rate_definition": "cab_yaw_rate_euler_radps - trailer_yaw_rate_euler_radps",
        "native_import_order": ["throttle_fraction_0_1", "brake_mpa", "steering_wheel_deg"],
        "reference_control_order": ["ax_ref_mps2", "front_wheel_delta_ref_rad"],
        "ltr_definition": "right_minus_left_over_all_five_axles",
        "fuel_rate_unit": "kg/s", "engine_torque_map_sha256": torque_map.sha256,
        "fuel_rate_map_sha256": fuel_map.sha256,
        "excitation": {"pattern": job["pattern"], "seed": int(job["seed"]),
                       "realized_params": generator.realized_params},
        "excitation_sha256": job["excitation_sha256"],
        "train_eligible": train_eligible,
    }
    arrays = {
        **processed,
        "state_raw_si": state, "pose_raw_si": cab_pose,
        "trailer_pose_raw_si": trailer_pose,
        "ltr_raw": ltr, "ltr_cab_raw": ltr_cab, "ltr_trailer_raw": ltr_trailer,
        "t_raw_s": times, "trucksim_raw_exports": raw,
        "u_native_raw": native, "u_ref_raw_si": reference,
        "native_commands_pct_mpa_deg": np.asarray(native_commands, dtype=np.float64),
        "engine_rpm_raw": extra["engine_rpm"],
        "throttle_raw01": fuel_raw["throttle_raw01"],
        "engine_torque_nm_raw": fuel_raw["engine_torque_nm_raw"],
        "fuel_rate_kgps_raw": fuel_raw["fuel_rate_kgps_raw"],
        "fuel_mass_kg_raw": fuel_raw["fuel_mass_kg_raw"],
        **fuel_10hz,
        "model_id": np.asarray(job["model_id"]),
        "payload_kg": np.float32(cfg["truckdrive"]["payload_kg"]),
        "road_mu": np.float32(cfg["truckdrive"]["road_mu"]),
        "vx_init_kmh": np.float32(actual_initial_speed),
        "excitation_sha256": np.asarray(job["excitation_sha256"]),
        "train_eligible": np.bool_(train_eligible),
        "reference_point": np.asarray("trucksim_sprung_mass_origin"),
    }
    np.savez_compressed(output / f"{job['id']}.npz", **arrays)
    (output / f"{job['id']}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_data = np.column_stack((times, raw, np.vstack((native, np.full((1, 3), np.nan)))))
    np.savetxt(output / f"{job['id']}.csv", csv_data, delimiter=",",
               header=",".join(("time_s", *SIGNALS, "throttle_fraction", "brake_mpa", "steering_wheel_deg")),
               comments="", fmt="%.9g")
    audit = audit_npz(output / f"{job['id']}.npz")
    if not audit["valid"]:
        raise ValueError(f"TruckDrive dataset audit failed: {audit['issues']}")
    return {"metadata": metadata, "audit": audit}


def collect_batch(cfg, config_path, project_root, *, check_only=False, max_runs=None):
    vehicle_path, vehicle, signal, controller = validate_config(
        cfg, project_root, require_collection=not check_only)
    jobs = list(build_runs(cfg))
    if max_runs is not None:
        jobs = jobs[:int(max_runs)]
    output = resolve_project_path(cfg["batch"]["output_dir"], project_root)
    print(f"[TRUCKDRIVE COLLECT] runs={len(jobs)} output={output}")
    if check_only:
        condition = cfg["truckdrive"].get("road_mu")
        print(f"[TRUCKDRIVE CONFIG] exports=37 imports=3 state_dim=11 reference=trucksim_sprung_mass_origin payload_kg={cfg['truckdrive']['payload_kg']} road_mu={condition}")
        for job in jobs:
            print(f"[PLAN] {job['id']} speed={job['vx_init_kmh']:.1f} km/h pattern={job['pattern']} seed={job['seed']}")
        return []

    output.mkdir(parents=True, exist_ok=True)
    if not bool(cfg["batch"].get("allow_overwrite", False)):
        existing = [output / f"{job['id']}.{suffix}"
                    for job in jobs for suffix in ("npz", "csv", "json", "accepted.json")]
        existing = [path for path in existing if path.exists()]
        if existing:
            raise FileExistsError(f"TruckDrive output already contains {existing[0]}; choose a new output_dir")
    script = Path(__file__).resolve().parents[1] / "scripts/run_truckdrive_dataset.py"
    timeout = float(cfg["batch"].get("timeout_s_per_run", 120.0))
    manifest = []
    for index, job in enumerate(jobs, 1):
        job_path = output / f"{job['id']}.request.json"
        json_write(job_path, {
            **job, "config_path": str(Path(config_path).resolve()),
            "vehicle_config_path": str(vehicle_path.resolve()),
        })
        stage = output / ".staging" / f"{job['id']}__{time.time_ns()}"
        stage.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, str(script), "worker", "--config", str(Path(config_path).resolve()),
                   "--job", str(job_path), "--output", str(stage)]
        started = time.monotonic()
        result = subprocess.run(command, cwd=project_root, capture_output=True,
                                text=True, timeout=timeout, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        (output / f"{job['id']}.stdout.log").write_text(result.stdout, encoding="utf-8")
        (output / f"{job['id']}.stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"TruckDrive worker failed for {job['id']}: {result.stderr[-1200:]}")
        source_npz = stage / f"{job['id']}.npz"
        audit = audit_npz(source_npz)
        if not audit["valid"]:
            raise RuntimeError(f"TruckDrive worker produced invalid data: {audit['issues']}")
        for suffix in ("npz", "csv", "json"):
            shutil.move(str(stage / f"{job['id']}.{suffix}"), output / f"{job['id']}.{suffix}")
        accepted = {
            "id": job["id"], "model_id": job["model_id"], "status": "ok",
            "worker_returncode": result.returncode, "worker_timed_out": False,
            "data_verified": True, "samples": audit["steps"],
            "train_eligible": bool(json.loads((output / f"{job['id']}.json").read_text(encoding="utf-8"))["train_eligible"]),
            "wall_time_s": round(time.monotonic() - started, 2),
        }
        json_write(output / f"{job['id']}.accepted.json", accepted)
        manifest.append(accepted)
        json_write(output / "manifest_truckdrive.json", {"config": str(config_path), "runs": manifest})
        shutil.rmtree(stage)
        print(f"[OK {index}/{len(jobs)}] {job['id']} steps={audit['steps']}", flush=True)
    return manifest


def audit_directory(directory):
    files = sorted(Path(directory).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No TruckDrive NPZ files in {directory}")
    results = [audit_npz(path) for path in files]
    for result in results:
        print("[AUDIT]", result)
    if not all(result["valid"] for result in results):
        raise RuntimeError("One or more TruckDrive datasets failed audit")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="TruckDrive Cab/Trailer Koopman data collection")
    parser.add_argument("command", choices=("collect", "worker", "audit"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--job", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    if args.command == "collect":
        collect_batch(cfg, args.config, ROOT, check_only=args.check_only, max_runs=args.max_runs)
    elif args.command == "worker":
        if not args.job or not args.output:
            parser.error("worker requires --job and --output")
        job = json.loads(Path(args.job).read_text(encoding="utf-8"))
        run_worker(cfg, job, args.output, ROOT)
    else:
        directory = resolve_project_path(cfg["batch"]["output_dir"], ROOT)
        audit_directory(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

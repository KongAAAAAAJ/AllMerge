"""Paired four-method closed-loop TruckSim evaluation for platoon motion planning."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import multiprocessing as mp
from contextlib import nullcontext
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

from .metrics import (PROTOCOL, PAPER_PROTOCOL, OPEN_FIELDS, execution_frames, road_progress_coordinates, attach_expert_deviation, stability_flags, summarize_comparison,
                      load_expert_deviation_distribution)
from .reporting import generate_paper_outputs, write_csv, fuel_coverage_warnings

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("trace_k2_fuel", "trace_k2_vt_cpfm", "apollo_em", "transfuser_ar")
EXPERT_METHOD = "expert_polynomial"
SCENARIOS = ("straight", "curved", "merge_in", "merge_out")
SMOKE_TRANSFUSER_AR_CHECKPOINT_SHA256 = "814fcc58eb36d03c296ef058288e324c4b8ea5004634f25eb6eb6fd3a414bf76"
APOLLO_R3_SOURCE_ARCHIVE_SHA256 = "4d06882e139b947a047ccc68983fa717982a789cea8bdfe9d671cd6b332faa42"


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def load_evaluation_config(path):
    filename = resolve_path(path)
    data = yaml.safe_load(filename.read_text(encoding="utf-8"))
    return filename, data["evaluation"]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scenario_class(name):
    from highway_env.envs.scenarios.curved_lane_change_env import CurvedLaneChangeEnv
    from highway_env.envs.scenarios.merge_in_env import MergeInEnv
    from highway_env.envs.scenarios.merge_out_env import MergeOutEnv
    from highway_env.envs.scenarios.straight_lane_change_env import StraightLaneChangeEnv

    return {
        "straight": StraightLaneChangeEnv,
        "curved": CurvedLaneChangeEnv,
        "merge_in": MergeInEnv,
        "merge_out": MergeOutEnv,
    }[name]


def _seeded_one_shot(env_cls, fixed_seed):
    dimensions = yaml.safe_load(
        (ROOT / "configs/data/expert_collection.yaml").read_text(encoding="utf-8")
    )["vehicle_dimensions"]

    class SeededTruckSimEpisode(env_cls):
        def _create_controlled_platoon(self):
            super()._create_controlled_platoon()
            # Apply before native TruckSim replacement, traffic and warmup.
            for vehicle in self.controlled_vehicles:
                vehicle.LENGTH = float(dimensions["length_m"])
                vehicle.WIDTH = float(dimensions["width_m"])
                vehicle.WHEELBASE = float(dimensions["wheelbase_m"])
                vehicle.diagonal = math.hypot(vehicle.LENGTH, vehicle.WIDTH)

        def _is_terminated(self):
            # Compare uses a fixed horizon, not scenario navigation completion.
            return any(vehicle.crashed for vehicle in self.controlled_vehicles)

        def reset(self, *, seed=None, options=None):
            if getattr(self, "_comparative_native_initialized", False):
                raise RuntimeError("A native TruckSim episode cannot reset twice")
            self._comparative_native_initialized = True
            return super().reset(seed=int(fixed_seed), options=options)

    return SeededTruckSimEpisode


def _platoon_spawn_config(defaults, platoon_size):
    traffic = defaults["traffic_randomization"]
    spacing = float(traffic["platoon_spacing"])
    leader_s = float(defaults["platoon_longitudinal"][0])
    leader_speed = float(defaults["initial_controlled_vehicle_speed"][0])
    return {
        "controlled_vehicles": int(platoon_size),
        "platoon_longitudinal": [leader_s - index * spacing for index in range(platoon_size)],
        "initial_controlled_vehicle_speed": [leader_speed] * platoon_size,
        "initial_controlled_vehicle_acc": [0.0] * platoon_size,
    }


def _build_environment_config(scenario, config, checkpoint, jtp_config,
                              physical_cfg, physical_case, *, method="trace_k2_fuel",
                              trajectory_tracking_config=None, platoon_size,
                              duration_s, warmup_steps, copy_dlls, jtp_enabled=True):
    from data_pipeline.expert_collection.trucksim import scenario_trucksim_config

    env_cls = scenario_class(scenario)
    defaults = env_cls.default_config()
    planner = deepcopy(defaults["Planner"])
    planner["state"] = True
    planner["type"] = "Polynomial"
    planner["Diffusion"] = {}
    planner["ApolloEM"] = {"enabled": False}
    planner["TransFuserAR"] = {"enabled": False}
    planner["TrajectoryTracking"] = {
        "enabled": False,
        **dict(trajectory_tracking_config or {}),
    }

    if method in ("trace_k2_fuel", "trace_k2_vt_cpfm"):
        # Keep the existing four-cycle Polynomial warmup unchanged.
        planner["Diffusion"] = {
            "config_yaml": str(config),
            "checkpoint": str(checkpoint),
            "shadow_enabled": True,
            "output_space": "control",
            "jtp_enabled": jtp_enabled,
            "jtp_config": str(jtp_config),
            "jtp_control_execution_enabled": jtp_enabled,
            "nominal_control_execution_enabled": not jtp_enabled,
            "diffusion_execution_enabled": False,
            "diffusion_spline_enabled": False,
        }
    elif method == "apollo_em":
        planner["ApolloEM"] = {
            "enabled": True,
            "config_yaml": str(config),
        }
        planner["TrajectoryTracking"]["enabled"] = True
    elif method == "transfuser_ar":
        if checkpoint is None:
            raise ValueError("TransFuser-AR requires a checkpoint")
        planner["TransFuserAR"] = {
            "enabled": True,
            "checkpoint": str(checkpoint),
            "device": "auto",
        }
        planner["TrajectoryTracking"]["enabled"] = True
    elif method == EXPERT_METHOD:
        pass  # Execute the unchanged Polynomial expert and its native controller.
    else:
        raise ValueError(f"Unknown comparative planning method: {method}")

    planner["ExpertTrajectory"]["enabled"] = method == EXPERT_METHOD
    planner["features"]["anchors"]["enabled"] = False

    overrides = scenario_trucksim_config(
        physical_cfg, physical_case, int(platoon_size), copy_instances=bool(copy_dlls)
    )
    overrides.update(_platoon_spawn_config(defaults, int(platoon_size)))
    overrides["TruckSim"]["payload_kg"] = float(physical_case["payload_kg"])
    overrides["TruckSim"]["road_mu"] = float(physical_case["road_mu"])
    overrides.update(
        Planner=planner,
        duration=float(duration_s),
        offscreen_rendering=True,
    )
    return env_cls, overrides


def _snapshot(env):
    from highway_env.vehicle.koopman.data.processing import ltr_from_fz, to_si

    sign = float(env.config["TruckSim"].get("wheel_compression_sign", 1.0))
    poses, headings, states, ltrs, accels = [], [], [], [], []
    for vehicle in env.controlled_vehicles:
        raw = np.asarray(vehicle.export_array, dtype=np.float64).reshape(1, -1)
        state, _, extra = to_si(
            raw, {"velocity": "km/h", "position": "m", "engine_speed": "rpm"}
        )
        ltr = ltr_from_fz(raw, sign=sign)[0]
        # Native DLLs have independent origins; the vehicle already maps SE(2) to the scene.
        poses.append(np.asarray(vehicle.position, dtype=np.float64).copy())
        headings.append(float(vehicle.heading))
        states.append(state[0])
        ltrs.append(ltr)
        accels.append([extra["ax_mps2"][0], extra["ay_mps2"][0]])
    return (np.asarray(poses, dtype=np.float64),
            np.asarray(headings, dtype=np.float64),
            np.asarray(states, dtype=np.float64),
            np.asarray(ltrs, dtype=np.float64),
            np.asarray(accels, dtype=np.float64))


def _background_positions(env):
    return np.asarray([vehicle.position for vehicle in env.background_vehicles], dtype=np.float64).reshape(-1, 2)


def _vehicle_footprints(vehicles):
    from shapely.geometry import Polygon
    from .video import vehicle_corners

    return [Polygon(vehicle_corners(vehicle)) for vehicle in vehicles]


def _clearance_snapshot(env):
    """Exact rectangular footprint clearance and centre-to-centre platoon spacing."""
    controlled = env.controlled_vehicles
    footprints = _vehicle_footprints(controlled)
    background = _vehicle_footprints(env.background_vehicles)
    pairs = list(itertools.combinations(range(len(controlled)), 2))
    platoon_clearance = min(footprints[i].distance(footprints[j]) for i, j in pairs)
    spacing = min(np.linalg.norm(controlled[i].position - controlled[j].position) for i, j in pairs)
    clearance = min([platoon_clearance] + [a.distance(b) for a in footprints for b in background])
    return float(clearance), float(spacing), float(platoon_clearance)


def _parse_key_value_dirs(items, methods):
    mapping = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected METHOD=PATH mapping, received: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in methods:
            raise ValueError(f"Unknown method key {key!r}; expected one of {methods}")
        mapping[key] = resolve_path(value.strip())
    return mapping


def _road_geometry(env):
    arrays = {}
    metadata = []
    for index, (lane_index, lane) in enumerate(env.road.network.lanes_dict().items()):
        count = max(2, int(math.ceil(float(lane.length) / 2.0)) + 1)
        s_values = np.linspace(0.0, float(lane.length), count)
        center, left, right = [], [], []
        for s in s_values:
            half_width = float(lane.width_at(float(s))) / 2.0
            center.append(lane.position(float(s), 0.0))
            left.append(lane.position(float(s), half_width))
            right.append(lane.position(float(s), -half_width))
        center_key = f"road_lane_{index}_center"
        left_key = f"road_lane_{index}_left"
        right_key = f"road_lane_{index}_right"
        arrays[center_key] = np.asarray(center, dtype=np.float32)
        arrays[left_key] = np.asarray(left, dtype=np.float32)
        arrays[right_key] = np.asarray(right, dtype=np.float32)
        metadata.append({
            "lane_index": [str(value) for value in lane_index], "center_key": center_key,
            "left_key": left_key, "right_key": right_key,
        })
    return metadata, arrays


def _progress_reference(env, metadata, arrays):
    """Fixed task-target centerline, independent of the selected planner/actual lane."""
    start, end, _ = env._initial_lane_index()
    target = int(env.config["scenario"]["target_lane_id"])
    centers = {tuple(row["lane_index"]): arrays[row["center_key"]] for row in metadata}
    reference = [centers[str(start), str(end), str(target)]]
    destination = env._route_destination()
    if destination is not None and destination != end:
        next_lanes = [key for key in centers if key[:2] == (str(end), str(destination))]
        next_key = min(next_lanes, key=lambda key: abs(int(key[2]) - target))
        reference.append(centers[next_key])
    return np.concatenate(reference, axis=0).astype(np.float64)


def _footprint_on_drivable_road(env, vehicle):
    lanes = list(env.road.network.lanes_dict().values())
    heading = float(vehicle.heading)
    direction = np.asarray([np.cos(heading), np.sin(heading)], dtype=np.float64)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    # Same rectangular footprint sampling as Stage A for every method.
    samples = [vehicle.position + a * direction + b * normal
               for a in np.linspace(-vehicle.LENGTH / 2, vehicle.LENGTH / 2, 5)
               for b in (-vehicle.WIDTH / 2, 0.0, vehicle.WIDTH / 2)]
    for point in samples:
        inside = False
        for lane in lanes:
            longitudinal, lateral = lane.local_coordinates(point)
            if (0.0 <= longitudinal <= float(lane.length)
                    and abs(lateral) <= float(lane.width_at(longitudinal)) / 2.0):
                inside = True
                break
        if not inside:
            return False
    return True


def _initial_state_signature(positions, headings, states, ltrs, background,
                             background_speeds, background_headings,
                             background_lane_indices, lane_indices, road_arrays,
                             engine_rpm, throttle_pct):
    payload = {
        "positions": np.round(positions, 6).tolist(),
        "headings": np.round(headings, 7).tolist(),
        "states": np.round(states, 6).tolist(),
        "ltr": np.round(ltrs, 7).tolist(),
        "engine_rpm": np.round(engine_rpm, 3).tolist(),
        "throttle_pct": np.round(throttle_pct, 4).tolist(),
        "background_positions": np.round(background, 6).tolist(),
        "background_speeds": np.round(background_speeds, 6).tolist(),
        "background_headings": np.round(background_headings, 7).tolist(),
        "background_lane_indices": [list(index) for index in background_lane_indices],
        "lane_indices": [list(index) for index in lane_indices],
        "road_geometry": {
            key: np.round(value, 5).tolist() for key, value in sorted(road_arrays.items())
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _target_points_world(features, origins, headings):
    local = np.asarray(features["target_point"], dtype=np.float64)
    c, s = np.cos(headings), np.sin(headings)
    return origins + np.stack((c * local[:, 0] - s * local[:, 1],
                               s * local[:, 0] + c * local[:, 1]), axis=-1)


def _rpm_snapshot(vehicles):
    return np.asarray([
        float(vehicle.export_array[vehicle.signal_map["exports"]["engine_rpm"]])
        for vehicle in vehicles
    ], dtype=np.float64)


def _throttle_snapshot(vehicles):
    return np.asarray([
        float(vehicle.trucksim_inputs[vehicle.signal_map["imports"]["throttle"]])
        for vehicle in vehicles
    ], dtype=np.float64)


def _load_fuel_maps(physical_cfg, env):
    from highway_env.planner.diffusion.config.experiment import project_root
    from highway_env.vehicle.koopman.data.fuel import load_fuel_calibration

    fuel_cfg = physical_cfg["fuel_labels"]
    engine_map_path = physical_cfg["reference_controller"]["engine_map_path"]
    return load_fuel_calibration(
        project_root(), fuel_cfg, engine_map_path,
        env.controlled_vehicles[0].engine_map,
    )


def _validate_fuel_readout(method, fuel_enabled):
    # VT-CPFM selects the training fuel objective, not the execution model's heads.
    if method == "trace_k2_fuel" and not bool(fuel_enabled):
        raise ValueError(f"{method} checkpoint fuel_enabled=False; expected True")


def _validate_model_checkpoint(config_path, checkpoint_path, method, platoon_size):
    from highway_env.planner.diffusion.config.experiment import load_mode_yaml
    from highway_env.planner.diffusion.training.control import load_control_checkpoint

    config = load_mode_yaml(config_path)
    if config["output_space"] != "control":
        raise ValueError(f"{config_path} must use output_space=control")
    model, payload = load_control_checkpoint(checkpoint_path, device="cpu")
    if model.vehicle_model.kind != "koopman_k2":
        raise ValueError(f"{checkpoint_path} does not contain a K2 execution model")
    actual_fuel = bool(model.vehicle_model.koopman.fuel_enabled)
    _validate_fuel_readout(method, actual_fuel)
    if int(payload["platoon_size"]) != int(platoon_size):
        raise ValueError(f"{checkpoint_path} was trained for platoon_size={payload['platoon_size']}")
    if not math.isclose(float(model.ctrl_cfg.dt), 0.1, abs_tol=1e-8):
        raise ValueError("Comparative evaluation requires a 10-Hz control-diffusion checkpoint")
    if int(model.ctrl_cfg.horizon_steps) != 40:
        raise ValueError("Comparative evaluation requires a 4-s / 40-step planning horizon")
    metadata = {
        "model_config": payload["model_config"],
        "control_config": payload["control_config"],
        "anchors_config": payload["anchors_config"],
        "candidate_scoring": config["losses"]["candidate_scoring"],
        "fuel_objective_source": config["losses"]["fuel"]["source"],
        "execution_config": payload["execution_config"],
        "fuel_enabled": actual_fuel,
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }
    del model
    return config, metadata


def _episode_worker(*, method, scenario, seed, physical_case_id, config_path,
                    checkpoint_path, koopman_config, jtp_config, output_dir,
                    platoon_size, duration_s, warmup_steps, group_action,
                    fuel_density_kg_per_l, copy_dlls,
                    trajectory_tracking_config=None, save_video=False, save_scene=False,
                    jtp_enabled=True, runtime_connection=None, runtime_metadata=None):
    from data_pipeline.expert_collection.trucksim import (
        load_collection_config, physical_cases,
    )
    from highway_env.planner.diffusion.config.experiment import resolve_repo_file
    from highway_env.planner.diffusion.projection.config import load_jtp_config
    from highway_env.vehicle.koopman.data.fuel import interval_fuel_labels

    is_trace = method in ("trace_k2_fuel", "trace_k2_vt_cpfm")
    config_path = resolve_repo_file(config_path) if config_path else None
    checkpoint_path = resolve_repo_file(checkpoint_path) if checkpoint_path else None
    koopman_config = resolve_repo_file(koopman_config)
    jtp_config = resolve_repo_file(jtp_config)
    physical_cfg = load_collection_config(koopman_config)
    physical_cases_by_id = {case["model_id"]: case for case in physical_cases(physical_cfg)}
    physical_case = physical_cases_by_id[physical_case_id]
    sim_path, dll_path = Path(physical_case["simfile"]), Path(physical_case["dll"])
    if not sim_path.is_file() or not dll_path.is_file():
        raise FileNotFoundError(f"TruckSim model is missing: {sim_path} / {dll_path}")
    sim_sha256, dll_sha256 = sha256_file(sim_path), sha256_file(dll_path)
    jtp_cfg = load_jtp_config(jtp_config)

    mode_cfg = None
    if is_trace:
        from highway_env.planner.diffusion.config.experiment import load_mode_yaml
        mode_cfg = load_mode_yaml(config_path)
        if mode_cfg["output_space"] != "control":
            raise ValueError(f"{config_path} must use output_space=control")
    elif method == "apollo_em":
        from evaluation.comparative_planning.apollo_em.adapter import ApolloEMRuntime
        # Instantiate once here so configuration and algorithm dependencies fail
        # before the simulation loop, not halfway through an episode.
        apollo_runtime = ApolloEMRuntime({"config_yaml": str(config_path)})
    elif method == "transfuser_ar":
        pass  # Neural runtime is owned by the group process.
    elif method == EXPERT_METHOD:
        pass
    else:
        raise ValueError(f"Unknown comparative planning method: {method}")

    env_cls, overrides = _build_environment_config(
        scenario, config_path, checkpoint_path, jtp_config,
        physical_cfg, physical_case, method=method,
        trajectory_tracking_config=trajectory_tracking_config,
        platoon_size=platoon_size, duration_s=duration_s,
        warmup_steps=warmup_steps, copy_dlls=copy_dlls, jtp_enabled=jtp_enabled,
    )
    seeded_env_cls = _seeded_one_shot(env_cls, seed)
    env = None
    video = None
    if save_video or save_scene:
        overrides.update(offscreen_rendering=True, screen_width=1280, screen_height=720,
                         real_time_rendering=False)
    try:
        env = seeded_env_cls(config=overrides, render_mode="rgb_array" if save_video or save_scene else None)
        vehicles = list(env.controlled_vehicles)
        if not math.isclose(float(env.config["policy_frequency"]), 10.0, abs_tol=1e-8):
            raise ValueError("Comparative evaluation requires a 10-Hz environment policy frequency")
        if len(vehicles) != int(platoon_size):
            raise RuntimeError(f"Expected {platoon_size} controlled TruckSim trucks, got {len(vehicles)}")
        if not all(hasattr(vehicle, "trucksim_model") for vehicle in vehicles):
            raise RuntimeError("Every controlled truck must be backed by a native TruckSim model")

        # Attach the group's inference proxy before timing starts. Every method receives the same
        # four-cycle Polynomial warmup so the paired TruckSim states are identical.
        if is_trace:
            from .inference_worker import RuntimeProxy
            env.diffusion_planner_runtime = RuntimeProxy(runtime_connection, runtime_metadata)
            runtime_model = env.diffusion_planner_runtime.model
            if runtime_model.vehicle_model.kind != "koopman_k2":
                raise ValueError(f"{checkpoint_path} does not contain a K2 execution model")
            _validate_fuel_readout(method, runtime_model.vehicle_model.koopman.fuel_enabled)
            if int(runtime_model.ctrl_cfg.horizon_steps) != 40 or not math.isclose(
                float(runtime_model.ctrl_cfg.dt), 0.1, abs_tol=1e-8
            ):
                raise ValueError("Comparative evaluation requires a 4-s / 40-step, 10-Hz checkpoint")
        elif method == "apollo_em":
            env.apollo_em_runtime = apollo_runtime
        elif method == "transfuser_ar":
            from .inference_worker import RuntimeProxy
            env.transfuser_ar_runtime = RuntimeProxy(runtime_connection, runtime_metadata)

        planner_runtime_config = env.config["Planner"]
        trace_execution_mode = planner_runtime_config["TrajectoryTracking"]["trace_execution_mode"] if is_trace else None
        if method == "apollo_em":
            planner_runtime_config["ApolloEM"]["enabled"] = False
            planner_runtime_config["TrajectoryTracking"]["enabled"] = False
        elif method == "transfuser_ar":
            planner_runtime_config["TransFuserAR"]["enabled"] = False
            planner_runtime_config["TrajectoryTracking"]["enabled"] = False

        call_wall_latency = []
        timing = {key: [] for key in (
            "diffusion_latency_ms", "jtp_latency_ms", "jtp_linearization_ms",
            "jtp_qp_build_ms", "jtp_qp_setup_ms", "jtp_qp_solve_ms", "jtp_validation_ms")}
        original_act = env.action_type.act
        capture_plan = False
        episode_start_time = 0.0
        plan_times, planned_xy, target_points, planning_latency = [], [], [], []
        plan_sources, plan_diagnostics = [], []
        jtp_statuses, jtp_constraint_flags = [], []
        expert_stage_times = []
        if method == EXPERT_METHOD:
            for vehicle in vehicles:
                original_plan = vehicle.polynomial_planning
                def measured_plan(*args, _original=original_plan, **kwargs):
                    start = time.perf_counter()
                    planned = _original(*args, **kwargs)
                    if capture_plan:
                        expert_stage_times.append((time.perf_counter()-start)*1000)
                    return planned
                vehicle.polynomial_planning = measured_plan

        def timed_act(action):
            if not capture_plan:
                return original_act(action)
            origins = np.asarray([vehicle.position for vehicle in vehicles], dtype=np.float64)
            headings_at_plan = np.asarray([vehicle.heading for vehicle in vehicles], dtype=np.float64)
            start = time.perf_counter()
            expert_stage_times.clear()
            result = original_act(action)
            call_wall_latency.append((time.perf_counter() - start) * 1000)
            if is_trace:
                output = env.latest_diffusion_output
                planning_latency.append(float(output["planning_latency_ms"]))
                for key in timing:
                    timing[key].append(float(output[key]))
            elif method == EXPERT_METHOD:
                planning_latency.append(float(sum(expert_stage_times)))
                for key in timing:
                    timing[key].append(0.0)
            else:
                runtime = env.apollo_em_runtime if method == "apollo_em" else env.transfuser_ar_runtime
                planning_latency.append(float(runtime.last_latency_ms))
                for key in timing:
                    timing[key].append(0.0)

            source = [getattr(vehicle, "latest_control_source", None) for vehicle in vehicles]
            expected_prefix = {
                "trace_k2_fuel": "Diffusion-Joint-Trajectory-Projection-Control" if jtp_enabled else "Diffusion-Nominal-Control",
                "trace_k2_vt_cpfm": "Diffusion-Joint-Trajectory-Projection-Control" if jtp_enabled else "Diffusion-Nominal-Control",
                "apollo_em": "Apollo-EM",
                "transfuser_ar": "TransFuser-AR",
                EXPERT_METHOD: "Polynomial",
            }[method]
            if is_trace and trace_execution_mode == "pure_pursuit":
                expected_prefix = "Diffusion-Pure-Pursuit"
            if any(not str(value).startswith(expected_prefix) for value in source):
                raise RuntimeError(
                    f"A post-warmup {method} truck did not execute the expected planner: {source}"
                )
            if method == EXPERT_METHOD:
                local = np.asarray(env.latest_expert_trajectory['future_trajectory_dense'])
                c, s = np.cos(headings_at_plan)[:,None], np.sin(headings_at_plan)[:,None]
                trajectory = np.stack((c*local[...,0]-s*local[...,1],
                                       s*local[...,0]+c*local[...,1]),axis=-1)+origins[:,None]
                env.latest_comparative_trajectory_world = trajectory.astype(np.float32)
            else:
                trajectory = np.asarray(
                    getattr(env, "latest_comparative_trajectory_world", None), dtype=np.float32)
            if trajectory.shape != (int(platoon_size), 40, 2):
                raise RuntimeError(
                    f"Expected common world trajectories [N,40,2], got {trajectory.shape}"
                )
            features = env.latest_planner_features
            if features is None:
                raise RuntimeError(f"{method} did not publish common planner scene features")
            goals_world = _target_points_world(features, origins, headings_at_plan)
            planned_xy.append(trajectory.copy())
            if save_video or save_scene:
                env.viewer.plan_time = float(env.time)
            target_points.append(goals_world.astype(np.float32))
            plan_times.append(max(
                0.0,
                float(env.time) - 1.0 / float(env.config["policy_frequency"]) - episode_start_time
            ))
            plan_sources.append(list(source))
            diagnostics = getattr(env, "latest_comparative_plan_diagnostics", [])
            if is_trace:
                diagnostics = [
                    {**diag, 'platoon': communicated,
                     'online_candidate_scoring': output['online_candidate_scoring']}
                    for diag, communicated in zip(diagnostics, output['platoon_diagnostics'])
                ]
            if is_trace and trace_execution_mode == "pure_pursuit":
                diagnostics = [
                    {**diag, "tracking": dict(vehicle.path["tracking_diagnostics"]),
                     "applied_accel_command_mps2": float(vehicle.action["acceleration"]),
                     "applied_steering_command_rad": float(vehicle.action["steering"]),
                     "projected_first_control": vehicle.latest_diffusion_control_sequence[0].tolist()}
                    for vehicle, diag in zip(vehicles, diagnostics)
                ]
            if method == "apollo_em":
                diagnostics = [
                    {**diag, "tracking": dict(vehicle.path["tracking_diagnostics"]),
                     "applied_accel_command_mps2": float(vehicle.action["acceleration"])}
                    for vehicle, diag in zip(vehicles, diagnostics)
                ]
            plan_diagnostics.append(diagnostics)
            if is_trace:
                jtp_statuses.append(str(getattr(env, "latest_diffusion_jtp_status", "unknown")))
                jtp_constraint_flags.append(all(bool(getattr(
                    vehicle, "latest_diffusion_jtp_projector_constraints_satisfied", False
                )) for vehicle in vehicles))
            return result

        env.action_type.act = timed_act
        if int(warmup_steps) != 4:
            raise ValueError(
                "Comparative evaluation fixes warmup_steps=4 so all methods start planning "
                "from the same post-Polynomial state"
            )
        warmup_duration_s = float(warmup_steps) / float(env.config["policy_frequency"])
        positions0, headings0, states0, ltrs0, accels0 = _snapshot(env)
        background0 = _background_positions(env)
        background_speeds0 = np.asarray([v.speed for v in env.background_vehicles], dtype=np.float64)
        background_headings0 = np.asarray([v.heading for v in env.background_vehicles], dtype=np.float64)
        background_lane_indices0 = [tuple(str(value) for value in v.lane_index)
                                    for v in env.background_vehicles]
        lane_indices0 = [tuple(str(value) for value in vehicle.lane_index)
                         for vehicle in vehicles]
        engine_rpm0 = _rpm_snapshot(vehicles)
        throttle_pct0 = _throttle_snapshot(vehicles)
        road_lane_meta, road_arrays = _road_geometry(env)
        progress_reference = _progress_reference(env, road_lane_meta, road_arrays)
        initial_signature = _initial_state_signature(
            positions0, headings0, states0, ltrs0, background0,
            background_speeds0, background_headings0,
            background_lane_indices0, lane_indices0, road_arrays,
            engine_rpm0, throttle_pct0,
        )
        if float(fuel_density_kg_per_l) <= 0:
            raise ValueError("fuel_density_kg_per_l must be positive")
        torque_map, fuel_map = _load_fuel_maps(physical_cfg, env)
        fuel_rpm_max = float(physical_cfg["fuel_labels"].get("rpm_max", 2500.0))

        time_s = [0.0]
        positions, headings, states, ltrs, accelerations = [positions0], [headings0], [states0], [ltrs0], [accels0]
        background_positions = [background0]
        engine_rpm = [engine_rpm0]
        throttle_pct = []
        clearance_samples = [_clearance_snapshot(env)]
        collision = any(bool(vehicle.crashed) for vehicle in vehicles)
        road_departure = any(not _footprint_on_drivable_road(env, vehicle) for vehicle in vehicles)

        collision_frames = [collision]
        road_departure_frames = [road_departure]

        # Common Polynomial warmup is excluded from method metrics.
        if save_video or save_scene:
            from .video import make_platoon_viewer
            env.viewer = make_platoon_viewer(env)
        if save_video:
            from .video import EpisodeVideo
            video = EpisodeVideo(env, Path(output_dir) / f"seed_{int(seed):03d}.mp4")
            video.capture()
        warmup_terminated = False
        for _ in range(int(warmup_steps)):
            _, _, terminated, truncated, _ = env.step(int(group_action))
            if save_video or save_scene:
                env.viewer.record_state()
            if video is not None:
                video.capture()
            pose, heading, state, ltr, accel = _snapshot(env)
            positions.append(pose)
            headings.append(heading)
            states.append(state)
            ltrs.append(ltr)
            accelerations.append(accel)
            time_s.append(float(env.time) - episode_start_time)
            background_positions.append(_background_positions(env))
            engine_rpm.append(_rpm_snapshot(vehicles))
            throttle_pct.append(_throttle_snapshot(vehicles))
            collision_frames.append(any(bool(vehicle.crashed) for vehicle in vehicles))
            road_departure_frames.append(any(not _footprint_on_drivable_road(env, vehicle) for vehicle in vehicles))
            collision = collision or collision_frames[-1]
            road_departure = road_departure or road_departure_frames[-1]
            clearance_samples.append(_clearance_snapshot(env))
            if terminated or truncated or collision or road_departure:
                warmup_terminated = True
                break

        warmup_steps_completed = len(time_s) - 1
        warmup_duration_s = float(time_s[-1])
        max_total_steps = int(math.ceil(float(duration_s) * float(env.config["policy_frequency"])))
        if max_total_steps <= int(warmup_steps):
            raise ValueError("Episode duration must exceed the common warmup duration")
        if method == "apollo_em":
            planner_runtime_config["ApolloEM"]["enabled"] = True
            planner_runtime_config["TrajectoryTracking"]["enabled"] = True
        elif method == "transfuser_ar":
            planner_runtime_config["TransFuserAR"]["enabled"] = True
            planner_runtime_config["TrajectoryTracking"]["enabled"] = True
        if is_trace and trace_execution_mode == "pure_pursuit":
            planner_runtime_config["TrajectoryTracking"]["enabled"] = True
            planner_runtime_config["Diffusion"]["jtp_control_execution_enabled"] = False
            planner_runtime_config["Diffusion"]["nominal_control_execution_enabled"] = False
        capture_plan = not warmup_terminated
        for _ in range(0 if warmup_terminated else max_total_steps - int(warmup_steps)):
            _, _, terminated, truncated, _ = env.step(int(group_action))
            if save_video or save_scene:
                env.viewer.record_state()
            if video is not None:
                video.capture()
            pose, heading, state, ltr, accel = _snapshot(env)
            positions.append(pose)
            headings.append(heading)
            states.append(state)
            ltrs.append(ltr)
            accelerations.append(accel)
            time_s.append(float(env.time) - episode_start_time)
            background_positions.append(_background_positions(env))
            engine_rpm.append(_rpm_snapshot(vehicles))
            throttle_pct.append(_throttle_snapshot(vehicles))
            collision_frames.append(any(bool(vehicle.crashed) for vehicle in vehicles))
            road_departure_frames.append(any(not _footprint_on_drivable_road(env, vehicle) for vehicle in vehicles))
            collision = collision or collision_frames[-1]
            road_departure = road_departure or road_departure_frames[-1]
            clearance_samples.append(_clearance_snapshot(env))
            if terminated or truncated or collision or road_departure:
                break
        capture_plan = False

        position_array = np.stack(positions, axis=0)
        heading_array = np.stack(headings, axis=0)
        state_array = np.stack(states, axis=0).transpose(1, 0, 2)
        ltr_array = np.stack(ltrs, axis=0).transpose(1, 0)
        accel_array = np.stack(accelerations, axis=0).transpose(1, 0, 2)
        time_array = np.asarray(time_s, dtype=np.float64)
        rpm_array = np.stack(engine_rpm, axis=0)
        throttle_array = np.stack(throttle_pct, axis=0)
        background_array = np.stack(background_positions, axis=0)
        clearance_array = np.asarray(clearance_samples, dtype=np.float64)

        fuel_rate = np.zeros_like(throttle_array, dtype=np.float64)
        fuel_mass = np.zeros_like(throttle_array, dtype=np.float64)
        for vehicle_index in range(int(platoon_size)):
            labels = interval_fuel_labels(
                time_array, rpm_array[:, vehicle_index], throttle_array[:, vehicle_index],
                torque_map, fuel_map, fuel_rpm_max=fuel_rpm_max,
            )
            fuel_rate[:, vehicle_index] = labels["fuel_rate_kgps_raw"]
            fuel_mass[:, vehicle_index] = labels["fuel_mass_kg_raw"]
        stability = stability_flags(
            torch.as_tensor(state_array, dtype=torch.float32),
            torch.as_tensor(ltr_array, dtype=torch.float32),
            torch.full((int(platoon_size),), float(physical_case["payload_kg"])),
            torch.full((int(platoon_size),), float(physical_case["road_mu"])),
            jtp_cfg,
        )
        progress_s = road_progress_coordinates(position_array, progress_reference)
        frames = execution_frames(
            time_s=time_array, position=position_array, states=state_array, ltr=ltr_array,
            accel=accel_array, clearance=clearance_array, collision=collision_frames,
            road_departure=road_departure_frames, stability=stability, fuel_mass=fuel_mass,
            density=float(fuel_density_kg_per_l), warmup_steps=int(warmup_steps),
            latency=planning_latency, progress_s=progress_s,
        )
        full_horizon_completed = len(time_s) - 1 == max_total_steps

        target_point_signature = (
            hashlib.sha256(np.round(np.asarray(target_points[0], dtype=np.float64), 5).tobytes()).hexdigest()
            if target_points else None
        )
        episode_dir = Path(output_dir)
        episode_dir.mkdir(parents=True, exist_ok=True)
        episode_npz = episode_dir / f"seed_{int(seed):03d}.npz"
        plan_diagnostics_json = json.dumps(
            plan_diagnostics, ensure_ascii=False,
            default=lambda value: float(value) if isinstance(value, np.generic) else str(value),
        )
        plan_diagnostics_safe = json.loads(plan_diagnostics_json)
        arrays = {
            "time_s": time_array,
            "position_m": position_array.astype(np.float32),
            "heading_rad": heading_array.astype(np.float32),
            "state_si": state_array.astype(np.float32),
            "progress_reference_xy": progress_reference,
            "road_progress_m": progress_s,
            "ltr": ltr_array.astype(np.float32),
            "background_positions": background_array.astype(np.float32),
            "clearance_m": clearance_array[:, 0].astype(np.float32),
            "platoon_spacing_m": clearance_array[:, 1].astype(np.float32),
            "platoon_clearance_m": clearance_array[:, 2].astype(np.float32),
            "accel_mps2": accel_array.astype(np.float32),
            "initial_background_speeds": background_speeds0.astype(np.float32),
            "initial_background_headings": background_headings0.astype(np.float32),
            "initial_engine_rpm": engine_rpm0.astype(np.float32),
            "initial_throttle_pct": throttle_pct0.astype(np.float32),
            "planned_xy_world": (np.stack(planned_xy, axis=0).astype(np.float32)
                                  if planned_xy else np.empty((0, int(platoon_size), 40, 2), dtype=np.float32)),
            "target_points_world": (np.stack(target_points, axis=0).astype(np.float32)
                                    if target_points else np.empty((0, int(platoon_size), 2), dtype=np.float32)),
            "plan_time_s": np.asarray(plan_times, dtype=np.float32),
            "planning_latency_ms": np.asarray(planning_latency, dtype=np.float32),
            "planning_call_wall_ms": np.asarray(call_wall_latency, dtype=np.float64),
            **{key: np.asarray(values, dtype=np.float64) for key, values in timing.items()},
            "plan_sources": np.asarray(json.dumps(plan_sources, ensure_ascii=False)),
            "plan_diagnostics_json": np.asarray(plan_diagnostics_json),
            "jtp_status": np.asarray(jtp_statuses, dtype="U64"),
            "jtp_constraints_satisfied": np.asarray(jtp_constraint_flags, dtype=bool),
            "engine_rpm": rpm_array.astype(np.float32),
            "throttle_pct": throttle_array.astype(np.float32),
            "fuel_rate_kgps": fuel_rate.astype(np.float32),
            "fuel_mass_kg": fuel_mass.astype(np.float32),
            "collision_frame": np.asarray(collision_frames, dtype=bool),
            "road_departure_frame": np.asarray(road_departure_frames, dtype=bool),
            **{"stability_" + key: value.cpu().numpy() for key, value in stability.items()},
            "road_lane_meta": np.asarray(json.dumps(road_lane_meta)),
            "initial_background_lane_indices": np.asarray(json.dumps(background_lane_indices0)),
            **road_arrays,
        }
        np.savez_compressed(episode_npz, **arrays)
        result = {
            "method": method,
            "scenario": scenario,
            "seed": int(seed),
            "physical_case": physical_case_id,
            "payload_kg": float(physical_case["payload_kg"]),
            "road_mu": float(physical_case["road_mu"]),
            "vehicle_dimensions": [
                {"length_m": float(v.LENGTH), "width_m": float(v.WIDTH),
                 "wheelbase_m": float(v.WHEELBASE)} for v in vehicles
            ],
            "status": "complete",
            "evaluation_protocol": PROTOCOL,
            "trace_execution_mode": trace_execution_mode,
            "full_horizon_completed": full_horizon_completed,
            "requested_duration_s": float(duration_s),
            "collision": bool(collision),
            "road_departure": bool(road_departure),
            "frames": frames,
            "expected_frames": max_total_steps - int(warmup_steps),
            "planning_latency_ms": [float(value) for value in planning_latency],
            "planning_call_wall_ms": call_wall_latency,
            **timing,
            "jtp_enabled": bool(is_trace and jtp_enabled),
            "latency_definition": "planner_compute_excluding_ipc_features_and_execution",
            "planning_calls": len(planning_latency),
            "planner_source": method,
            "plan_sources": plan_sources,
            "planner_diagnostics": plan_diagnostics_safe,
            "jtp_status_counts": {
                status: int(jtp_statuses.count(status)) for status in sorted(set(jtp_statuses))
            },
            "jtp_constraints_satisfied_fraction": (float(np.mean(jtp_constraint_flags))
                                                   if is_trace and jtp_enabled and jtp_constraint_flags else None),
            "warmup_steps": int(warmup_steps),
            "warmup_steps_completed": int(warmup_steps_completed),
            "warmup_duration_s": warmup_duration_s,
            "planning_start_time_s": warmup_duration_s,
            "evaluation_duration_s": float(time_array[-1]),
            "initial_state_signature": initial_signature,
            "target_point_signature": target_point_signature,
            "physical_sim_sha256": sim_sha256,
            "physical_dll_sha256": dll_sha256,
            "checkpoint_sha256": sha256_file(checkpoint_path) if checkpoint_path is not None else None,
            "planner_config_sha256": sha256_file(config_path) if config_path is not None else None,
            "fuel_density_kg_per_l": float(fuel_density_kg_per_l),
            "fuel_source": "TruckSim-calibrated FuelRate map evaluated from measured engine RPM and applied throttle",
            "episode_npz": str(episode_npz.resolve()),
        }
        episode_json = episode_dir / f"seed_{int(seed):03d}.json"
        result["scene_image_path"] = None
        if save_scene:
            from PIL import Image
            image_path = episode_json.with_suffix(".png")
            try:
                frame = env.render()
                Image.fromarray(env.viewer.scene_image(frame)).save(image_path)
            finally:
                env.enable_auto_render = False
            result["scene_image_path"] = str(image_path.resolve())
        result.update(video.finish() if video is not None else {
            "video_path": None, "video_fps": None, "video_frame_count": 0,
        })
        episode_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EPISODE DONE] {method} {physical_case_id} {scenario} seed={seed} full_horizon={full_horizon_completed}", flush=True)
        return result
    finally:
        try:
            if video is not None:
                video.abort()
        finally:
            if env is not None:
                env.close()


def _expert_spec():
    config = ROOT / 'configs/data/expert_collection.yaml'
    return dict(label='Polynomial Expert', config=config, checkpoint=None,
        metadata=dict(checkpoint_sha256=None, config_sha256=sha256_file(config),
                      fuel_enabled=None, planner_type='polynomial_expert_native_controller'))


def _method_specs(eval_cfg, checkpoint_overrides, methods=METHODS):
    """Validate each registered planner and return its runtime artifacts."""
    specs = {}
    trace_reference = None
    candidate_scoring_reference = None

    for method in methods:
        if method == EXPERT_METHOD:
            specs[method] = _expert_spec()
            continue
        method_cfg = eval_cfg["methods"][method]
        config_path = resolve_path(method_cfg["config"])
        if not config_path.is_file():
            raise FileNotFoundError(f"{method} configuration is missing: {config_path}")
        checkpoint = checkpoint_overrides.get(method)
        if checkpoint is None:
            checkpoint = method_cfg.get("checkpoint")
        checkpoint = resolve_path(checkpoint) if checkpoint else None
        metadata = {
            "checkpoint_sha256": None,
            "config_sha256": sha256_file(config_path),
            "fuel_enabled": None,
            "planner_type": method,
        }

        if method in ("trace_k2_fuel", "trace_k2_vt_cpfm"):
            from highway_env.planner.diffusion.config.experiment import load_mode_yaml

            if checkpoint is None:
                mode_cfg = load_mode_yaml(config_path)
                checkpoint = resolve_path(
                    Path(mode_cfg["training"]["output_dir"]) / "best.pt"
                )
            mode_cfg, trace_metadata = _validate_model_checkpoint(
                config_path, checkpoint, method, int(eval_cfg["platoon_size"])
            )
            metadata.update(trace_metadata)
            metadata["config_sha256"] = sha256_file(config_path)
            metadata["planner_type"] = "trace_control_diffusion"
            current_scoring = mode_cfg["losses"]["candidate_scoring"]
            if candidate_scoring_reference is None:
                candidate_scoring_reference = current_scoring
            elif current_scoring != candidate_scoring_reference:
                raise ValueError(
                    "The TRACE variants must share the same online candidate-scoring configuration"
                )
            comparable = {
                "model_config": trace_metadata["model_config"],
                "control_config": trace_metadata["control_config"],
                "anchors_config": trace_metadata["anchors_config"],
            }
            if trace_reference is None:
                trace_reference = comparable
            elif comparable != trace_reference:
                raise ValueError(
                    "The two TRACE variants must share model, control and anchor configurations"
                )

        elif method == "apollo_em":
            from evaluation.comparative_planning.apollo_em.adapter import load_apollo_em_config
            from evaluation.comparative_planning.apollo_em.planner import ApolloEMPlanner

            apollo_cfg = load_apollo_em_config(config_path)
            planner = ApolloEMPlanner(apollo_cfg)
            if not math.isclose(float(planner.horizon_s), 4.0, abs_tol=1e-8):
                raise ValueError("Apollo EM must use the shared 4-s planning horizon")
            if not math.isclose(float(planner.output_dt_s), 0.1, abs_tol=1e-8):
                raise ValueError("Apollo EM must use the shared 10-Hz trajectory output")
            metadata.update({
                "planner_type": "apollo_em_dp_path_dp_st_qp_spline_st",
                "config_sha256": sha256_file(config_path),
                "algorithm_source": "Apollo Release 3.0 adapted DP path / DP ST / QP spline ST",
                "algorithm_source_archive_sha256": APOLLO_R3_SOURCE_ARCHIVE_SHA256,
                "checkpoint_sha256": None,
                "fuel_enabled": None,
            })

        elif method == "transfuser_ar":
            from highway_env.planner.transfuser_ar.checkpoint import load_checkpoint
            from highway_env.planner.transfuser_ar.runtime import TransFuserARRuntime

            if checkpoint is None:
                raise ValueError(
                    "TransFuser-AR requires methods.transfuser_ar.checkpoint or "
                    "--checkpoint-transfuser-ar"
                )
            if not checkpoint.is_file():
                raise FileNotFoundError(f"TransFuser-AR checkpoint is missing: {checkpoint}")
            payload = load_checkpoint(checkpoint, device="cpu")
            ar_cfg = payload["ar_config"]
            expected_ar = {
                "prediction_steps": 8,
                "sparse_dt": 0.5,
                "horizon_s": 4.0,
                "dense_dt": 0.1,
            }
            for key, expected in expected_ar.items():
                actual = ar_cfg.get(key)
                if isinstance(expected, float):
                    valid = math.isclose(float(actual), expected, abs_tol=1e-8)
                else:
                    valid = int(actual) == expected
                if not valid:
                    raise ValueError(
                        f"TransFuser-AR checkpoint {key}={actual}, expected {expected}"
                    )
            expected_scene = {
                "ego_dim": 14,
                "agent_dim": 11,
                "map_dim": 10,
                "max_agents": 16,
                "max_map_polylines": 8,
                "map_points": 32,
                "d_model": 128,
                "horizon_steps": 8,
                "trajectory_dt": 0.5,
            }
            for key, expected in expected_scene.items():
                actual = payload["scene_config"].get(key)
                if isinstance(expected, float):
                    valid = math.isclose(float(actual), expected, abs_tol=1e-8)
                else:
                    valid = int(actual) == expected
                if not valid:
                    raise ValueError(
                        f"TransFuser-AR scene_config {key}={actual}, expected {expected}"
                    )
            if payload.get("data_source") != "trucksim":
                raise ValueError("TransFuser-AR must use the shared TruckSim expert data source")
            if payload.get("trajectory_source") != "trucksim_closed_loop":
                raise ValueError("TransFuser-AR must use TruckSim closed-loop expert trajectories")
            # Strict state-dict loading is part of validation, not deferred to
            # the first live planning cycle.
            runtime = TransFuserARRuntime(checkpoint, device="cpu")
            checkpoint_hash = sha256_file(checkpoint)
            metadata.update({
                "planner_type": "transfuser_ar_gru_waypoint",
                "checkpoint_sha256": checkpoint_hash,
                "is_smoke_checkpoint": checkpoint_hash == SMOKE_TRANSFUSER_AR_CHECKPOINT_SHA256,
                "checkpoint_epoch": int(payload["epoch"]),
                "checkpoint_best_epoch": int(payload.get("best_epoch", payload["epoch"])),
                "checkpoint_best_val_loss": payload.get("best_val_loss"),
                "train_metrics": payload.get("train_metrics", {}),
                "val_metrics": payload.get("val_metrics", {}),
                "data_source": payload.get("data_source"),
                "trajectory_source": payload.get("trajectory_source"),
                "scene_backbone_init_sha256": payload.get("scene_backbone_init_sha256"),
                "scene_config": payload["scene_config"],
                "ar_config": payload["ar_config"],
                "device_validation": str(runtime.device),
            })
            del runtime

        else:
            raise ValueError(f"Unknown comparative planning method: {method}")

        specs[method] = {
            "config": config_path,
            "checkpoint": checkpoint,
            "label": method_cfg["label"],
            "metadata": metadata,
        }

    return specs




def _validate_smoke_checkpoint_usage(method_specs, episodes):
    """Keep the two-epoch uploaded checkpoint confined to pipeline smoke runs."""
    is_smoke = bool(
        method_specs.get("transfuser_ar", {})
        .get("metadata", {})
        .get("is_smoke_checkpoint", False)
    )
    if is_smoke and int(episodes) > 1:
        raise ValueError(
            "The configured TransFuser-AR checkpoint is the two-epoch Smoke Train artifact. "
            "It is restricted to one episode per scenario for pipeline validation. "
            "Replace it with the converged checkpoint from configs/train/transfuser_ar.yaml "
            "before formal comparative evaluation."
        )


def _validate_paired_rows(rows, methods, physical_cases, scenarios, seeds):
    lookup = {
        (row["physical_case"], row["scenario"], int(row["seed"]), row["method"]): row
        for row in rows
    }
    for case, scenario, seed in itertools.product(physical_cases, scenarios, seeds):
        initial_signatures = []
        target_signatures = []
        physical_signatures = []
        for method in methods:
            row = lookup[(case, scenario, int(seed), method)]
            initial_signatures.append(row["initial_state_signature"])
            if row["planning_calls"]:
                target_signatures.append(row["target_point_signature"])
            physical_signatures.append(json.dumps([row["physical_sim_sha256"], row["physical_dll_sha256"],
                                                   row["vehicle_dimensions"], row["requested_duration_s"],
                                                   row["payload_kg"], row["road_mu"]], sort_keys=True))
        if len(set(physical_signatures)) != 1:
            raise RuntimeError(f"Paired physical settings differ for {case}/{scenario}/seed{seed}")
        if len(set(initial_signatures)) != 1:
            raise RuntimeError(
                f"Paired initial states differ for {case}/{scenario}/seed{seed}: {initial_signatures}"
            )
        if len(set(target_signatures)) > 1:
            raise RuntimeError(
                f"Paired planner target points differ for {case}/{scenario}/seed{seed}: {target_signatures}"
            )


def _load_rows(output_dir, methods, physical_cases, scenarios, seeds):
    rows = []
    for method, case, scenario, seed in itertools.product(methods, physical_cases, scenarios, seeds):
        filename = Path(output_dir) / "episodes" / method / case / scenario / f"seed_{int(seed):03d}.json"
        row = json.loads(filename.read_text(encoding="utf-8"))
        if row.get("evaluation_protocol") != PROTOCOL:
            raise ValueError(f"Old evaluation protocol: rerun {filename}; V3 requires per-frame road progress and execution-mode metadata.")
        rows.append(row)
    return rows


def _write_outputs(rows, *, output_dir, methods, scenarios, physical_cases,
                   primary_case, representative_scenarios, figure_seed,
                   method_labels, manifest, expert_open_loop_dirs=None):
    output_dir = Path(output_dir)
    paper_dir = output_dir / "paper_results"
    paper_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "episodes.csv", [{k: v for k, v in row.items() if k != "frames"} for row in rows])
    summary = summarize_comparison(
        rows, methods=methods, scenarios=scenarios,
        primary_case=primary_case, payload_cases=physical_cases,
    )
    identity = ("method", "physical_case", "scenario", "seed", "frame_index")
    paired_keys = {tuple(f[k] for k in identity) for f in summary["safety_distribution"]}
    fuel_keys = {tuple(f[k] for k in identity) for f in summary["fuel_distribution"]}
    frame_rows = [dict(method=r["method"], physical_case=r["physical_case"],
                       scenario=r["scenario"], seed=r["seed"], **f) for r in rows for f in r["frames"]]
    for frame in frame_rows:
        key = tuple(frame[k] for k in identity)
        frame["paired_frame"] = key in paired_keys
        frame["paired_fuel_frame"] = key in fuel_keys
    write_csv(output_dir / "frames.csv", frame_rows)
    manifest.update(representative_scenarios=representative_scenarios,
                    figure_selection="Preselected scenarios in supplied order, independent of planner performance")
    fuel_warnings = fuel_coverage_warnings(summary, method_labels)
    for message in fuel_warnings:
        print(f"[WARNING] {message}", flush=True)
    attach_expert_deviation(summary, load_expert_deviation_distribution(
        expert_open_loop_dirs or {}, methods, run_manifest=manifest
    ))
    manifest['paper_protocol'] = PAPER_PROTOCOL
    write_csv(paper_dir / "closed_loop_metrics.csv", [dict(method=m, physical_case=c, **v)
        for c, method_map in summary["closed_loop_case_overall"].items() for m,v in method_map.items()])
    write_csv(paper_dir / "closed_loop_scenario_metrics.csv", [dict(method=m, physical_case=c, scenario=scene, **v)
        for c, method_map in summary["closed_loop_case_scenario_metrics"].items()
        for m, scene_map in method_map.items() for scene,v in scene_map.items()])
    write_csv(paper_dir / "open_loop_metrics.csv", [dict(method=m, physical_case=c, **{k:v[k] for k in
        (*OPEN_FIELDS, "p95_latency_ms", "expert_samples", "open_loop_frames")})
        for c, method_map in summary["case_overall"].items() for m,v in method_map.items()])
    write_csv(paper_dir / "open_loop_scenario_metrics.csv", [dict(method=m, physical_case=c, scenario=scene, **{k:v[k] for k in
        (*OPEN_FIELDS, "p95_latency_ms", "expert_samples", "open_loop_frames")})
        for c, method_map in summary["case_scenario_metrics"].items()
        for m, scene_map in method_map.items() for scene,v in scene_map.items()])
    (paper_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paper_rows = []
    scenario_rows = []
    for method in methods:
        row = {"method": method, "method_label": method_labels[method], **summary["overall"][method]}
        paper_rows.append(row)
        for scenario in scenarios:
            scenario_rows.append({
                "method": method, "method_label": method_labels[method],
                "scenario": scenario, **summary["scenario_metrics"][method][scenario],
            })
    write_csv(paper_dir / "paper_metrics.csv", paper_rows)
    write_csv(paper_dir / "scenario_metrics.csv", scenario_rows)
    write_csv(paper_dir / "payload_metrics.csv", [dict(method=m, physical_case=c, **v)
        for c, method_map in summary["case_overall"].items() for m, v in method_map.items()])
    write_csv(paper_dir / "payload_scenario_metrics.csv", [dict(method=m, physical_case=c, scenario=s, **v)
        for c, method_map in summary["case_scenario_metrics"].items()
        for m, scene_map in method_map.items() for s, v in scene_map.items()])
    generate_paper_outputs(
        summary, method_labels, representative_scenarios,
        int(figure_seed), paper_dir,
    )
    lines = [
        "# Comparative Platoon Motion Planning Evaluation",
        "",
        f"Primary physical case: `{primary_case}`.",
        f"Registered scenarios: {', '.join(scenarios)}.",
        f"Payload cases: {', '.join(physical_cases)}.",
        f"TRACE JTP enabled: {manifest.get('jtp_enabled', 'not specified')}.",
        "",
        "Latency measures pure planner compute, excluding IPC, feature construction and control execution; it is not directly comparable to the earlier full-call latency.",
        "## Overall results",
        "",
        "| Method | ADE OL (m) | FDE OL (m) | CFR OL (%) | Center RDFR OL (%) | CSVFR CL (%) | Total fuel CL (L) | Per-truck FC CL (L/100 km) | Average velocity OL (m/s) | Progress speed OL (m/s) | Travel distance OL (m) | P95 latency OL (ms) |",
        "|---|" + "---:|" * 11,
    ]
    for method in methods:
        value = summary["overall"][method]
        cells = [value[key] for key in (
            "ade_m", "fde_m", "cfr_pct", "rdfr_pct", "csvfr_pct",
            "total_fuel_l", "per_truck_fc_l_per_100km", "mean_speed_mps",
            "mean_longitudinal_progress_speed_mps", "travel_distance_m", "p95_latency_ms",
        )]
        lines.append("| " + method_labels[method] + " | " + " | ".join(
            "--" if item is None else f"{item:.3f}" for item in cells
        ) + " |")
    lines.extend([
        "",
        "Main table: ADE/FDE, CFR, center RDFR, planned speed/progress/distance and latency use paired independent expert-state open-loop samples, all 40 future nodes. Collision uses actual recorded background futures and predicted platoon poses. No future truth enters planning. Footprint RDFR and external/internal CFR are also saved. CSVFR and fuel/FC use matched post-warmup TruckSim execution frames. Missing open-loop results remain unavailable, never replaced with closed-loop metrics.",
        *fuel_warnings,
        "Open-loop rates and accuracy/efficiency use pooled paired expert samples (equal 40-node horizon); latency pools one three-truck planner call per sample. Closed-loop CSVFR is a scenario-macro average. Fuel is summed on common valid intervals; FC is integrated per truck. No unexecuted frame is imputed.",
        "Fuel mass is integrated from the TruckSim-calibrated FuelRate map using measured engine speed and the applied throttle command, then converted with the configured diesel density.",
        "The common Polynomial warmup is excluded from all method metrics.",
        "TRACE online candidate scoring uses normalized fuel/progress utility with shared configured weights; each variant uses its own trained fuel objective source. Platoon selection proceeds front-to-rear using communicated post-JTP intentions.",
        "Apollo EM and TransFuser-AR use the shared Pure Pursuit/speed tracker. TRACE execution mode: " + str(manifest.get("trajectory_tracking", {}).get("trace_execution_mode", "direct_control")) + ".",
        "ADE/FDE use the final selected trajectory (post-JTP for TRACE) against the same actual expert future. Speed is the common position finite difference; travel distance is mean per truck per complete 4-s plan; progress speed uses the fixed scenario target-route arc coordinate.",
        "Closed-loop execution retains the original collision/footprint-road-departure termination rules and coverage diagnostics. Center RDFR is the formal open-loop road metric. Open-loop plans are never truncated after predicted risk.",
        "The source of each main-table column is fixed by the V4 protocol. Open-loop runs: " + str(summary["expert_deviation_distribution"]["available"]) + ".",
        "",
        "## Closed-loop observed frames and coverage (primary case)",
        "",
        "| Method | Observed CFR (%) | Observed RDFR (%) | Observed CSVFR (%) | Observed coverage (%) | Paired coverage (%) |",
        "|---|---:|---:|---:|---:|---:|",
        *["| " + method_labels[m] + " | " + " | ".join(
            "--" if v is None else f"{v:.3f}" for v in [summary["overall"][m][k] for k in
            ("observed_cfr_pct", "observed_rdfr_pct", "observed_csvfr_pct", "observed_frame_coverage_pct", "paired_frame_coverage_pct")]) + " |" for m in methods],
        "",
        "Closed-loop coverage columns are percentages; paired windows censor later events. Observed collision/departure are diagnostic terminal-frame frequencies, not the open-loop safety metrics in the main table.",
        "",
        "## Generated artifacts",
        "",
        "- `planning_comparison_table.tex`",
        *[f"- `figures/planning_comparison_{suffix}.pdf`" for suffix, group in (
            ("trace", ("trace_k2_fuel", "trace_k2_vt_cpfm")),
            ("baselines", ("apollo_em", "transfuser_ar")),
        ) if any(method in methods for method in group)],
        "- `figures/fuel_economy_distribution.pdf`",
        "- `figures/chassis_stability_distribution.pdf`",
        "- `figures/safety_distribution.pdf`",
        "- `figures/efficiency_distribution.pdf`",
        "- `figures/ride_comfort_distribution.pdf`",
        "- `figures/expert_trajectory_deviation_distribution.pdf`",
        "- `figures/planning_latency_distribution.pdf`",
    ])
    (paper_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[COMPARATIVE EVALUATION DONE] {paper_dir}", flush=True)


def _run_check(eval_cfg, method_specs, scenarios, physical_cases, koopman_config, jtp_config):
    from data_pipeline.expert_collection.trucksim import load_collection_config, physical_cases as list_physical_cases
    from highway_env.planner.diffusion.config.experiment import resolve_repo_file
    from highway_env.planner.diffusion.projection.config import load_jtp_config
    from highway_env.vehicle.trucksim_dynamics import load_engine_map
    from highway_env.vehicle.koopman.data.fuel import load_fuel_calibration
    from highway_env.planner.diffusion.config.experiment import project_root

    physical_cfg = load_collection_config(resolve_repo_file(koopman_config))
    cases = {case["model_id"]: case for case in list_physical_cases(physical_cfg)}
    selected = [cases[case] for case in physical_cases]
    for case in selected:
        if not Path(case["simfile"]).is_file() or not Path(case["dll"]).is_file():
            raise FileNotFoundError(f"TruckSim .sim/.dll missing for {case['model_id']}: {case['simfile']} / {case['dll']}")
    load_jtp_config(resolve_repo_file(jtp_config))
    engine_map = load_engine_map(physical_cfg["reference_controller"])
    load_fuel_calibration(
        project_root(), physical_cfg["fuel_labels"],
        physical_cfg["reference_controller"]["engine_map_path"], engine_map,
    )
    for method, spec in method_specs.items():
        print(
            f"[CHECK] {method}: config={spec['config']} "
            f"checkpoint={spec['checkpoint']} "
            f"checkpoint_sha256={spec['metadata'].get('checkpoint_sha256')} "
            f"planner={spec['metadata'].get('planner_type')}"
        )
    print(json.dumps({
        "methods": {method: str(spec["checkpoint"]) for method, spec in method_specs.items()},
        "scenarios": scenarios,
        "physical_cases": physical_cases,
        "episodes_per_scenario": int(eval_cfg["episodes_per_scenario"]),
        "warmup_steps": int(eval_cfg["warmup_steps"]),
        "duration_s": float(eval_cfg["duration_s"]),
        "platoon_size": int(eval_cfg["platoon_size"]),
        "trajectory_tracking": eval_cfg.get("trajectory_tracking", {}),
        "jtp_config": str(resolve_repo_file(jtp_config)),
        "koopman_config": str(resolve_repo_file(koopman_config)),
    }, indent=2, ensure_ascii=False))


def _write_expert_reference(rows, *, output_dir, methods, scenarios, physical_cases,
                            primary_case, method_labels, manifest):
    from .reporting import write_paper_table
    destination = Path(output_dir) / 'expert_reference'
    destination.mkdir(parents=True, exist_ok=True)
    summary = summarize_comparison(rows, methods=methods, scenarios=scenarios,
        primary_case=primary_case, payload_cases=physical_cases)
    expert_only = summarize_comparison([r for r in rows if r['method']==EXPERT_METHOD],
        methods=[EXPERT_METHOD], scenarios=scenarios, primary_case=primary_case,
        payload_cases=physical_cases)
    for name, data in [('comparison_summary',summary),('expert_only_summary',expert_only),
                       ('run_manifest',manifest)]:
        (destination / (name+'.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(destination/'paper_metrics.csv',[
        dict(method=m,method_label=method_labels[m],**summary['overall'][m]) for m in methods])
    write_csv(destination/'scenario_metrics.csv',[
        dict(method=m,method_label=method_labels[m],scenario=s,**summary['scenario_metrics'][m][s])
        for m in methods for s in scenarios])
    write_paper_table(summary,method_labels,destination)
    (destination/'README.md').write_text(
        'Polynomial expert uses the unchanged data-collection planner and native controller.\n'
        'Scenario, seed, physical model, warmup, horizon and termination rules match the evaluated methods.\n'
        'Expert latency sums Polynomial planning calls and excludes control execution.\n'
        'comparison_summary uses common valid post-warmup frames across all methods listed here.\n'
        'expert_only_summary uses the expert own observed frames; its paired window may differ.\n'
        'The four-method paper results are paired independently of the expert.\n'
        'A good rollout reference does not certify the quality of all historical training labels.\n',encoding='utf-8')


def _parent_run(args, eval_cfg, method_specs, expert_open_loop_dirs):
    comparison_methods = tuple(m for m in method_specs if m != EXPERT_METHOD)
    method_specs = {**method_specs, EXPERT_METHOD: _expert_spec()}
    methods = tuple(method_specs)
    scenarios = [item.strip() for item in (args.scenarios or ",".join(eval_cfg["scenarios"])).split(",") if item.strip()]
    representative_scenarios = [
        item.strip() for item in (args.figure_scenarios or ",".join(scenarios)).split(",") if item.strip()
    ]
    if not set(representative_scenarios).issubset(set(scenarios)):
        raise ValueError("Representative figure scenarios must be included in the evaluation scenarios")
    physical_cases = [item.strip() for item in (args.physical_cases or ",".join(eval_cfg["payload_physical_cases"])).split(",") if item.strip()]
    episodes = int(args.episodes if args.episodes is not None else eval_cfg["episodes_per_scenario"])
    seed_start = int(args.seed_start if args.seed_start is not None else eval_cfg["seed_start"])
    seeds = list(range(seed_start, seed_start + episodes))
    figure_seed = int(args.figure_seed if args.figure_seed is not None else eval_cfg["figure_seed"])
    if figure_seed not in seeds:
        raise ValueError("figure_seed must be included in the evaluation seeds")
    output_dir = resolve_path(args.output_dir or eval_cfg["output_dir"])
    primary_case = eval_cfg["primary_physical_case"]
    if primary_case not in physical_cases:
        raise ValueError("primary_physical_case must be included in payload_physical_cases")
    if int(eval_cfg["platoon_size"]) < 2:
        raise ValueError("Platoon comparison requires at least two trucks")
    if not set(scenarios).issubset(set(SCENARIOS)):
        raise ValueError(f"Unknown scenario. Registered scenarios: {SCENARIOS}")
    if episodes < 1:
        raise ValueError("episodes must be positive")
    _validate_smoke_checkpoint_usage(
        method_specs, episodes
    )
    warmup_steps = int(
        args.warmup_steps if args.warmup_steps is not None else eval_cfg["warmup_steps"]
    )
    if warmup_steps != 4:
        raise ValueError("The paired comparison protocol fixes warmup_steps=4")
    duration_s = float(
        args.duration if args.duration is not None else eval_cfg["duration_s"]
    )
    if duration_s <= warmup_steps / 10.0:
        raise ValueError("Episode duration must exceed the 0.4-s common warmup")
    tracking_cfg = dict(eval_cfg["trajectory_tracking"])
    if tracking_cfg["trace_execution_mode"] not in ("direct_control", "pure_pursuit"):
        raise ValueError("trace_execution_mode must be direct_control or pure_pursuit")
    if float(tracking_cfg.get("lookahead_distance_m", 12.0)) <= 0.0:
        raise ValueError("trajectory_tracking.lookahead_distance_m must be positive")
    if float(tracking_cfg.get("speed_preview_s", 0.2)) < 0.0:
        raise ValueError("trajectory_tracking.speed_preview_s must be nonnegative")

    if args.check_only:
        print(f"[CHECK] TRACE JTP enabled: {args.jtp}", flush=True)
        check_cfg = dict(eval_cfg, episodes_per_scenario=episodes,
                         duration_s=duration_s, warmup_steps=warmup_steps)
        _run_check(
            check_cfg, method_specs, scenarios, physical_cases,
            eval_cfg["koopman_config"], eval_cfg["jtp_config"],
        )
        print("[CHECK OK] Selected planner configurations/checkpoints, paired TruckSim models and fuel calibration are valid.")
        return 0

    print(f"[EVALUATION] {len(methods)} methods x {len(physical_cases)} physical cases x "
          f"{len(scenarios)} scenarios x {episodes} seeds = "
          f"{len(methods) * len(physical_cases) * len(scenarios) * episodes} episodes; "
          f"save_video={args.save_video}", flush=True)
    if args.aggregate_only:
        rows = _load_rows(output_dir, methods, physical_cases, scenarios, seeds)
        saved_manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if saved_manifest["trajectory_tracking"] != tracking_cfg or saved_manifest["jtp_enabled"] != args.jtp:
            raise ValueError("Aggregate-only must use the original execution and JTP settings")
        for method in methods:
            if saved_manifest["methods"][method]["checkpoint_sha256"] != method_specs[method]["metadata"].get("checkpoint_sha256") or saved_manifest["methods"][method]["config_sha256"] != method_specs[method]["metadata"].get("config_sha256"):
                raise ValueError(f"Aggregate-only model identity changed: {method}")
    else:
        from .inference_worker import inference_group, run_episode
        ctx = mp.get_context("spawn")
        for method, case in itertools.product(methods, physical_cases):
            spec = method_specs[method]
            group = (nullcontext((None, None)) if method in ("apollo_em", EXPERT_METHOD) else
                     inference_group(method, str(spec["config"]), str(spec["checkpoint"]),
                                     str(resolve_path(eval_cfg["jtp_config"])), args.jtp))
            with group as (connection, metadata):
                for scenario, seed in itertools.product(scenarios, seeds):
                    print(f"[RUN] {method} {case} {scenario} seed={seed} jtp={args.jtp}", flush=True)
                    run_episode(ctx, dict(
                        method=method, scenario=scenario, seed=seed, physical_case_id=case,
                        config_path=str(spec["config"]), checkpoint_path=spec["checkpoint"],
                        koopman_config=eval_cfg["koopman_config"], jtp_config=eval_cfg["jtp_config"],
                        output_dir=output_dir / "episodes" / method / case / scenario,
                        platoon_size=int(eval_cfg["platoon_size"]), duration_s=duration_s,
                        warmup_steps=warmup_steps,
                        group_action=int(args.group_action if args.group_action is not None else eval_cfg["group_action"]),
                        fuel_density_kg_per_l=float(eval_cfg["fuel_density_kg_per_l"]),
                        copy_dlls=bool(eval_cfg.get("copy_dlls", True)),
                        trajectory_tracking_config=tracking_cfg, save_video=args.save_video,
                        save_scene=case == primary_case and seed == figure_seed, jtp_enabled=args.jtp,
                    ), connection, metadata)
        rows = _load_rows(output_dir, methods, physical_cases, scenarios, seeds)

    for row in rows:
        metadata = method_specs[row["method"]]["metadata"]
        if (row["checkpoint_sha256"] != metadata["checkpoint_sha256"]
                or row["planner_config_sha256"] != metadata["config_sha256"]):
            raise ValueError(f"Saved planner artifacts differ for {row['method']}/{row['scenario']}/seed{row['seed']}")
    if any(not math.isclose(row["requested_duration_s"], duration_s, abs_tol=1e-8) for row in rows):
        raise ValueError("Saved episode duration setting differs from the requested evaluation duration")
    _validate_paired_rows(rows, methods, physical_cases, scenarios, seeds)
    if any(row.get("latency_definition") != "planner_compute_excluding_ipc_features_and_execution" for row in rows):
        raise ValueError("Saved episodes use the old full-call latency format; rerun evaluation before generating pure-planner latency results")
    if any(row["jtp_enabled"] != args.jtp for row in rows if row["method"].startswith("trace_")):
        raise ValueError("Saved TRACE episodes have a different JTP setting; use the matching --jtp/--no-jtp option")
    if any(row["trace_execution_mode"] != tracking_cfg["trace_execution_mode"] for row in rows if row["method"].startswith("trace_")):
        raise ValueError("Saved TRACE episodes have a different execution mode")
    from highway_env.planner.diffusion.common.background_prediction import PREDICTION_PROTOCOL
    manifest = {
        "background_prediction": PREDICTION_PROTOCOL,
        "comparison_methods": list(comparison_methods),
        "reference_method": EXPERT_METHOD,
        "evaluation": "comparative_platoon_motion_planning",
        "jtp_enabled": args.jtp,
        "latency_definition": "planner_compute_excluding_ipc_features_and_execution",
        "methods": {
            method: {
                "label": method_specs[method]["label"],
                "config": str(method_specs[method]["config"]),
                "checkpoint": (
                    str(method_specs[method]["checkpoint"])
                    if method_specs[method]["checkpoint"] is not None else None
                ),
                "checkpoint_sha256": method_specs[method]["metadata"].get("checkpoint_sha256"),
                "config_sha256": method_specs[method]["metadata"].get("config_sha256"),
                "fuel_enabled": method_specs[method]["metadata"].get("fuel_enabled"),
                "planner_type": method_specs[method]["metadata"].get("planner_type"),
                "metadata": method_specs[method]["metadata"],
            }
            for method in methods
        },
        "scenarios": scenarios,
        "physical_cases": physical_cases,
        "primary_physical_case": primary_case,
        "seed_start": seed_start,
        "episodes_per_scenario": episodes,
        "video": {
            "enabled": any(row.get("video_path") for row in rows),
            "width": 1280, "height": 720, "fps": 10,
            "codec": "h264", "camera": "platoon_follow",
        },
        "platoon_size": int(eval_cfg["platoon_size"]),
        "group_action": int(args.group_action if args.group_action is not None else eval_cfg["group_action"]),
        "output_dir": str(output_dir),
        "expert_open_loop_dirs": {k: str(v) for k, v in expert_open_loop_dirs.items()},
        "planning_horizon_s": 4.0,
        "planning_dt_s": 0.1,
        "replanning_frequency_hz": 10,
        "trajectory_tracking": tracking_cfg,
        "warmup_steps": int(args.warmup_steps if args.warmup_steps is not None else eval_cfg["warmup_steps"]),
        "evaluation_duration_s": float(args.duration if args.duration is not None else eval_cfg["duration_s"]),
        "fuel_density_kg_per_l": float(eval_cfg["fuel_density_kg_per_l"]),
        "fuel_evaluation": "TruckSim-calibrated FuelRate map with measured engine RPM and applied throttle",
        "evaluation_protocol": PROTOCOL,
        "fuel_pairing": "common valid post-warmup intervals within the matched execution window",
        "table_aggregation": "open-loop pooled paired expert samples; closed-loop scenario-macro CSVFR and paired fuel/FC",
        "note": "Four registered scenario classes; no navigation-completion metrics.",
    }
    from data_pipeline.expert_collection.trucksim import load_collection_config
    koopman_config_path = resolve_path(eval_cfg["koopman_config"])
    jtp_config_path = resolve_path(eval_cfg["jtp_config"])
    physical_cfg = load_collection_config(koopman_config_path)
    fuel_map_path = resolve_path(physical_cfg["fuel_labels"]["fuel_rate_map_path"])
    engine_map_path = resolve_path(physical_cfg["reference_controller"]["engine_map_path"])
    manifest.update({
        "koopman_config": str(koopman_config_path),
        "koopman_config_sha256": sha256_file(koopman_config_path),
        "jtp_config": str(jtp_config_path),
        "jtp_config_sha256": sha256_file(jtp_config_path),
        "fuel_rate_map": str(fuel_map_path),
        "fuel_rate_map_sha256": sha256_file(fuel_map_path),
        "engine_torque_map": str(engine_map_path),
        "engine_torque_map_sha256": sha256_file(engine_map_path),
        "representative_scenarios": representative_scenarios,
        "figure_seed": figure_seed,
        "copy_independent_trucksim_dlls": bool(eval_cfg.get("copy_dlls", True)),
        "physical_case_settings": {
            case: {
                "payload_kg": next(row["payload_kg"] for row in rows if row["physical_case"] == case),
                "road_mu": next(row["road_mu"] for row in rows if row["physical_case"] == case),
            }
            for case in physical_cases
        },
        "physical_model_hashes": {
            case: {
                "sim_sha256": next(row["physical_sim_sha256"] for row in rows if row["physical_case"] == case),
                "dll_sha256": next(row["physical_dll_sha256"] for row in rows if row["physical_case"] == case),
            }
            for case in physical_cases
        },
    })
    method_labels = {method: method_specs[method]["label"] for method in methods}
    if comparison_methods:
        _write_outputs(
            [r for r in rows if r['method'] != EXPERT_METHOD],
            output_dir=output_dir, methods=comparison_methods, scenarios=scenarios,
            physical_cases=physical_cases, primary_case=primary_case,
            representative_scenarios=representative_scenarios,
            figure_seed=figure_seed, method_labels=method_labels, manifest=manifest,
            expert_open_loop_dirs=expert_open_loop_dirs,
        )
    _write_expert_reference(rows,output_dir=output_dir,methods=methods,scenarios=scenarios,
        physical_cases=physical_cases,primary_case=primary_case,method_labels=method_labels,manifest=manifest)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired closed-loop platoon planning evaluation in native TruckSim")
    parser.add_argument("--eval-config", default="evaluation/comparative_planning/config.yaml")
    parser.add_argument("--methods", help="Comma-separated planner names; default: all four registered methods")
    parser.add_argument("--checkpoint-k2-fuel")
    parser.add_argument("--checkpoint-k2-vt-cpfm")
    parser.add_argument("--checkpoint-transfuser-ar")
    parser.add_argument("--expert-open-loop-dir", action="append", default=[],
                        help="METHOD=PATH mapping to formal V4 paired open-loop directories")
    parser.add_argument("--open-loop-root", help="Root containing all four formal open-loop method directories")
    parser.add_argument("--closed-loop-only", action="store_true", help="Explicitly run only the physical evaluation; leave paper planning fields unavailable")
    parser.add_argument("--scenarios")
    parser.add_argument("--physical-cases")
    parser.add_argument("--episodes", type=int, help="Episodes per method / physical case / scenario")
    parser.add_argument("--jtp", action=argparse.BooleanOptionalAction, default=True, help="Enable TRACE projection; --no-jtp executes nominal diffusion controls")
    parser.add_argument("--save-video", action="store_true", help="Save a native top-down platoon MP4 for every episode")
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--group-action", type=int)
    parser.add_argument("--figure-seed", type=int)
    parser.add_argument("--figure-scenarios")
    parser.add_argument("--output-dir")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.save_video and args.aggregate_only:
        parser.error("--aggregate-only cannot be combined with --save-video; native video requires a new rollout")
    if args.save_video:
        from .video import check_video_dependencies
        check_video_dependencies()
    os.chdir(ROOT)

    _, eval_cfg = load_evaluation_config(args.eval_config)
    checkpoint_overrides = {
        "trace_k2_fuel": args.checkpoint_k2_fuel,
        "trace_k2_vt_cpfm": args.checkpoint_k2_vt_cpfm,
        "transfuser_ar": args.checkpoint_transfuser_ar,
    }
    methods = METHODS if args.methods is None else tuple(
        item.strip() for item in args.methods.split(",") if item.strip()
    )
    allowed_methods = (*METHODS, EXPERT_METHOD)
    if not methods or len(set(methods)) != len(methods) or not set(methods).issubset(allowed_methods):
        parser.error(f"--methods must contain unique names from {', '.join(allowed_methods)}")
    comparisons = tuple(m for m in methods if m != EXPERT_METHOD)
    if args.closed_loop_only and (args.open_loop_root or args.expert_open_loop_dir):
        parser.error("--closed-loop-only cannot be combined with open-loop import paths")
    expert_open_loop_dirs = {}
    if not args.closed_loop_only:
        open_root = resolve_path(args.open_loop_root or eval_cfg['open_loop']['results_dir'])
        expert_open_loop_dirs = {m:open_root/m for m in comparisons}
        if not args.open_loop_root:
            expert_open_loop_dirs.update({m:resolve_path(path) for m,path in eval_cfg['expert_open_loop_dirs'].items() if m in comparisons})
        expert_open_loop_dirs.update(_parse_key_value_dirs(args.expert_open_loop_dir, comparisons))
    method_specs = _method_specs(eval_cfg, checkpoint_overrides, methods)
    if expert_open_loop_dirs and not args.check_only:
        from highway_env.planner.diffusion.common.background_prediction import PREDICTION_PROTOCOL
        expected = dict(methods={m:method_specs[m]['metadata'] for m in comparisons},
            jtp_enabled=args.jtp, jtp_config_sha256=sha256_file(resolve_path(eval_cfg['jtp_config'])),
            background_prediction=PREDICTION_PROTOCOL)
        load_expert_deviation_distribution(expert_open_loop_dirs, comparisons, run_manifest=expected)
    return _parent_run(args, eval_cfg, method_specs, expert_open_loop_dirs)


if __name__ == "__main__":
    raise SystemExit(main())

"""Paired post-warmup frame aggregation for comparative TruckSim evaluation."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROTOCOL = "paired_execution_frame_v3"
STABILITY_COMPONENTS = ("yaw_rate", "sideslip", "roll", "ltr")


def stability_flags(states, ltr, payload, mu, jtp):
    """Evaluate executed TruckSim states against the four JTP stability limits."""
    import torch
    from highway_env.planner.diffusion.projection.constraints import stability_limits

    if states.ndim != 3 or states.shape[-1] != 5 or ltr.shape != states.shape[:2]:
        raise ValueError("states must be [N,T,5] and LTR must be [N,T]")
    if not (torch.isfinite(states).all() and torch.isfinite(ltr).all()):
        raise ValueError("Non-finite executed stability state")
    flags = {name: [] for name in STABILITY_COMPONENTS}
    for index in range(len(states)):
        current = states[index, 1:]
        bounds = stability_limits(current[:, 0], payload[index], mu[index], jtp)
        components = torch.stack((
            current[:, 2], torch.atan2(current[:, 1], current[:, 0]),
            current[:, 3], ltr[index, 1:],
        ), dim=-1)
        failed = torch.abs(components) > bounds
        for column, name in enumerate(flags):
            flags[name].append(failed[:, column])
    result = {name: torch.stack(values, dim=0) for name, values in flags.items()}
    result["any"] = torch.stack(list(result.values()), dim=-1).any(dim=-1)
    return result


def road_progress_coordinates(positions, centerline):
    """Project each position onto a fixed continuous target-route polyline (arc m)."""
    points = np.asarray(centerline, dtype=float)
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    offsets = np.r_[0., np.cumsum(lengths)][:-1]
    valid = lengths > 1e-9
    start, segments, lengths, offsets = points[:-1][valid], segments[valid], lengths[valid], offsets[valid]
    flat = np.asarray(positions, dtype=float).reshape(-1, 2)
    rel = flat[:, None, :] - start
    fraction = np.clip(np.sum(rel * segments, axis=-1) / lengths**2, 0., 1.)
    closest = np.argmin(np.sum((rel - fraction[..., None] * segments)**2, axis=-1), axis=1)
    result = offsets[closest] + fraction[np.arange(len(flat)), closest] * lengths[closest]
    return result.reshape(np.asarray(positions).shape[:-1])


def execution_frames(*, time_s, position, states, ltr, accel, clearance,
                     collision, road_departure, stability, fuel_mass, density,
                     warmup_steps, latency, progress_s):
    """One record per executed control interval, indexed by its end time.

    State arrays include the initial state; interval arrays do not. The first
    post-warmup jerk uses the preceding (last warmup) acceleration.
    """
    if len(latency) != max(0, len(time_s) - 1 - warmup_steps):
        raise ValueError("Post-warmup execution frames and planning calls are not aligned")
    distance = np.linalg.norm(np.diff(position, axis=0), axis=-1)
    progress = np.diff(progress_s, axis=0) / np.diff(time_s)[:, None]
    jerk = np.diff(accel, axis=1) / np.diff(time_s)[None, :, None]
    frames = []
    for t in range(warmup_steps + 1, len(time_s)):
        j = t - 1
        flags = {name: np.asarray(stability[name])[:, j] for name in (*STABILITY_COMPONENTS, "any")}
        fuel = np.asarray(fuel_mass[j], dtype=float) / density
        d = distance[j]
        frames.append({
            "frame_index": t - warmup_steps, "time_s": float(time_s[t]),
            "collision": bool(collision[t]), "road_departure": bool(road_departure[t]),
            "stability_violation": bool(flags["any"].any()),
            **{name + "_violation": bool(flags[name].any()) for name in STABILITY_COMPONENTS},
            "vehicle_stability_violation_fraction": float(flags["any"].mean()),
            "max_abs_ltr": float(np.abs(ltr[:, t]).max()),
            "max_abs_roll_deg": float(np.rad2deg(np.abs(states[:, t, 3])).max()),
            "max_abs_yaw_rate_deg_s": float(np.rad2deg(np.abs(states[:, t, 2])).max()),
            "max_abs_sideslip_deg": float(np.rad2deg(np.abs(np.arctan2(states[:, t, 1], states[:, t, 0]))).max()),
            "min_clearance_m": float(clearance[t, 0]),
            "min_platoon_spacing_m": float(clearance[t, 1]),
            "min_platoon_clearance_m": float(clearance[t, 2]),
            "mean_speed_mps": float(np.linalg.norm(states[:, t, :2], axis=-1).mean()),
            "distance_mean_m": float(d.mean()),
            "mean_longitudinal_progress_speed_mps": float(progress[j].mean()),
            "rms_longitudinal_jerk_mps3": float(np.sqrt(np.mean(jerk[:, j, 0] ** 2))),
            "rms_lateral_jerk_mps3": float(np.sqrt(np.mean(jerk[:, j, 1] ** 2))),
            "max_abs_lateral_accel_mps2": float(np.abs(accel[:, t, 1]).max()),
            "fuel_l_per_truck": fuel.tolist(), "distance_m_per_truck": d.tolist(),
            "planning_latency_ms": float(latency[t - warmup_steps - 1]),
        })
    return frames


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _frame_statistics(frames):
    n = len(frames)
    rates = {"cfr_pct": "collision", "rdfr_pct": "road_departure",
             "csvfr_pct": "stability_violation",
             **{name + "_vfr_pct": name + "_violation" for name in STABILITY_COMPONENTS},
             "vehicle_csvfr_pct": "vehicle_stability_violation_fraction"}
    result = {key: 100.0 * _mean([f[field] for f in frames]) if n else None
              for key, field in rates.items()}
    result.update({"frames": n,
                   "collision_frames": sum(f["collision"] for f in frames),
                   "road_departure_frames": sum(f["road_departure"] for f in frames),
                   "stability_violation_frames": sum(f["stability_violation"] for f in frames),
                   "p95_latency_ms": float(np.percentile([f["planning_latency_ms"] for f in frames], 95)) if n else None,
                   "mean_speed_mps": _mean([f["mean_speed_mps"] for f in frames]),
                   "mean_frame_distance_m": _mean([f["distance_mean_m"] for f in frames]),
                   "mean_longitudinal_progress_speed_mps": _mean([f["mean_longitudinal_progress_speed_mps"] for f in frames]),
                   "mean_max_abs_ltr": _mean([f["max_abs_ltr"] for f in frames]),
                   "p95_max_abs_ltr": float(np.percentile([f["max_abs_ltr"] for f in frames], 95)) if n else None})
    for axis in ("longitudinal", "lateral"):
        key = f"rms_{axis}_jerk_mps3"
        result[key] = float(np.sqrt(np.mean([f[key] ** 2 for f in frames]))) if n else None
    return result


def _fuel_statistics(frames):
    if not frames:
        return {"total_fuel_l": None, "per_truck_fc_l_per_100km": None, "paired_fuel_frames": 0}
    fuel = np.sum([f["fuel_l_per_truck"] for f in frames], axis=0)
    distance = np.sum([f["distance_m_per_truck"] for f in frames], axis=0)
    return {"total_fuel_l": float(fuel.sum()),
            "per_truck_fc_l_per_100km": float(np.mean(100000.0 * fuel / distance)) if np.all(distance > 0) else None,
            "paired_fuel_frames": len(frames)}


def load_expert_deviation_distribution(method_open_loop_dirs, methods, *, run_manifest=None):
    """Load ADE/FDE distributions from method-specific open-loop evaluation runs.

    Each directory must contain the common final-selected-trajectory manifest and samples.csv.
    """
    if not method_open_loop_dirs:
        return {
            "available": False,
            "records": [],
            "verified_runs": [],
            "note": "No method-specific open-loop directories were supplied.",
        }

    methods = list(methods)
    missing = [method for method in methods if method not in method_open_loop_dirs]
    if missing:
        raise ValueError(
            "Expert-deviation plotting requires one open-loop directory per registered method. "
            f"Missing: {missing}"
        )

    verified = []
    records = []
    shared_signature = None
    shared_keys = None
    for method in methods:
        directory = Path(method_open_loop_dirs[method]).expanduser().resolve()
        manifest_path = directory / "manifest.json"
        samples_path = directory / "samples.csv"
        if not manifest_path.is_file() or not samples_path.is_file():
            raise FileNotFoundError(
                f"Open-loop run for {method} must contain manifest.json and samples.csv: {directory}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["method"] != method or manifest["horizon_steps"] != 40 or manifest["dt_s"] != 0.1 or manifest["trajectory_source"] != "trucksim_closed_loop" or manifest["trajectory_stage"] != "final_selected":
            raise ValueError(f"Invalid formal open-loop protocol: {method}")
        if run_manifest is not None:
            spec = run_manifest["methods"][method]
            if manifest["checkpoint_sha256"] != spec["checkpoint_sha256"] or manifest["config_sha256"] != spec["config_sha256"]:
                raise ValueError(f"Open-loop model identity differs: {method}")
            if method.startswith("trace_") and (manifest["jtp_enabled"] != run_manifest["jtp_enabled"] or manifest["jtp_config_sha256"] != run_manifest["jtp_config_sha256"]):
                raise ValueError(f"Open-loop JTP setting differs: {method}")
        signature = {
            "dataset": manifest["dataset"],
            "split": manifest["split"],
            "data_source": manifest["data_source"],
            "trajectory_source": manifest["trajectory_source"],
            "reference_sha256": manifest["reference_sha256"],
            "samples_per_seed": int(manifest["samples_per_seed"]),
            "seeds": tuple(int(value) for value in manifest["seeds"]),
        }
        if signature["split"] != "test" or signature["data_source"] != "trucksim" or not signature["reference_sha256"]:
            raise ValueError(f"Open-loop must use a held-out TruckSim test set: {method}")
        if shared_signature is None:
            shared_signature = signature
        elif signature != shared_signature:
            raise ValueError(
                "All expert-deviation open-loop runs must use the same dataset / split / seeds. "
                f"Expected {shared_signature}, got {signature} for {method}."
            )

        with samples_path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"Open-loop samples.csv is empty: {samples_path}")
        keys = {(int(row["sample_index"]), int(row["inference_seed"]), row["scenario"], row["physical_case"], row["reference_sha256"]) for row in rows}
        if len(keys) != len(rows) or len({(k[0], k[1]) for k in keys}) != len(rows):
            raise ValueError(f"Duplicate open-loop sample identity: {method}")
        if {k[1] for k in keys} != set(signature["seeds"]) or any(sum(k[1] == seed for k in keys) != signature["samples_per_seed"] for seed in signature["seeds"]):
            raise ValueError(f"Open-loop sample count/seed mismatch: {method}")
        if shared_keys is None:
            shared_keys = keys
        elif keys != shared_keys:
            raise ValueError(
                f"Open-loop sample identities differ for {method}; expert-deviation distributions must be paired."
            )
        for row in rows:
            record = {
                "method": method,
                "sample_index": int(row["sample_index"]),
                "inference_seed": int(row["inference_seed"]),
                "scenario": row["scenario"], "physical_case": row["physical_case"],
                "reference_sha256": row["reference_sha256"],
                "ade_m": float(row["ade_m"]),
                "fde_m": float(row["fde_m"]),
            }
            if not all(np.isfinite(record[k]) and record[k] >= 0 for k in ("ade_m", "fde_m")):
                raise ValueError(f"Invalid ADE/FDE: {method}")
            if "minade_k_m" in row and row["minade_k_m"] not in ("", None):
                record["minade_k_m"] = float(row["minade_k_m"])
            if "minfde_k_m" in row and row["minfde_k_m"] not in ("", None):
                record["minfde_k_m"] = float(row["minfde_k_m"])
            records.append(record)
        verified.append({
            "method": method,
            "directory": str(directory),
            "dataset": signature["dataset"],
            "split": signature["split"],
            "seeds": list(signature["seeds"]),
            "samples_per_seed": signature["samples_per_seed"],
        })

    return {
        "available": True,
        "records": records,
        "verified_runs": verified,
        "note": "Paired final-selected open-loop trajectories on the same held-out TruckSim expert set; primary-case ADE/FDE in the main table.",
    }


def attach_expert_deviation(summary, distribution):
    """Populate the existing summary tables using the same case/scene scope."""
    summary["expert_deviation_distribution"] = distribution
    records = distribution["records"]
    required = {(case, scenario) for case in summary["payload_cases"] for scenario in summary["scenarios"]}
    for method in summary["methods"]:
        covered = {(r["physical_case"], r["scenario"]) for r in records if r["method"] == method}
        if not required.issubset(covered):
            raise ValueError(f"Open-loop cases/scenarios missing for {method}: {required-covered}")
    for case, methods in summary["case_overall"].items():
        for method, result in methods.items():
            case_rows = [r for r in records if r["method"] == method and r["physical_case"] == case and r["scenario"] in summary["scenarios"]]
            def update(target, selected):
                target.update(ade_m=_mean([r["ade_m"] for r in selected]),
                              fde_m=_mean([r["fde_m"] for r in selected]),
                              expert_samples=len(selected))
            update(result, case_rows)
            for scenario, value in summary["case_scenario_metrics"][case][method].items():
                update(value, [r for r in case_rows if r["scenario"] == scenario])


def summarize_comparison(rows, *, methods, scenarios, primary_case, payload_cases):
    """Primary statistics use matched executed frames, with observed coverage alongside.

    A collision/departure frame is retained when observed, even if it ends a run.
    The paired window is the common prefix; no unobserved states are fabricated.
    """
    methods, scenarios, payload_cases = list(methods), list(scenarios), list(payload_cases)
    groups = defaultdict(dict)
    for row in rows:
        groups[row["physical_case"], row["scenario"], int(row["seed"])][row["method"]] = row
    observed, paired, fuel, expected = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(int)
    for (case, scenario, seed), group in sorted(groups.items()):
        window = min(len(group[m]["frames"]) for m in methods)
        times = [np.array([f["time_s"] for f in group[m]["frames"][:window]]) for m in methods]
        if any(not np.allclose(times[0], t, rtol=0, atol=1e-6) for t in times[1:]):
            raise ValueError(f"Paired frame timestamps differ: {case}/{scenario}/{seed}")
        for i in range(window):
            valid_fuel = all(np.isfinite(group[m]["frames"][i][key]).all()
                             for m in methods for key in ("fuel_l_per_truck", "distance_m_per_truck"))
            if valid_fuel:
                for m in methods:
                    fuel[m, case, scenario].append(dict(group[m]["frames"][i], method=m,
                        physical_case=case, scenario=scenario, seed=seed, payload_kg=group[m]["payload_kg"]))
        for m in methods:
            row = group[m]
            key = m, case, scenario
            records = [dict(f, method=m, physical_case=case, scenario=scenario, seed=seed,
                            payload_kg=row["payload_kg"]) for f in row["frames"]]
            observed[key].extend(records)
            paired[key].extend(records[:window])
            expected[key] += row["expected_frames"]

    def metrics_for(m, case, scene_list):
        keys = [(m, case, s) for s in scene_list]
        p = [f for k in keys for f in paired[k]]
        o = [f for k in keys for f in observed[k]]
        ff = [f for k in keys for f in fuel[k]]
        n_expected = sum(expected[k] for k in keys)
        values = _frame_statistics(p)
        # Zero executed frames contribute zero distance to their matched task, not a fabricated state.
        task_count = sum(1 for (c, scene, seed) in groups if c == case and scene in scene_list)
        values.update(travel_distance_m=float(sum(f["distance_mean_m"] for f in p) / task_count),
                      observed_travel_distance_m=float(sum(f["distance_mean_m"] for f in o) / task_count),
                      ade_m=None, fde_m=None, expert_samples=0)
        values.update(_fuel_statistics(ff))
        values.update({"expected_frames": n_expected,
                       "observed_frame_coverage_pct": 100.0 * len(o) / n_expected,
                       "paired_frame_coverage_pct": 100.0 * len(p) / n_expected,
                       **{"observed_" + k: v for k, v in _frame_statistics(o).items()}})
        return values

    case_scenario_metrics = {case: {m: {s: metrics_for(m, case, [s]) for s in scenarios}
                                   for m in methods} for case in payload_cases}
    case_overall = {case: {m: metrics_for(m, case, scenarios) for m in methods} for case in payload_cases}
    # Equal scenario weight for frame rates (not equal episode weight). Integrated
    # fuel, distance-normalized FC, jerk RMS and P95 use pooled paired frames.
    for case in payload_cases:
        for m in methods:
            values = case_overall[case][m]
            for key in list(values):
                if key.endswith("fr_pct"):
                    values[key] = _mean([case_scenario_metrics[case][m][s][key] for s in scenarios])
    distributions = [f for frames in paired.values() for f in frames]
    identity = ("method", "physical_case", "scenario", "seed", "payload_kg", "frame_index", "time_s")
    def select(f, keys):
        return {k: f[k] for k in (*identity, *keys)}
    fuel_distribution = [dict(select(f, ()), **_fuel_statistics([f]))
                         for frames in fuel.values() for f in frames]
    stability_distribution = [select(f, ("max_abs_ltr", "max_abs_roll_deg", "max_abs_yaw_rate_deg_s",
                                        "max_abs_sideslip_deg")) for f in distributions]
    safety_distribution = [dict(select(f, ("min_clearance_m", "min_platoon_spacing_m", "min_platoon_clearance_m",
                                            "collision", "road_departure", "stability_violation")),
                                safety_event_count=sum(int(f[k]) for k in ("collision", "road_departure", "stability_violation")))
                           for f in distributions]
    efficiency_distribution = [select(f, ("mean_speed_mps", "mean_longitudinal_progress_speed_mps", "distance_mean_m")) for f in distributions]
    comfort_distribution = [select(f, ("rms_longitudinal_jerk_mps3", "rms_lateral_jerk_mps3",
                                        "max_abs_lateral_accel_mps2")) for f in distributions]
    return {
        "evaluation_protocol": PROTOCOL, "methods": methods, "scenarios": scenarios,
        "primary_physical_case": primary_case, "payload_cases": payload_cases,
        "scenario_metrics": case_scenario_metrics[primary_case], "overall": case_overall[primary_case],
        "case_scenario_metrics": case_scenario_metrics, "case_overall": case_overall,
        "fuel_distribution": fuel_distribution,
        "stability_distribution": stability_distribution, "safety_distribution": safety_distribution,
        "efficiency_distribution": efficiency_distribution, "comfort_distribution": comfort_distribution,
        "latency_distribution": {m: [f["planning_latency_ms"] for s in scenarios for f in paired[m, primary_case, s]] for m in methods},
        "expert_deviation_distribution": {"available": False, "records": [], "verified_runs": [],
                                          "note": "No expert-deviation source has been attached yet."},
    }

"""Paired post-warmup frame aggregation for comparative TruckSim evaluation."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROTOCOL = "paired_execution_frame_v4"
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
                   **{ "mean_" + k: _mean([f[k] for f in frames]) for k in ("max_abs_yaw_rate_deg_s", "max_abs_sideslip_deg", "max_abs_roll_deg")},
                   "mean_latency_ms": _mean([f["planning_latency_ms"] for f in frames]),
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


# Formal paper metrics use the same paired expert scenes for every planner.
OPEN_LOOP_PROTOCOL = "paired_open_loop_planning_v4"
PAPER_PROTOCOL = "open_loop_planning_closed_loop_physics_v4"
OPEN_FIELDS = ("ade_m", "fde_m", "cfr_pct", "rdfr_pct", "footprint_rdfr_pct",
               "background_cfr_pct", "intertruck_cfr_pct", "mean_speed_mps",
               "mean_longitudinal_progress_speed_mps", "travel_distance_m")
OPEN_FRAME_FIELDS = ("min_clearance_m", "min_platoon_clearance_m", "safety_event_count",
                     "mean_speed_mps", "mean_longitudinal_progress_speed_mps", "distance_mean_m",
                     "rms_longitudinal_jerk_mps3", "rms_lateral_jerk_mps3", "max_abs_lateral_accel_mps2")


def load_expert_deviation_distribution(method_open_loop_dirs, methods, *, run_manifest=None):
    """Read the sole formal open-loop protocol, including safety and efficiency.

    The input is a synchronized platoon sample, with exactly 40 future nodes.
    No closed-loop path error or predicted obstacle trajectory is substituted.
    """
    if not method_open_loop_dirs:
        return dict(available=False, records=[], frames=[], verified_runs=[],
                    note="No paired V4 open-loop runs supplied; planning metrics unavailable.")
    if set(method_open_loop_dirs) != set(methods):
        raise ValueError("Provide a paired open-loop directory for every compared method")
    verified, records, frames = [], [], []
    shared_signature, shared_keys = None, None
    identity = ("sample_index", "inference_seed", "episode_index", "expert_seed", "frame_index",
                "scenario", "physical_case", "reference_sha256")
    int_fields = set(identity[:5])
    for method in methods:
        directory = Path(method_open_loop_dirs[method]).resolve()
        manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        if (manifest["protocol"] != OPEN_LOOP_PROTOCOL or manifest["method"] != method
                or manifest["horizon_steps"] != 40 or manifest["dt_s"] != .1
                or manifest["trajectory_source"] != "trucksim_closed_loop"
                or manifest["trajectory_stage"] != "final_selected"
                or manifest["split"] != "test" or manifest["data_source"] != "trucksim"):
            raise ValueError(f"Invalid formal open-loop protocol: {method}")
        if run_manifest is not None:
            spec = run_manifest["methods"][method]
            if any(manifest[key] != spec[key] for key in ("checkpoint_sha256", "config_sha256")):
                raise ValueError(f"Open-loop model identity differs: {method}")
            if method.startswith("trace_"):
                if any(manifest[key] != run_manifest[key] for key in ("jtp_enabled", "jtp_config_sha256")):
                    raise ValueError(f"Open-loop JTP setting differs: {method}")
                if manifest["background_prediction"] != run_manifest["background_prediction"]:
                    raise ValueError(f"Open/closed-loop background prediction differs: {method}")
        signature = tuple(str(manifest[key]) for key in ("dataset", "dataset_manifest_sha256",
                                                         "reference_sha256", "samples_per_seed", "seeds"))
        if shared_signature is None:
            shared_signature = signature
        elif signature != shared_signature:
            raise ValueError(f"Paired expert dataset or sample selection differs: {method}")
        def key_from(row):
            return tuple(int(row[k]) if k in int_fields else row[k] for k in identity)
        with (directory/"samples.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        keys = {key_from(row) for row in rows}
        if not keys or len(keys)!=len(rows) or len({(k[0], k[1]) for k in keys})!=len(keys):
            raise ValueError(f"Empty or duplicate open-loop samples: {method}")
        if {k[1] for k in keys} != set(manifest["seeds"]) or any(
                sum(k[1]==seed for k in keys)!=int(manifest["samples_per_seed"]) for seed in manifest["seeds"]):
            raise ValueError(f"Open-loop seed/sample count mismatch: {method}")
        if shared_keys is None:
            shared_keys = keys
        elif keys != shared_keys:
            raise ValueError(f"Open-loop sample identities differ: {method}")
        grouped = defaultdict(list)
        with (directory/"frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = key_from(row)
                node = dict(zip(identity,key), method=method, future_step=int(row["future_step"]))
                if key not in keys or not np.isclose(float(row["time_s"]),node["future_step"]*.1,atol=1e-8):
                    raise ValueError(f"Unpaired future node: {method}")
                for field in ("collision", "background_collision", "internal_collision", "road_departure", "footprint_road_departure"):
                    node[field] = int(row[field])
                    if node[field] not in (0,1):
                        raise ValueError(f"Invalid violation label: {method}/{field}")
                if node["collision"] != (node["background_collision"] or node["internal_collision"]):
                    raise ValueError(f"Inconsistent collision classification: {method}")
                for field in OPEN_FRAME_FIELDS:
                    node[field] = float(row[field]) if row[field] not in ("",None) else None
                    if node[field] is not None and not np.isfinite(node[field]):
                        raise ValueError(f"Nonfinite future-node metric: {method}/{field}")
                grouped[key].append(node)
        for row in rows:
            key = key_from(row)
            nodes = sorted(grouped[key],key=lambda x:x["future_step"])
            if [f["future_step"] for f in nodes] != list(range(1,41)):
                raise ValueError(f"Expected 40 distinct future nodes: {method}/{key}")
            record = dict(zip(identity,key),method=method,
                          **{k:float(row[k]) for k in (*OPEN_FIELDS,"planning_latency_ms")})
            if not all(np.isfinite(record[k]) for k in (*OPEN_FIELDS,"planning_latency_ms")):
                raise ValueError(f"Nonfinite open-loop sample metric: {method}")
            checks = {"cfr_pct":"collision", "rdfr_pct":"road_departure",
                      "footprint_rdfr_pct":"footprint_road_departure", "background_cfr_pct":"background_collision",
                      "intertruck_cfr_pct":"internal_collision"}
            expected = {k:100*_mean([f[v] for f in nodes]) for k,v in checks.items()}
            expected.update(mean_speed_mps=_mean([f["mean_speed_mps"] for f in nodes]),
                            mean_longitudinal_progress_speed_mps=_mean([f["mean_longitudinal_progress_speed_mps"] for f in nodes]),
                            travel_distance_m=sum(f["distance_mean_m"] for f in nodes))
            if any(not np.isclose(record[k],v,atol=1e-6) for k,v in expected.items()):
                raise ValueError(f"Sample/frame aggregation mismatch: {method}/{key}")
            timing_fields = ('jtp_latency_ms', 'planning_latency_without_jtp_ms')
            present = [row.get(k) not in (None, '') for k in timing_fields]
            if any(present) and not all(present):
                raise ValueError(f'Incomplete planning timing: {method}')
            if all(present):
                jtp, remaining = (float(row[k]) for k in timing_fields)
                total = record['planning_latency_ms']
                if (not np.isfinite([jtp, remaining]).all() or min(total, jtp, remaining) < 0
                        or not np.isclose(total, jtp + remaining, rtol=1e-6, atol=1e-6)):
                    raise ValueError(f'Invalid planning timing: {method}')
                record.update(zip(timing_fields, (jtp, remaining)))
            records.append(record); frames.extend(nodes)
        verified.append(dict(method=method,directory=str(directory),dataset=manifest["dataset"],split="test",
                             samples_per_seed=int(manifest["samples_per_seed"]),seeds=manifest["seeds"],
                             background_prediction=manifest["background_prediction"]))
    return dict(available=True,records=records,frames=frames,verified_runs=verified,
                note="Paired independent final-selected trajectories; all 40 future nodes evaluated against common observed expert futures.")


# Aggregate-only field: not part of the per-sample input CSV contract.
NON_CURVED_SCENARIOS = frozenset(("straight", "merge_in", "merge_out"))


def non_curved_cfr(nodes):
    """Pooled OL frame rate on the named non-curved scene subset."""
    subset = [r for r in nodes if r["scenario"] in NON_CURVED_SCENARIOS]
    return dict(non_curved_cfr_pct=100*_mean([r["collision"] for r in subset]) if subset else None,
                non_curved_frames=len(subset),
                non_curved_collision_frames=sum(r["collision"] for r in subset) if subset else None)


def latency_without_jtp_summary(rows):
    values = [r.get('planning_latency_without_jtp_ms') for r in rows]
    complete = bool(values) and all(v is not None and np.isfinite(v) and v >= 0 for v in values)
    return dict(mean_latency_without_jtp_ms=float(np.mean(values)) if complete else None,
                p95_latency_without_jtp_ms=float(np.percentile(values, 95)) if complete else None)


def attach_expert_deviation(summary, distribution):
    """Replace planning columns with open-loop results; retain physical CL metrics.

    Explicitly preserve the earlier executed-state tables for diagnostics.  If
    no OL results are supplied the paper's planning fields remain unavailable.
    """
    from copy import deepcopy
    summary["paper_protocol"] = PAPER_PROTOCOL
    summary["closed_loop_case_overall"] = deepcopy(summary["case_overall"])
    summary["closed_loop_case_scenario_metrics"] = deepcopy(summary["case_scenario_metrics"])
    summary["closed_loop_safety_distribution"] = summary["safety_distribution"]
    summary["closed_loop_efficiency_distribution"] = summary["efficiency_distribution"]
    summary["closed_loop_comfort_distribution"] = summary["comfort_distribution"]
    summary["closed_loop_latency_distribution"] = summary["latency_distribution"]
    records,frames = distribution["records"],distribution["frames"]
    summary["expert_deviation_distribution"] = {k:v for k,v in distribution.items() if k!="frames"}
    required = {(c,s) for c in summary["payload_cases"] for s in summary["scenarios"]}
    if distribution["available"]:
        for method in summary["methods"]:
            covered = {(r["physical_case"],r["scenario"]) for r in records if r["method"]==method}
            if not required.issubset(covered):
                raise ValueError(f"Open-loop strata missing for {method}: {required-covered}")
    selected_records=[r for r in records if (r["physical_case"],r["scenario"]) in required]
    selected_frames=[r for r in frames if (r["physical_case"],r["scenario"]) in required]
    ident = ("method","physical_case","scenario","sample_index","inference_seed","future_step")
    def columns(fields):
        return [{k:r[k] for k in (*ident,*fields)} for r in selected_frames]
    summary["safety_distribution"] = columns(("min_clearance_m","min_platoon_clearance_m","collision",
        "road_departure","background_collision","internal_collision","footprint_road_departure","safety_event_count"))
    summary["efficiency_distribution"] = columns(("mean_speed_mps","mean_longitudinal_progress_speed_mps","distance_mean_m"))
    summary["comfort_distribution"] = columns(("rms_longitudinal_jerk_mps3","rms_lateral_jerk_mps3","max_abs_lateral_accel_mps2"))
    summary["latency_distribution"] = {m:[r["planning_latency_ms"] for r in selected_records
        if r["method"]==m and r["physical_case"]==summary["primary_physical_case"]] for m in summary["methods"]}
    # OL sample metrics are pooled across the same paired expert samples; all
    # samples contain the same 40 nodes and number of controlled vehicles.
    # Keep CL diagnostics with explicit names in the mixed table.
    fields=(*OPEN_FIELDS,"mean_latency_ms","p95_latency_ms","mean_frame_distance_m","rms_longitudinal_jerk_mps3","rms_lateral_jerk_mps3")
    def update(target,rows,nodes):
        for k in (*fields,"collision_frames","road_departure_frames"):
            if k in target:
                target["closed_loop_"+k]=target[k]
        target["closed_loop_frames"] = target.pop("frames")
        target.update({k:_mean([r[k] for r in rows]) for k in OPEN_FIELDS})
        target.update(non_curved_cfr(nodes))
        target.update(latency_without_jtp_summary(rows))
        target.update(mean_latency_ms=_mean([r["planning_latency_ms"] for r in rows]),
                      p95_latency_ms=float(np.percentile([r["planning_latency_ms"] for r in rows],95)) if rows else None,
                      mean_frame_distance_m=_mean([r["distance_mean_m"] for r in nodes]),
                      collision_frames=sum(r["collision"] for r in nodes) if nodes else None,
                      road_departure_frames=sum(r["road_departure"] for r in nodes) if nodes else None,
                      expert_samples=len(rows),open_loop_frames=len(nodes))
        for axis in ("longitudinal","lateral"):
            k=f"rms_{axis}_jerk_mps3";values=[r[k] for r in nodes if r[k] is not None]
            target[k]=float(np.sqrt(np.mean(np.square(values)))) if values else None
    for case,method_map in summary["case_overall"].items():
        for method,result in method_map.items():
            r=[x for x in selected_records if x["method"]==method and x["physical_case"]==case]
            f=[x for x in selected_frames if x["method"]==method and x["physical_case"]==case]
            update(result,r,f)
            for scene,target in summary["case_scenario_metrics"][case][method].items():
                update(target,[x for x in r if x["scenario"]==scene],[x for x in f if x["scenario"]==scene])
    summary["overall"]=summary["case_overall"][summary["primary_physical_case"]]
    summary["scenario_metrics"]=summary["case_scenario_metrics"][summary["primary_physical_case"]]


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

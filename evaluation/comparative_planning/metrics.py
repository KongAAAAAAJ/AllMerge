"""Paper-aligned episode aggregation for comparative TruckSim evaluation."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("Wilson interval requires at least one episode")
    p = float(successes) / float(total)
    z2 = float(z) ** 2
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    radius = (float(z) * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total**2))) / denom
    return max(0.0, center - radius), min(1.0, center + radius)


def stability_flags(states, ltr, payload, mu, jtp):
    """Evaluate executed TruckSim states against the four JTP stability limits."""
    import torch
    from highway_env.planner.diffusion.projection.constraints import stability_limits

    if states.ndim != 3 or states.shape[-1] != 5 or ltr.shape != states.shape[:2]:
        raise ValueError("states must be [N,T,5] and LTR must be [N,T]")
    flags = {name: [] for name in ("yaw_rate", "sideslip", "roll", "ltr")}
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


def _mean(values):
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(values)) if values else None


def _p95(rows):
    values = [float(value) for row in rows for value in row["planning_latency_ms"]]
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95))


def _common_success_keys(rows, methods):
    success_sets = {}
    for method in methods:
        success_sets[method] = {
            (row["scenario"], int(row["seed"]))
            for row in rows
            if row["method"] == method and bool(row["success"])
        }
    common = set.intersection(*(success_sets[method] for method in methods))
    return common


def load_expert_deviation_distribution(method_open_loop_dirs, methods):
    """Load ADE/FDE distributions from method-specific open-loop evaluation runs.

    Each directory must contain `manifest.json` and `samples.csv` written by the
    TRACE open-loop evaluator.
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
        signature = {
            "dataset": manifest.get("dataset"),
            "split": manifest.get("split") or manifest.get("dataset_split"),
            "data_source": manifest.get("data_source"),
            "samples_per_seed": int(manifest.get("samples_per_seed", 0)),
            "seeds": tuple(int(value) for value in manifest.get("seeds", [])),
        }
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
        keys = {(int(row["sample_index"]), int(row["inference_seed"])) for row in rows}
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
                "ade_m": float(row["ade_m"]),
                "fde_m": float(row["fde_m"]),
            }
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
        "note": "ADE/FDE distributions are taken from paired TRACE open-loop evaluations on the same held-out set.",
    }


def summarize_comparison(rows, *, methods, scenarios, primary_case, payload_cases):
    """Compute scenario-macro table metrics and manuscript distribution data.

    NGCR/CER/RDR/CSVR use every episode. Fuel uses only paired tasks completed
    by every currently registered method. Aggregate table values give equal
    weight to each registered scenario category.
    """
    if not rows:
        raise ValueError("No comparative TruckSim episodes were supplied")
    methods = list(methods)
    scenarios = list(scenarios)

    scenario_summary = {method: {} for method in methods}
    paired_keys_by_case = {}
    for physical_case in payload_cases:
        case_rows = [row for row in rows if row["physical_case"] == physical_case]
        paired_keys_by_case[physical_case] = {}
        for scenario in scenarios:
            scene_rows = [row for row in case_rows if row["scenario"] == scenario]
            paired_keys_by_case[physical_case][scenario] = _common_success_keys(scene_rows, methods)

    for method in methods:
        for scenario in scenarios:
            scene_rows = [
                row for row in rows
                if row["method"] == method
                and row["physical_case"] == primary_case
                and row["scenario"] == scenario
            ]
            if not scene_rows:
                raise ValueError(f"Missing primary-case episodes for {method}/{scenario}")
            successful = [row for row in scene_rows if bool(row["success"])]
            common_keys = paired_keys_by_case[primary_case][scenario]
            paired_fuel_rows = [
                row for row in scene_rows
                if (row["scenario"], int(row["seed"])) in common_keys
            ]
            scenario_summary[method][scenario] = {
                "episodes": len(scene_rows),
                "successes": len(successful),
                "ngcr_pct": 100.0 * len(successful) / len(scene_rows),
                "pgct_s": _mean([row["goal_completion_time_s"] for row in successful]),
                "cer_pct": 100.0 * sum(bool(row["collision"]) for row in scene_rows) / len(scene_rows),
                "rdr_pct": 100.0 * sum(bool(row["road_departure"]) for row in scene_rows) / len(scene_rows),
                "csvr_pct": 100.0 * sum(bool(row["stability_violation"]) for row in scene_rows) / len(scene_rows),
                "total_fuel_l": _mean([row["total_fuel_l"] for row in paired_fuel_rows]),
                "per_truck_fc_l_per_100km": _mean([
                    row["per_truck_fc_l_per_100km"] for row in paired_fuel_rows
                ]),
                "paired_fuel_episodes": len(paired_fuel_rows),
                "p95_latency_ms": _p95(scene_rows),
            }

    overall = {}
    for method in methods:
        per_scenario = scenario_summary[method]
        pgct_values = [per_scenario[s]["pgct_s"] for s in scenarios]
        fuel_values = [per_scenario[s]["total_fuel_l"] for s in scenarios]
        fc_values = [per_scenario[s]["per_truck_fc_l_per_100km"] for s in scenarios]
        fuel_complete = all(value is not None for value in fuel_values)
        latency_values = [per_scenario[s]["p95_latency_ms"] for s in scenarios]
        latency_complete = all(value is not None for value in latency_values)
        overall[method] = {
            "ngcr_pct": _mean([per_scenario[s]["ngcr_pct"] for s in scenarios]),
            "pgct_s": _mean(pgct_values),
            "cer_pct": _mean([per_scenario[s]["cer_pct"] for s in scenarios]),
            "rdr_pct": _mean([per_scenario[s]["rdr_pct"] for s in scenarios]),
            "csvr_pct": _mean([per_scenario[s]["csvr_pct"] for s in scenarios]),
            "total_fuel_l": _mean(fuel_values) if fuel_complete else None,
            "per_truck_fc_l_per_100km": _mean(fc_values) if fuel_complete else None,
            "p95_latency_ms": _mean(latency_values) if latency_complete else None,
            "scenario_macro_average": True,
            "fuel_common_success_episodes": sum(
                per_scenario[s]["paired_fuel_episodes"] for s in scenarios
            ),
            "fuel_scenarios_with_common_success": sum(
                per_scenario[s]["paired_fuel_episodes"] > 0 for s in scenarios
            ),
            "p95_scenarios_with_calls": sum(
                per_scenario[s]["p95_latency_ms"] is not None for s in scenarios
            ),
        }

    fuel_distribution = []
    stability_distribution = []
    safety_distribution = []
    efficiency_distribution = []
    comfort_distribution = []
    for physical_case in payload_cases:
        for scenario in scenarios:
            case_scene_rows = [
                row for row in rows
                if row["physical_case"] == physical_case and row["scenario"] == scenario
            ]
            common_keys = paired_keys_by_case[physical_case][scenario]
            for row in case_scene_rows:
                stability_distribution.append({
                    "method": row["method"], "scenario": scenario,
                    "physical_case": physical_case, "seed": int(row["seed"]),
                    "payload_kg": float(row["payload_kg"]),
                    "max_abs_ltr": float(row["max_abs_ltr"]),
                    "max_abs_roll_deg": float(row["max_abs_roll_deg"]),
                })
                safety_distribution.append({
                    "method": row["method"], "scenario": scenario,
                    "physical_case": physical_case, "seed": int(row["seed"]),
                    "payload_kg": float(row["payload_kg"]),
                    "min_clearance_m": float(row["min_clearance_m"]),
                    "min_platoon_spacing_m": float(row["min_platoon_spacing_m"]),
                    "safety_event_count": int(bool(row["collision"]))
                                          + int(bool(row["road_departure"]))
                                          + int(bool(row["stability_violation"])),
                    "collision": bool(row["collision"]),
                    "road_departure": bool(row["road_departure"]),
                    "stability_violation": bool(row["stability_violation"]),
                })
                efficiency_distribution.append({
                    "method": row["method"], "scenario": scenario,
                    "physical_case": physical_case, "seed": int(row["seed"]),
                    "payload_kg": float(row["payload_kg"]),
                    "mean_speed_mps": float(row["mean_speed_mps"]),
                    "distance_mean_m": float(row["distance_mean_m"]),
                    "goal_completion_time_s": (
                        float(row["goal_completion_time_s"])
                        if row["goal_completion_time_s"] is not None else None
                    ),
                    "success": bool(row["success"]),
                })
                comfort_distribution.append({
                    "method": row["method"], "scenario": scenario,
                    "physical_case": physical_case, "seed": int(row["seed"]),
                    "payload_kg": float(row["payload_kg"]),
                    "rms_longitudinal_jerk_mps3": float(row["rms_longitudinal_jerk_mps3"]),
                    "rms_lateral_jerk_mps3": float(row["rms_lateral_jerk_mps3"]),
                    "max_abs_lateral_accel_mps2": float(row["max_abs_lateral_accel_mps2"]),
                })
                if (scenario, int(row["seed"])) in common_keys:
                    fuel_distribution.append({
                        "method": row["method"], "scenario": scenario,
                        "physical_case": physical_case, "seed": int(row["seed"]),
                        "payload_kg": float(row["payload_kg"]),
                        "total_fuel_l": float(row["total_fuel_l"]),
                        "per_truck_fc_l_per_100km": float(row["per_truck_fc_l_per_100km"]),
                    })

    goal_distribution = {}
    latency_distribution = {}
    for method in methods:
        primary_rows = [
            row for row in rows
            if row["method"] == method and row["physical_case"] == primary_case
        ]
        successes = sum(bool(row["success"]) for row in primary_rows)
        ci_low, ci_high = wilson_interval(successes, len(primary_rows))
        goal_distribution[method] = {
            "episodes": len(primary_rows), "successes": successes,
            "ngcr_pct": 100.0 * successes / len(primary_rows),
            "ci_low_pct": 100.0 * ci_low, "ci_high_pct": 100.0 * ci_high,
            "pgct_s": [float(row["goal_completion_time_s"]) for row in primary_rows
                       if row["success"] and row["goal_completion_time_s"] is not None],
        }
        latency_distribution[method] = [
            float(value) for row in primary_rows for value in row["planning_latency_ms"]
        ]

    return {
        "methods": methods,
        "scenarios": scenarios,
        "primary_physical_case": primary_case,
        "payload_cases": list(payload_cases),
        "scenario_metrics": scenario_summary,
        "overall": overall,
        "fuel_distribution": fuel_distribution,
        "stability_distribution": stability_distribution,
        "safety_distribution": safety_distribution,
        "efficiency_distribution": efficiency_distribution,
        "comfort_distribution": comfort_distribution,
        "goal_distribution": goal_distribution,
        "latency_distribution": latency_distribution,
        "expert_deviation_distribution": {
            "available": False,
            "records": [],
            "verified_runs": [],
            "note": "No expert-deviation source has been attached yet.",
        },
        "paired_fuel_success_keys": {
            case: {
                scenario: [list(key) for key in sorted(keys)]
                for scenario, keys in scene_map.items()
            }
            for case, scene_map in paired_keys_by_case.items()
        },
    }

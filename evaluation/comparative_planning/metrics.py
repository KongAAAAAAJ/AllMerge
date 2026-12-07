"""Paper-aligned episode aggregation for comparative TruckSim evaluation."""
from __future__ import annotations

import math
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
        "goal_distribution": goal_distribution,
        "latency_distribution": latency_distribution,
        "paired_fuel_success_keys": {
            case: {
                scenario: [list(key) for key in sorted(keys)]
                for scenario, keys in scene_map.items()
            }
            for case, scene_map in paired_keys_by_case.items()
        },
    }

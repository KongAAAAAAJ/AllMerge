"""AllMerge environment adapter for the minimal Apollo EM planner port."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

from .obstacle import snapshot_obstacles
from .planner import ApolloEMPlanner


_DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def _merge_mapping(base, override):
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_mapping(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_apollo_em_config(config=None):
    default_data = yaml.safe_load(_DEFAULT_CONFIG.read_text(encoding="utf-8"))
    default_cfg = default_data.get("apollo_em", default_data)
    if config is None:
        return deepcopy(default_cfg)
    if isinstance(config, (str, Path)):
        path = Path(config).expanduser()
        if not path.is_absolute():
            project_root = Path(__file__).resolve().parents[3]
            path = (project_root / path).resolve()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return deepcopy(data.get("apollo_em", data))
    if not isinstance(config, dict):
        raise TypeError("ApolloEM config must be a mapping or YAML path")
    override = deepcopy(config)
    config_yaml = override.pop("config_yaml", None)
    if config_yaml:
        path = Path(config_yaml).expanduser()
        if not path.is_absolute():
            project_root = Path(__file__).resolve().parents[3]
            path = (project_root / path).resolve()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        base = data.get("apollo_em", data)
    else:
        base = default_cfg
    return _merge_mapping(base, override)


class ApolloEMRuntime:
    """Cached planner runtime; planning itself remains stateless per vehicle."""

    def __init__(self, config=None):
        self.config = load_apollo_em_config(config)
        self.planner = ApolloEMPlanner(self.config)

    def plan_batch(self, env, vehicle_actions):
        vehicles = list(env.controlled_vehicles)
        target_lane_indices = list(vehicle_actions.get("lane index", []))
        if len(target_lane_indices) != len(vehicles):
            raise RuntimeError(
                f"Apollo EM target lane count {len(target_lane_indices)} does not match "
                f"controlled vehicle count {len(vehicles)}"
            )
        plans = []
        for ego, requested_lane_index in zip(vehicles, target_lane_indices):
            lane_index = requested_lane_index or ego.lane_index
            try:
                lane = env.road.network.get_lane(lane_index)
            except Exception:
                lane_index = ego.lane_index
                lane = env.road.network.get_lane(lane_index)
            try:
                reachable = bool(lane.is_reachable_from(ego.position))
            except Exception:
                reachable = True
            if not reachable:
                lane_index = ego.lane_index
                lane = env.road.network.get_lane(lane_index)
            obstacles = snapshot_obstacles(env, ego)
            plan = self.planner.plan(
                env=env,
                ego=ego,
                lane=lane,
                target_lane_index=lane_index,
                obstacles=obstacles,
            )
            plan["target_lane_index"] = tuple(lane_index)
            plan["target_lane_fallback"] = bool(not reachable)
            plans.append(plan)
        return plans


def run_apollo_em_batch(env, vehicle_actions, config=None):
    runtime = getattr(env, "apollo_em_runtime", None)
    if runtime is None:
        runtime = ApolloEMRuntime(config)
        env.apollo_em_runtime = runtime
    elif config is not None:
        loaded = load_apollo_em_config(config)
        if runtime.config != loaded:
            runtime = ApolloEMRuntime(config)
            env.apollo_em_runtime = runtime
    env.apollo_em_config = deepcopy(runtime.config)
    plans = runtime.plan_batch(env, vehicle_actions)
    if len(plans) != len(env.controlled_vehicles):
        raise RuntimeError("Apollo EM batch planning did not return one plan per controlled vehicle")
    env.latest_apollo_em_plans = plans
    env.latest_apollo_em_diagnostics = [plan["diagnostics"] for plan in plans]
    for vehicle, plan in zip(env.controlled_vehicles, plans):
        vehicle.latest_apollo_em_plan = plan
    return plans

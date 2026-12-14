"""AllMerge environment adapter for the minimal Apollo EM planner port."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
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
    """Cached planner runtime with a front-to-rear batch planning dependency."""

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
        predictions = {}
        # Controlled vehicles are spawned in front-to-rear order by AllMerge.
        # Positions remain frozen; only predicted predecessor trajectories are
        # passed forward through the batch.
        for index,(ego, requested_lane_index) in enumerate(zip(vehicles,target_lane_indices)):
            lane_index = requested_lane_index or ego.lane_index
            lane = env.road.network.get_lane(lane_index)
            if not lane.is_reachable_from(ego.position):
                raise RuntimeError(f'Apollo target lane {lane_index} is unreachable')
            obstacles = snapshot_obstacles(env,ego)
            others = [v for v in vehicles if v is not ego]
            for j,other in enumerate(others):
                if id(other) in predictions:
                    pred=predictions[id(other)]
                    obstacles[j]=replace(obstacles[j],trajectory_time=pred['time'],trajectory_xy=pred['xy'],trajectory_heading=pred['heading'])
            lead=predictions[id(vehicles[index-1])] if index else None
            plan = self.planner.plan(env=env,ego=ego,lane=lane,target_lane_index=lane_index,obstacles=obstacles,lead=lead)
            plan['target_lane_index']=tuple(lane_index)
            plans.append(plan)
            predictions[id(ego)]=dict(time=np.r_[0.,plan['time_s']],xy=np.vstack((ego.position,plan['xy'])),
                                      heading=np.r_[ego.heading,plan['heading']],speed=np.r_[ego.speed,plan['speed_mps']],
                                      length=float(ego.LENGTH),width=float(ego.WIDTH))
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

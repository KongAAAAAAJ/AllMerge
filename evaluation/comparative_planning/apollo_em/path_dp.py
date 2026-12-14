"""Apollo r3.0-inspired Frenet DP path search.

The graph construction, layered sampling, quintic transition curves,
lexicographic collision/boundary cost and backtracking follow the logic in:
- modules/planning/tasks/dp_poly_path/dp_road_graph.cc
- modules/planning/tasks/dp_poly_path/trajectory_cost.cc
- modules/planning/tasks/dp_poly_path/comparable_cost.h

Apollo's ReferenceLine/PathObstacle objects are replaced by AllMerge lane and
vehicle snapshots.  The planner intentionally does not import Apollo Tasks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .geometry import (
    clamp,
    cumulative_distance,
    evaluate_polynomial,
    frenet_heading,
    frenet_to_world,
    points_on_drivable_road,
    lane_positions,
    lane_curvature,
    project_to_lane,
    quintic_coefficients,
    wrap_angle,
)
from .obstacle import ObstacleState, projected_obstacle_arrays


@dataclass
class _PathNode:
    s: float
    l: float
    dl: float
    ddl: float
    cost: tuple[int, int, float]
    previous: "_PathNode | None"
    curve: np.ndarray | None
    segment_start_s: float


class ApolloDpPathPlanner:
    DEFAULTS = {
        "sample_points_num_each_level": 3,
        "step_length_min": 40.0,
        "step_length_max": 60.0,
        "sample_look_forward_time": 4.0,
        "path_horizon_s": 4.0,
        "path_min_length_m": 40.0,
        "path_resolution_m": 1.0,
        "cost_resolution_m": 3.0,
        "path_l_cost": 6.5,
        "path_dl_cost": 8.0e3,
        "path_ddl_cost": 50.0,
        "path_l_cost_param_l0": 1.50,
        "path_l_cost_param_b": 0.40,
        "path_l_cost_param_k": 1.5,
        "path_end_l_cost": 1.0e4,
        "obstacle_collision_distance_m": 0.5,
        "obstacle_risk_distance_m": 2.0,
        "obstacle_collision_cost": 1.0e8,
        "boundary_buffer_m": 0.2,
        "sample_lateral_span_min_m": 1.2,
        "sample_lateral_span_max_m": 3.5,
    }

    def __init__(self, config: dict | None = None):
        self.config = dict(self.DEFAULTS)
        if config:
            self.config.update(config)

    def _initial_frenet(self, ego, lane):
        s0, l0 = project_to_lane(lane, ego.position)
        s0 = clamp(s0, 0.0, max(0.0, float(lane.length) - 1e-3))
        ref_heading = float(lane.heading_at(s0))
        heading_error = wrap_angle(float(ego.heading) - ref_heading)
        kappa = lane_curvature(lane, s0)
        dl0 = (1.0 - kappa * l0) * math.tan(heading_error)
        # TruckSim yaw-rate/curvature feedback is not needed to initialize the
        # path graph; Apollo's Cartesian-Frenet conversion supplies ddl0.  The
        # lane-relative curvature difference is a stable local approximation.
        speed = max(float(getattr(ego, "speed", 0.0)), 0.1)
        yaw_rate = getattr(ego, "yaw_rate_rad_s", None)
        if yaw_rate is not None and np.isfinite(yaw_rate):
            vehicle_kappa = float(yaw_rate) / speed
            ddl0 = (vehicle_kappa - kappa) * max(0.1, 1.0 - kappa * l0)
        else:
            ddl0 = 0.0
        return float(s0), float(l0), float(dl0), float(ddl0)

    def _sample_layers(self, *, lane, s0, l0, dl0, speed, ego, is_change_lane):
        cfg = self.config
        remaining = max(0.0, float(lane.length) - s0 - 0.5)
        desired_length = max(float(cfg["path_min_length_m"]), speed * float(cfg["path_horizon_s"]))
        total_length = min(desired_length, remaining)
        if total_length < 8.0:
            raise RuntimeError(
                f"Apollo DP path has insufficient reference-line length: {total_length:.2f} m"
            )
        step_length = clamp(
            speed * float(cfg["sample_look_forward_time"]),
            float(cfg["step_length_min"]),
            float(cfg["step_length_max"]),
        )
        num_levels = max(2, int(math.ceil(total_length / step_length)))
        level_s = np.linspace(s0 + total_length / num_levels, s0 + total_length, num_levels)
        samples = []
        n = max(3, int(cfg["sample_points_num_each_level"]))
        vehicle_half_width = float(getattr(ego, "WIDTH", 2.5)) * 0.5
        for s in level_s:
            half_width = float(lane.width_at(float(s))) * 0.5
            eff_right = max(0.05, half_width - vehicle_half_width - float(cfg["boundary_buffer_m"]))
            eff_left = max(0.05, half_width - vehicle_half_width - float(cfg["boundary_buffer_m"]))
            if is_change_lane:
                delta_dl = 1.2 / 20.0
                lateral_span = clamp(
                    (float(s) - s0) * (abs(dl0) + delta_dl),
                    float(cfg["sample_lateral_span_min_m"]),
                    float(cfg["sample_lateral_span_max_m"]),
                )
                right = min(-eff_right, l0)
                left = max(eff_left, l0)
                if l0 > eff_left:
                    right = max(right, l0 - lateral_span)
                if l0 < -eff_right:
                    left = min(left, l0 + lateral_span)
            else:
                right, left = -eff_right, eff_left
            lateral = np.linspace(right, left, n)
            # Keep the target reference-line center among the candidates. This
            # is useful when the initial state lies outside the target lane.
            lateral = np.unique(np.round(np.concatenate((lateral, [0.0])), 6))
            samples.append([(float(s), float(l)) for l in lateral])
        return samples, float(total_length)

    def _edge_cost(
        self,
        *,
        lane,
        env,
        ego,
        obstacles: list[ObstacleState],
        coefficients: np.ndarray,
        start_s: float,
        end_s: float,
        s0: float,
        speed: float,
        is_change_lane: bool,
        is_final: bool,
        cache: dict,
    ) -> tuple[int, int, float]:
        cfg = self.config
        length = end_s - start_s
        resolution = float(cfg["cost_resolution_m"])
        key = (start_s, end_s)
        if key not in cache:
            x = np.linspace(0., length, int(math.ceil(length/resolution))+1)
            s = start_s + x
            t = (s-s0)/max(speed,1.)
            cache[key] = (x,s,np.asarray([lane.heading_at(float(z)) for z in s]),
                          np.asarray([lane_curvature(lane,float(z)) for z in s]),
                          np.asarray([lane.width_at(float(z)) for z in s]),
                          projected_obstacle_arrays(obstacles,lane,t))
        x,s,ref_heading,kappa,widths,obs = cache[key]
        l,dl,ddl = (evaluate_polynomial(coefficients,x,k) for k in range(3))
        exp_value = np.exp(np.clip(-cfg['path_l_cost_param_k']*(np.abs(l)-cfg['path_l_cost_param_l0']),-40,40))
        smooth = np.sum((l*l*cfg['path_l_cost']*(cfg['path_l_cost_param_b']+exp_value)/(1+exp_value)
                         + dl*dl*cfg['path_dl_cost'] + ddl*ddl*cfg['path_ddl_cost'])*(length/(len(x)-1)))
        ego_length,ego_width = float(ego.LENGTH),float(ego.WIDTH)
        heading = ref_heading + np.arctan2(dl,1-kappa*l)
        direction = np.stack((np.cos(heading),np.sin(heading)),axis=1)
        normal = np.stack((-direction[:,1],direction[:,0]),axis=1)
        world = lane_positions(lane,s,l)
        signs = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
        corners = world[:,None,:]+signs[None,:,0,None]*ego_length/2*direction[:,None,:]+signs[None,:,1,None]*ego_width/2*normal[:,None,:]
        boundary = not points_on_drivable_road(env,corners).all()
        if not is_change_lane:
            boundary |= bool(np.any(np.abs(l)+ego_width/2+cfg['boundary_buffer_m']>widths/2))
        half_s = (ego_length+np.asarray([o.length for o in obstacles]))/2+cfg['obstacle_collision_distance_m']
        half_l = (ego_width+np.asarray([o.width for o in obstacles]))/2+0.25
        dx = np.abs(s[:,None]-obs[:,:,0])-half_s
        dy = np.abs(l[:,None]-obs[:,:,1])-half_l
        collision = (dx<=0)&(dy<=0)
        clearance = np.hypot(np.maximum(dx,0),np.maximum(dy,0))
        risk = np.where(collision,cfg['obstacle_collision_cost'],np.where(clearance<cfg['obstacle_risk_distance_m'],20/(1+np.exp(-np.clip((cfg['obstacle_risk_distance_m']-clearance)*2,-40,40))),0))
        if is_final:
            smooth += abs(l[-1])*cfg['path_end_l_cost']
        return int(collision.any()), int(boundary), float(smooth+np.sum(risk))

    @staticmethod
    def _combine_cost(previous, edge):
        return (
            max(int(previous[0]), int(edge[0])),
            max(int(previous[1]), int(edge[1])),
            float(previous[2]) + float(edge[2]),
        )

    def plan(self, *, env, ego, lane, target_lane_index, obstacles=None) -> dict:
        obstacles = list(obstacles or [])
        s0, l0, dl0, ddl0 = self._initial_frenet(ego, lane)
        speed = max(float(getattr(ego, "speed", 0.0)), 0.5)
        is_change_lane = tuple(getattr(ego, "lane_index", ())) != tuple(target_lane_index or ())
        layers, total_length = self._sample_layers(
            lane=lane, s0=s0, l0=l0, dl0=dl0, speed=speed,
            ego=ego, is_change_lane=is_change_lane,
        )
        initial = _PathNode(s0, l0, dl0, ddl0, (0, 0, 0.0), None, None, s0)
        previous_nodes = [initial]
        cache = {}
        for layer_index, points in enumerate(layers):
            current_nodes = []
            for node_s, node_l in points:
                best = None
                for previous in previous_nodes:
                    segment_length = node_s - previous.s
                    if segment_length <= 1e-5:
                        continue
                    curve = quintic_coefficients(
                        previous.l, previous.dl, previous.ddl,
                        node_l, 0.0, 0.0, segment_length,
                    )
                    if np.max(np.abs(evaluate_polynomial(curve, np.linspace(0, segment_length, 8)))) > 20.0:
                        continue
                    edge = self._edge_cost(
                        lane=lane, env=env, ego=ego, obstacles=obstacles,
                        coefficients=curve, start_s=previous.s, end_s=node_s,
                        s0=s0, speed=speed, is_change_lane=is_change_lane,
                        is_final=(layer_index == len(layers) - 1), cache=cache,
                    )
                    total = self._combine_cost(previous.cost, edge)
                    if best is None or total < best[0]:
                        best = (total, previous, curve)
                # Apollo also tries a direct connection from the initial point
                # to nodes on levels >= 2, avoiding an unnecessary waypoint.
                if layer_index >= 1:
                    segment_length = node_s - s0
                    curve = quintic_coefficients(l0, dl0, ddl0, node_l, 0.0, 0.0, segment_length)
                    if np.max(np.abs(evaluate_polynomial(curve, np.linspace(0, segment_length, 8)))) <= 20.0:
                        edge = self._edge_cost(
                            lane=lane, env=env, ego=ego, obstacles=obstacles,
                            coefficients=curve, start_s=s0, end_s=node_s,
                            s0=s0, speed=speed, is_change_lane=is_change_lane,
                            is_final=(layer_index == len(layers) - 1), cache=cache,
                        )
                        total = self._combine_cost(initial.cost, edge)
                        if best is None or total < best[0]:
                            best = (total, initial, curve)
                if best is not None:
                    current_nodes.append(
                        _PathNode(node_s, node_l, 0.0, 0.0, best[0], best[1], best[2], best[1].s)
                    )
            if not current_nodes:
                raise RuntimeError(f"Apollo DP path graph has no feasible node at layer {layer_index}")
            previous_nodes = current_nodes

        best_end = min(previous_nodes, key=lambda item: item.cost)
        chain = []
        node = best_end
        while node is not None and node.previous is not None:
            chain.append(node)
            node = node.previous
        chain.reverse()
        if not chain:
            raise RuntimeError("Apollo DP path graph returned an empty path")

        sample_s, sample_l, sample_dl, sample_ddl = [s0], [l0], [dl0], [ddl0]
        for segment_index, segment in enumerate(chain):
            start_s = float(segment.previous.s)
            end_s = float(segment.s)
            length = end_s - start_s
            step = float(self.config["path_resolution_m"])
            local_samples = np.arange(step, length + 1e-8, step, dtype=np.float64)
            if local_samples.size == 0 or local_samples[-1] < length - 1e-6:
                local_samples = np.append(local_samples, length)
            for local_s in local_samples:
                sample_s.append(start_s + float(local_s))
                sample_l.append(float(evaluate_polynomial(segment.curve, local_s, 0)))
                sample_dl.append(float(evaluate_polynomial(segment.curve, local_s, 1)))
                sample_ddl.append(float(evaluate_polynomial(segment.curve, local_s, 2)))

        path_s = np.asarray(sample_s, dtype=np.float64)
        path_l = np.asarray(sample_l, dtype=np.float64)
        path_dl = np.asarray(sample_dl, dtype=np.float64)
        path_ddl = np.asarray(sample_ddl, dtype=np.float64)
        xy = np.stack([frenet_to_world(lane, s, l) for s, l in zip(path_s, path_l)], axis=0)
        heading = np.asarray([
            frenet_heading(lane, s, l, dl)
            for s, l, dl in zip(path_s, path_l, path_dl)
        ], dtype=np.float64)
        path_u = cumulative_distance(xy)
        if len(path_u) < 2 or path_u[-1] <= 1e-3:
            raise RuntimeError("Apollo DP path has negligible arc length")
        return {
            "path_s": path_s,
            "path_l": path_l,
            "path_dl": path_dl,
            "path_ddl": path_ddl,
            "path_u": path_u,
            "xy": xy,
            "heading": heading,
            "initial_frenet": np.asarray([s0, l0, dl0, ddl0], dtype=np.float64),
            "path_length_m": float(path_u[-1]),
            "is_change_lane": bool(is_change_lane),
            "dp_path_cost": {
                "collision": int(best_end.cost[0]),
                "out_of_boundary": int(best_end.cost[1]),
                "total": float(best_end.cost[2]),
            },
            "sample_layers": int(len(layers)),
            "sample_nodes": int(sum(len(layer) for layer in layers)),
        }

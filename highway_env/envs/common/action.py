import functools
import itertools
from asyncio import ALL_COMPLETED
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Union, Any

import numpy as np
from gymnasium import spaces
from matplotlib.font_manager import fontManager
from networkx import weisfeiler_lehman_subgraph_hashes
from sphinx.ext.autodoc import import_module

from highway_env import utils
from highway_env.utils import Vector, vehicle_info_save
from highway_env.vehicle.controller import MDPVehicle, LEADVehicle, FOLLOWVehicle
from highway_env.vehicle.dynamics import BicycleVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.Decision_maker import COALITION_GAME_MAKER, RULE_MAKER

if TYPE_CHECKING:
    from highway_env.envs.common.abstract import AbstractEnv

# Kong add
from itertools import product
import gurobipy as gp
from gurobipy import GRB, quicksum
import copy
from highway_env.vehicle.planner import PolyPlanner

Action = Union[int, np.ndarray]


class ActionType(object):
    """A type of action_num specifies its definition space, and how actions are executed in the environment"""

    def __init__(self, env: "AbstractEnv", **kwargs) -> None:
        self.env = env
        self.__controlled_vehicle = None

    def space(self) -> spaces.Space:
        """The action_num space."""
        raise NotImplementedError

    @property
    def vehicle_class(self) -> Callable:
        """
        The class of a vehicle able to execute the action_num.

        Must return a subclass of :py:class:`highway_env.vehicle.kinematics.Vehicle`.
        """
        raise NotImplementedError

    def act(self, action: Action) -> None:
        """
        Execute the action_num on the ego-vehicle.

        Most of the action_num mechanics are actually implemented in vehicle.act(action_num), where
        vehicle is an instance of the specified :py:class:`highway_env.envs.common.action_num.ActionType.vehicle_class`.
        Must some pre-processing can be applied to the action_num based on the ActionType configurations.

        :param action: the action_num to execute
        """
        raise NotImplementedError

    def get_available_actions(self):
        """
        For discrete action_num space, return the list of available actions.
        """
        raise NotImplementedError

    @property
    def controlled_vehicle(self):
        """The vehicle acted upon.

        If not set, the first controlled vehicle is used by default."""
        return self.__controlled_vehicle or self.env.vehicle

    @controlled_vehicle.setter
    def controlled_vehicle(self, vehicle):
        self.__controlled_vehicle = vehicle


class ContinuousAction(ActionType):
    """
    An continuous action_num space for throttle and/or steering angle.

    If both throttle and steering are enabled, they are set in this order: [throttle, steering]

    The space intervals are always [-1, 1], but are mapped to throttle/steering intervals through configurations.
    """

    ACCELERATION_RANGE = (-5, 5.0)
    """Acceleration range: [-x, x], in m/s²."""

    STEERING_RANGE = (-np.pi / 4, np.pi / 4)
    """Steering angle range: [-x, x], in rad."""

    def __init__(
            self,
            env: "AbstractEnv",
            acceleration_range: Optional[Tuple[float, float]] = None,
            steering_range: Optional[Tuple[float, float]] = None,
            speed_range: Optional[Tuple[float, float]] = None,
            longitudinal: bool = True,
            lateral: bool = True,
            dynamical: bool = False,
            clip: bool = True,
            **kwargs
    ) -> None:
        """
        Create a continuous action_num space.

        :param env: the environment
        :param acceleration_range: the range of acceleration values [m/s²]
        :param steering_range: the range of steering values [rad]
        :param speed_range: the range of reachable speeds [m/s]
        :param longitudinal: enable throttle control
        :param lateral: enable steering control
        :param dynamical: whether to simulate dynamics (i.e. friction) rather than kinematics
        :param clip: clip action_num to the defined range
        """
        super().__init__(env)
        self.acceleration_range = (
            acceleration_range if acceleration_range else self.ACCELERATION_RANGE
        )
        self.steering_range = steering_range if steering_range else self.STEERING_RANGE
        self.speed_range = speed_range
        self.lateral = lateral
        self.longitudinal = longitudinal
        if not self.lateral and not self.longitudinal:
            raise ValueError(
                "Either longitudinal and/or lateral control must be enabled"
            )
        self.dynamical = dynamical
        self.clip = clip
        self.size = 2 if self.lateral and self.longitudinal else 1
        self.last_action = np.zeros(self.size)

    def space(self) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, shape=(self.size,), dtype=np.float32)

    @property
    def vehicle_class(self) -> Callable:
        return Vehicle if not self.dynamical else BicycleVehicle

    def get_action(self, action: np.ndarray):
        if self.clip:
            action = np.clip(action, -1, 1)
        if self.speed_range:
            (
                self.controlled_vehicle.MIN_SPEED,
                self.controlled_vehicle.MAX_SPEED,
            ) = self.speed_range
        if self.longitudinal and self.lateral:
            return {
                "acceleration": utils.lmap(action[0], [-1, 1], self.acceleration_range),
                "steering": utils.lmap(action[1], [-1, 1], self.steering_range),
            }
        elif self.longitudinal:
            return {
                "acceleration": utils.lmap(action[0], [-1, 1], self.acceleration_range),
                "steering": 0,
            }
        elif self.lateral:
            return {
                "acceleration": 0,
                "steering": utils.lmap(action[0], [-1, 1], self.steering_range),
            }

    def act(self, action: np.ndarray) -> None:
        self.controlled_vehicle.act(self.get_action(action))
        self.last_action = action


class DiscreteAction(ContinuousAction):
    def __init__(
            self,
            env: "AbstractEnv",
            acceleration_range: Optional[Tuple[float, float]] = None,
            steering_range: Optional[Tuple[float, float]] = None,
            longitudinal: bool = True,
            lateral: bool = True,
            dynamical: bool = False,
            clip: bool = True,
            actions_per_axis: int = 3,
            **kwargs
    ) -> None:
        super().__init__(
            env,
            acceleration_range=acceleration_range,
            steering_range=steering_range,
            longitudinal=longitudinal,
            lateral=lateral,
            dynamical=dynamical,
            clip=clip,
        )
        self.actions_per_axis = actions_per_axis

    def space(self) -> spaces.Discrete:
        return spaces.Discrete(self.actions_per_axis ** self.size)

    def act(self, action: int) -> None:
        cont_space = super().space()
        axes = np.linspace(cont_space.low, cont_space.high, self.actions_per_axis).T
        all_actions = list(itertools.product(*axes))
        super().act(all_actions[action])


class DiscreteMetaAction(ActionType):
    """
    An discrete action_num space of meta-actions: lane changes, and cruise control set-point.
    """

    ACTIONS_ALL = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
    """A mapping of action_num indexes to labels."""

    ACTIONS_LONGI = {0: "SLOWER", 1: "IDLE", 2: "FASTER"}
    """A mapping of longitudinal action_num indexes to labels."""

    ACTIONS_LAT = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT"}
    """A mapping of lateral action_num indexes to labels."""

    def __init__(
            self,
            env: "AbstractEnv",
            longitudinal: bool = True,
            lateral: bool = True,
            target_speeds: Optional[Vector] = None,
            **kwargs
    ) -> None:
        """
        Create a discrete action_num space of meta-actions.

        :param env: the environment
        :param longitudinal: include longitudinal actions
        :param lateral: include lateral actions
        :param target_speeds: the list of speeds the vehicle is able to track
        """
        super().__init__(env)
        self.longitudinal = longitudinal
        self.lateral = lateral
        self.target_speeds = (
            np.array(target_speeds)
            if target_speeds is not None
            else MDPVehicle.DEFAULT_TARGET_SPEEDS
        )
        self.actions = (
            self.ACTIONS_ALL
            if longitudinal and lateral
            else self.ACTIONS_LONGI
            if longitudinal
            else self.ACTIONS_LAT
            if lateral
            else None
        )
        if self.actions is None:
            raise ValueError(
                "At least longitudinal or lateral actions must be included"
            )
        self.actions_indexes = {v: k for k, v in self.actions.items()}

    def space(self) -> spaces.Space:
        # return spaces.Discrete(len(self.actions))
        return spaces.Discrete(len(self.actions) ** self.env.config["controlled_vehicles"])

    @property
    def vehicle_class(self) -> Callable:
        return functools.partial(MDPVehicle, target_speeds=self.target_speeds)

    def act(self, action: Union[int, np.ndarray]) -> None:
        self.controlled_vehicle.act(self.actions[int(action)])

    def get_available_actions(self) -> List[int]:
        """
        Get the list of currently available actions.

        Lane changes are not available on the boundary of the road, and speed changes are not available at
        maximal or minimal speed.

        :return: the list of available actions
        """
        actions = [self.actions_indexes["IDLE"]]
        network = self.controlled_vehicle.road.network
        for l_index in network.side_lanes(self.controlled_vehicle.lane_index):
            if (
                    l_index[2] < self.controlled_vehicle.lane_index[2]
                    and network.get_lane(l_index).is_reachable_from(
                self.controlled_vehicle.position
            )
                    and self.lateral
            ):
                actions.append(self.actions_indexes["LANE_LEFT"])
            if (
                    l_index[2] > self.controlled_vehicle.lane_index[2]
                    and network.get_lane(l_index).is_reachable_from(
                self.controlled_vehicle.position
            )
                    and self.lateral
            ):
                actions.append(self.actions_indexes["LANE_RIGHT"])
        if (
                self.controlled_vehicle.speed_index
                < self.controlled_vehicle.target_speeds.size - 1
                and self.longitudinal
        ):
            actions.append(self.actions_indexes["FASTER"])
        if self.controlled_vehicle.speed_index > 0 and self.longitudinal:
            actions.append(self.actions_indexes["SLOWER"])
        return actions


# Kong added
class DiscreteAndContinuousMetaAction(ActionType):
    """
    A discrete action_num space of meta-actions: lane changes, but with continuous acceleration.
    """

    ACTIONS_ALL = {0: "LANE_LEFT", 1: "LANE_RIGHT", 2: "LANE_KEEP"}
    """A mapping of action_num indexes to labels."""

    ACTIONS_LONGI = {2: "LANE_KEEP"}
    """A mapping of longitudinal action_num indexes to labels."""

    ACTIONS_LAT = {0: "LANE_LEFT", 1: "LANE_RIGHT"}
    """A mapping of lateral action_num indexes to labels."""

    def __init__(
            self,
            env: "AbstractEnv",
            longitudinal: bool = True,
            lateral: bool = True,
            target_speeds: Optional[Vector] = None,
            **kwargs
    ) -> None:
        """
        Create a discrete action_num space of meta-actions.

        :param env: the environment
        :param longitudinal: include longitudinal actions
        :param lateral: include lateral actions
        :param target_speeds: the list of speeds the vehicle is able to track
        """
        super().__init__(env)
        self.longitudinal = longitudinal
        self.lateral = lateral
        self.target_speeds = (
            np.array(target_speeds)
            if target_speeds is not None
            else MDPVehicle.DEFAULT_TARGET_SPEEDS
        )
        self.actions = (
            self.ACTIONS_ALL
            if longitudinal and lateral
            else self.ACTIONS_LONGI
            if longitudinal
            else self.ACTIONS_LAT
            if lateral
            else None
        )
        if self.actions is None:
            raise ValueError(
                "At least longitudinal or lateral actions must be included"
            )
        self.actions_indexes = {v: k for k, v in self.actions.items()}

    def space(self) -> spaces.Space:
        return spaces.Discrete(len(self.actions))

    @property
    def vehicle_class(self) -> Callable:
        return functools.partial(FOLLOWVehicle, target_speeds=self.target_speeds)

    def act(
            self,
            action: Union[int, np.ndarray],
            lane_index: Tuple[str, str, int] = ("0", "0", 2),
            acceleration: float = 0,
            planner_flag: dict = None,
            index_group: list = None,
            car_id: int = None,
            controlled_vehicles: list = None,
    ) -> None:
        self.controlled_vehicle.act(self.actions[int(action)], lane_index, acceleration, planner_flag, index_group, car_id, controlled_vehicles)
        # self.controlled_vehicle.act(self.actions[int(action)])

    def get_available_actions(self) -> List[int]:
        """
        Get the list of currently available actions.

        Lane changes are not available on the boundary of the road, and speed changes are not available at
        maximal or minimal speed.

        :return: the list of available actions
        """
        actions = [self.actions_indexes["IDLE"]]
        network = self.controlled_vehicle.road.network
        for l_index in network.side_lanes(self.controlled_vehicle.lane_index):
            if (
                    l_index[2] < self.controlled_vehicle.lane_index[2]
                    and network.get_lane(l_index).is_reachable_from(
                self.controlled_vehicle.position
            )
                    and self.lateral
            ):
                actions.append(self.actions_indexes["LANE_LEFT"])
            if (
                    l_index[2] > self.controlled_vehicle.lane_index[2]
                    and network.get_lane(l_index).is_reachable_from(
                self.controlled_vehicle.position
            )
                    and self.lateral
            ):
                actions.append(self.actions_indexes["LANE_RIGHT"])
        if (
                self.controlled_vehicle.speed_index
                < self.controlled_vehicle.target_speeds.size - 1
                and self.longitudinal
        ):
            actions.append(self.actions_indexes["FASTER"])
        if self.controlled_vehicle.speed_index > 0 and self.longitudinal:
            actions.append(self.actions_indexes["SLOWER"])
        return actions


class MultiAgentAction(ActionType):
    GROUPS = {
        0: [0, [1, 2]],
        1: [[0, 1], 2],
        2: [0, 1, 2],
        3: [[0, 1, 2]],
    }
    LANE_CENTER_Y = {
        0: 0,
        1: 4,
        2: 8
    }
    LANE_WIDTH = 4

    ACC_MAX = 2
    ACC_MIN = -6

    TTC_MIN = 0  # 0.2

    MIN_COST = -1e6

    A_MATRIX = np.ones(4)
    SPLIT_A_MATRIX = np.array([[0, 0, 1, 0],
                               [0, 0, 1, 0],
                               [0, 0, 0, 0],
                               [1, 1, 1, 0]])

    MERGE_A_MATRIX = np.array([[0, 1, 0, 1],
                               [1, 0, 0, 1],
                               [1, 1, 0, 1],
                               [0, 0, 0, 0]])
    SPLIT_AND_MERGE_MATRIX = np.array([[0, 1, 0, 0],
                                       [1, 0, 0, 0],
                                       [0, 0, 0, 0],
                                       [0, 0, 0, 0]])

    KEEP_A_MATRIX = np.eye(4)

    def __init__(
        self,
        env: "AbstractEnv",
        action_config: dict,
        **kwargs
    ) -> None:
        super().__init__(env)

        self.action_config = action_config
        self.agents_action_types = []

        for vehicle in self.env.controlled_vehicles:
            action_type = action_factory(
                self.env,
                self.action_config,
            )
            action_type.controlled_vehicle = vehicle
            self.agents_action_types.append(
                action_type
            )

        self.index_before_merge = [[0, 1, 2]]
        self.ref_actions = None
        self.ref_lane_index = None

    def space(self) -> spaces.Space:
        return spaces.Discrete(4)

    @property
    def vehicle_class(self) -> Callable:
        return action_factory(
            self.env,
            self.action_config,
        ).vehicle_class

    def _build_planner_features(
        self,
        vehicle_actions,
        planner_flag,
    ):
        """Build scene features and optional legacy planner anchors.

        The unified expert capture stage always disables ``features.anchors``. In that
        case no Anchor Builder is imported or instantiated; A1 anchors are
        generated later from the saved raw dataset.
        """
        if not planner_flag.get("state", False):
            return None

        from highway_env.planner.feature_builder import AllMergeFeatureBuilder

        feature_config = planner_flag.get("features", {})
        feature_builder = getattr(
            self.env, "planner_feature_builder", None
        )
        if feature_builder is None:
            feature_builder = AllMergeFeatureBuilder(
                env=self.env, config=feature_config
            )
            self.env.planner_feature_builder = feature_builder

        target_lane_indices = vehicle_actions["lane index"]
        features = feature_builder.build_batch(
            target_lane_indices=target_lane_indices,
        )

        # Full live road geometry is exported independently from A1/A2.
        road_cfg = dict(feature_config.get("road_geometry", {}) or {})
        if bool(road_cfg.get("enabled", False)):
            self.env.latest_planner_road_geometry = (
                feature_builder.build_road_geometry_batch(target_lane_indices)
            )
        else:
            self.env.latest_planner_road_geometry = None

        # Only instantiate the legacy online Anchor Builder when explicitly
        # enabled. The unified expert capture stage leaves it disabled.
        anchors_cfg = dict(feature_config.get("anchors", {}) or {})
        if bool(anchors_cfg.get("enabled", True)):
            from highway_env.planner.anchor_builder import AllMergeAnchorBuilder

            anchor_builder = getattr(
                self.env, "planner_anchor_builder", None
            )
            if anchor_builder is None:
                anchor_builder = AllMergeAnchorBuilder(config=anchors_cfg)
                self.env.planner_anchor_builder = anchor_builder
            features.update(
                anchor_builder.build_batch(
                    features=features,
                    target_accelerations=vehicle_actions["acceleration"],
                )
            )

        self.env.latest_planner_features = features
        return features

    def _run_diffusion_shadow(
        self,
        features,
        planner_flag,
        target_lane_indices=None,
    ):
        """Run Diffusion inference with optional online A1 anchors and JTP projection."""
        if features is None:
            return

        diffusion_config = dict(planner_flag.get("Diffusion", {}) or {})
        config_yaml = diffusion_config.get("config_yaml")
        if config_yaml is not None:
            from highway_env.planner.diffusion.config.experiment import load_mode_yaml, runtime_settings
            effective = runtime_settings(load_mode_yaml(config_yaml))
            effective.update({key: value for key, value in diffusion_config.items()
                              if key != "config_yaml"})
            diffusion_config = effective
        shadow_enabled = bool(diffusion_config.get("shadow_enabled", False))
        trajectory_execution_enabled = bool(
            diffusion_config.get("diffusion_execution_enabled", False))
        jtp_enabled = bool(diffusion_config.get("jtp_enabled", False))
        jtp_control_execution_enabled = bool(
            diffusion_config.get("jtp_control_execution_enabled", False))
        output_space = str(diffusion_config.get("output_space", "trajectory")).lower()

        if jtp_enabled and output_space != "control":
            raise RuntimeError("JTP requires Planner.Diffusion.output_space='control'")
        if jtp_control_execution_enabled and not jtp_enabled:
            raise RuntimeError("jtp_control_execution_enabled requires jtp_enabled=True")
        if trajectory_execution_enabled and not diffusion_config.get(
            "diffusion_spline_enabled", False
        ):
            raise RuntimeError(
                "Trajectory-space Diffusion execution requires diffusion_spline_enabled=True"
            )
        if not (shadow_enabled or trajectory_execution_enabled or jtp_enabled
                or jtp_control_execution_enabled):
            return

        from highway_env.planner.diffusion.inference.runtime import DiffusionPlannerRuntime

        runtime = getattr(self.env, "diffusion_planner_runtime", None)
        if runtime is None:
            runtime = DiffusionPlannerRuntime(diffusion_config)
            self.env.diffusion_planner_runtime = runtime

        jtp_inputs = None
        control_delegate = getattr(runtime, "_control_delegate", None)
        is_k2_control_runtime = (
            control_delegate is not None
            and getattr(control_delegate.model.vehicle_model, "kind", None) == "koopman_k2"
        )
        if jtp_enabled or is_k2_control_runtime:
            from highway_env.planner.diffusion.config.experiment import resolve_repo_file
            from highway_env.planner.diffusion.inference.jtp_context import LiveK2ContextBuilder
            from highway_env.planner.diffusion.projection.config import load_jtp_config

            runtime_context_path = resolve_repo_file(
                diffusion_config.get(
                    "jtp_config", "configs/projection/jtp.yaml"))
            builder = getattr(self.env, "jtp_live_context_builder", None)
            if (builder is None or
                    getattr(builder, "config_path", None) != str(runtime_context_path)):
                builder = LiveK2ContextBuilder(load_jtp_config(runtime_context_path))
                builder.config_path = str(runtime_context_path)
                self.env.jtp_live_context_builder = builder

            live = builder.build(self.env)
            self.env.latest_diffusion_jtp_context_status = live.get("status", "unknown")
            if not live.get("ready", False):
                # Five synchronized 10-Hz states and four applied controls are
                # required by K2. Do not invoke the K2 model with fabricated
                # history during the initial warm-up or after a timing gap.
                self.env.latest_diffusion_output = None
                self.env.latest_diffusion_jtp_diagnostics = {
                    "status": live.get("status"),
                    "history_state_counts": live.get("history_state_counts"),
                    "history_control_counts": live.get("history_control_counts"),
                }
                self.env.latest_diffusion_jtp_status = str(live.get("status", "history_warmup"))
                for vehicle in self.env.controlled_vehicles:
                    vehicle.latest_diffusion_jtp_projector_constraints_satisfied = False
                    vehicle.latest_diffusion_jtp_status = live.get("status", "history_warmup")
                    vehicle.latest_diffusion_jtp_applied = False
                    vehicle.latest_diffusion_control_sequence = None
                return
            features.update(live["context"])
            if jtp_enabled:
                jtp_inputs = live

        # Control-space Candidate Scoring needs full-resolution live road
        # geometry for every anchor strategy. A1 uses its recorded sampling
        # settings for both anchor generation and candidate evaluation.
        a1_road_geometry = None
        anchor_manager = getattr(getattr(runtime, "model", None), "anchor_manager", None)
        is_control_runtime = getattr(runtime, "output_space", None) == "control"
        if is_control_runtime:
            feature_builder = getattr(self.env, "planner_feature_builder", None)
            if feature_builder is None:
                raise RuntimeError("Control-space Candidate Scoring requires the live planner feature builder")
            if getattr(anchor_manager, "runtime_kind", None) == "a1":
                feature_builder.config["road_geometry"] = dict(
                    anchor_manager.road_geometry_config
                )
            a1_road_geometry = feature_builder.build_road_geometry_batch(
                target_lane_indices
            )
            self.env.latest_planner_road_geometry = a1_road_geometry

        output = runtime.infer(
            features, jtp_inputs=jtp_inputs, a1_road_geometry=a1_road_geometry,
            platoon_inputs=dict(
                time_s=float(self.env.time)-1./float(self.env.config['policy_frequency']),
                vehicle_ids=[id(v) for v in self.env.controlled_vehicles],
                dimensions=[[float(v.LENGTH), float(v.WIDTH)] for v in self.env.controlled_vehicles],
                pose0=[[float(v.position[0]), float(v.position[1]), float(v.heading)]
                       for v in self.env.controlled_vehicles],
                current_controls=[[float(v.action['acceleration']), float(v.action['steering'])]
                                  for v in self.env.controlled_vehicles],
            ) if is_control_runtime else None,
        )
        self.env.latest_diffusion_output = output
        self.env.latest_diffusion_jtp_diagnostics = output.get("jtp_diagnostics", {})
        self.env.latest_diffusion_jtp_status = str(output.get("jtp_status", "unknown"))
        self._publish_diffusion_runtime_trajectories(output, diffusion_config)

    def _publish_diffusion_runtime_trajectories(
        self,
        output,
        diffusion_config,
    ):
        """Publish selected sparse/dense paths without changing mode selection."""
        # STAGE_A_SPLINE_RUNTIME_V1
        selected_sparse = np.asarray(
            output["trajectory"],
            dtype=np.float32,
        )
        self.env.latest_diffusion_sparse_trajectory = selected_sparse.copy()

        vehicles = list(self.env.controlled_vehicles)
        controls_raw = output.get("control")
        controls_nominal_raw = output.get("control_nominal")
        jtp_constraints_satisfied = bool(np.asarray(
            output.get("jtp_projector_constraints_satisfied", False)).reshape(-1)[0])
        jtp_applied = bool(np.asarray(output.get("jtp_applied", False)).reshape(-1)[0])
        jtp_status = str(output.get("jtp_status", "disabled"))
        if controls_raw is not None:
            controls = np.asarray(controls_raw, dtype=np.float32)
            if controls.ndim != 3 or controls.shape[0] != len(vehicles) or controls.shape[-1] != 2:
                raise RuntimeError(
                    f"Invalid Diffusion control output shape {controls.shape}; "
                    f"expected [N,H,2] with N={len(vehicles)}"
                )
            controls_nominal = (None if controls_nominal_raw is None else
                                np.asarray(controls_nominal_raw, dtype=np.float32))
            for ego_idx, vehicle in enumerate(vehicles):
                vehicle.latest_diffusion_control_sequence = controls[ego_idx].copy()
                vehicle.latest_diffusion_control_nominal = (
                    None if controls_nominal is None else controls_nominal[ego_idx].copy())
                vehicle.latest_diffusion_jtp_projector_constraints_satisfied = jtp_constraints_satisfied
                vehicle.latest_diffusion_jtp_applied = jtp_applied
                vehicle.latest_diffusion_jtp_status = jtp_status
        else:
            for vehicle in vehicles:
                vehicle.latest_diffusion_control_sequence = None
                vehicle.latest_diffusion_control_nominal = None
                vehicle.latest_diffusion_jtp_projector_constraints_satisfied = False
                vehicle.latest_diffusion_jtp_applied = False
                vehicle.latest_diffusion_jtp_status = jtp_status
        if selected_sparse.shape[0] != len(vehicles):
            raise RuntimeError(
                "Diffusion batch/controlled-vehicle mismatch: "
                f"batch={selected_sparse.shape[0]}, vehicles={len(vehicles)}"
            )

        dense_local_raw = output.get("trajectory_dense")
        if dense_local_raw is None:
            self.env.latest_diffusion_dense_trajectory = None
            self.env.latest_diffusion_dense_trajectory_world = None
            for ego_idx, vehicle in enumerate(vehicles):
                vehicle.latest_diffusion_sparse_trajectory = (
                    selected_sparse[ego_idx].copy()
                )
                vehicle.latest_diffusion_dense_trajectory = None
                vehicle.latest_diffusion_dense_trajectory_world = None
            return

        from highway_env.planner.geometry import (
            ego_to_world_point,
            ego_to_world_vector,
        )

        dense_local = np.asarray(dense_local_raw, dtype=np.float32)
        dense_velocity_raw = output.get("trajectory_dense_velocity")
        if dense_velocity_raw is None:
            origin = np.zeros_like(dense_local[:, :1])
            dense_velocity_raw = np.diff(
                np.concatenate((origin, dense_local), axis=1), axis=1
            ) / 0.1
        dense_velocity_local = np.asarray(dense_velocity_raw, dtype=np.float32)
        dense_time = np.asarray(
            output["trajectory_dense_time_s"],
            dtype=np.float32,
        )

        if dense_local.shape[:2] != (len(vehicles), dense_time.shape[0]):
            raise RuntimeError(
                "Unexpected dense Diffusion trajectory shape: "
                f"{dense_local.shape}, time={dense_time.shape}"
            )

        world_batch = []
        for ego_idx, vehicle in enumerate(vehicles):
            origin_position = np.asarray(vehicle.position, dtype=np.float32).copy()
            origin_heading = float(vehicle.heading)
            world_xy = ego_to_world_point(
                dense_local[ego_idx],
                origin_position,
                origin_heading,
            )
            world_velocity = ego_to_world_vector(
                dense_velocity_local[ego_idx],
                origin_heading,
            )
            speed = np.linalg.norm(world_velocity, axis=-1)
            heading = np.arctan2(
                world_velocity[:, 1],
                world_velocity[:, 0],
            ).astype(np.float32)
            heading[speed < 1e-4] = np.float32(origin_heading)

            vehicle.latest_diffusion_sparse_trajectory = (
                selected_sparse[ego_idx].copy()
            )
            vehicle.latest_diffusion_dense_trajectory = (
                dense_local[ego_idx].copy()
            )
            vehicle.latest_diffusion_dense_trajectory_world = world_xy.copy()
            vehicle.latest_diffusion_dense_velocity_world = world_velocity.copy()
            vehicle.latest_diffusion_dense_heading_world = heading.copy()
            vehicle.latest_diffusion_dense_time_s = dense_time.copy()
            vehicle.latest_diffusion_planning_origin_position = origin_position
            vehicle.latest_diffusion_planning_origin_heading = origin_heading
            tracking = self.env.config["Planner"].get("TrajectoryTracking", {})
            if tracking.get("enabled", False) and tracking.get("trace_execution_mode") == "pure_pursuit":
                vehicle.latest_comparative_trajectory_plan = {
                    "xy": world_xy.copy(), "time_s": dense_time.copy(),
                    "heading": heading.copy(), "speed_mps": speed.copy(),
                    "accel_mps2": controls[ego_idx, :, 0].copy(),
                    "source": "Diffusion-Pure-Pursuit",
                }
            world_batch.append(world_xy)

        self.env.latest_diffusion_dense_trajectory = dense_local.copy()
        self.env.latest_diffusion_dense_trajectory_world = np.stack(
            world_batch,
            axis=0,
        )
        # Shared episode-runner contract: TRACE plans are already in world
        # coordinates and retain their own control-space execution path.
        self.env.latest_comparative_trajectory_world = (
            self.env.latest_diffusion_dense_trajectory_world.copy()
        )
        self.env.latest_comparative_plan_diagnostics = [{
            "source": "Diffusion-Joint-Trajectory-Projection-Control",
            "jtp_status": jtp_status,
            "jtp_constraints_satisfied": jtp_constraints_satisfied,
        } for _ in vehicles]

        diagnostic_keys = (
            "spline_decode_ms",
            "spline_sparse_point_count",
            "spline_dense_point_count",
            "spline_dense_dt",
            "spline_max_abs_waypoint_interpolation_error",
            "spline_max_curvature",
            "spline_mean_abs_curvature",
            "spline_max_abs_delta_curvature",
        )
        diagnostics = {}
        for key in diagnostic_keys:
            if key in output:
                array = np.asarray(output[key]).reshape(-1)
                if array.size:
                    diagnostics[key] = float(array[0])
        self.env.latest_diffusion_spline_diagnostics = diagnostics

    def _build_expert_trajectory(self, planner_flag):
        """Publish the aligned Polynomial expert path without anchor matching.

        The unified expert capture stage stores scene observations, live road geometry and
        expert trajectories. A1 anchors are generated offline from this raw
        dataset, so this runtime path must not depend on coarse_trajectories,
        mode_valid_mask or ExpertTrajectoryAligner.
        """
        self.env.latest_expert_trajectory = None

        trajectory_config = planner_flag.get("ExpertTrajectory", {})
        if not trajectory_config.get("enabled", False):
            return None
        if not planner_flag.get("state", False):
            return None
        if planner_flag.get("type") != "Polynomial":
            raise RuntimeError(
                "Expert trajectory export requires Planner.type='Polynomial'"
            )

        diffusion_runtime_config = dict(planner_flag.get("Diffusion", {}) or {})
        config_yaml = diffusion_runtime_config.get("config_yaml")
        if config_yaml is not None:
            from highway_env.planner.diffusion.config.experiment import (
                load_mode_yaml,
                runtime_settings,
            )
            effective = runtime_settings(load_mode_yaml(config_yaml))
            effective.update({
                key: value
                for key, value in diffusion_runtime_config.items()
                if key != "config_yaml"
            })
            diffusion_runtime_config = effective
        if (
            diffusion_runtime_config.get("diffusion_execution_enabled", False)
            or diffusion_runtime_config.get("jtp_control_execution_enabled", False)
            or diffusion_runtime_config.get("nominal_control_execution_enabled", False)
        ):
            raise RuntimeError(
                "ExpertTrajectory export cannot run while Diffusion/JTP controls execute"
            )

        polynomial_config = planner_flag.get("Polynomial", {})
        if (
            trajectory_config.get("require_aligned_polynomial", True)
            and polynomial_config.get("mode", "legacy") != "aligned"
        ):
            raise RuntimeError(
                "ExpertTrajectory requires Planner.Polynomial.mode='aligned'"
            )

        trajectories = []
        for ego_idx, vehicle in enumerate(self.env.controlled_vehicles):
            trajectory = getattr(vehicle, "latest_planner_trajectory", None)
            if trajectory is None:
                raise RuntimeError(
                    f"Missing latest_planner_trajectory for ego {ego_idx}"
                )
            trajectories.append(trajectory)

        reference_time_s = np.asarray(
            trajectories[0]["time_s"], dtype=np.float32
        ).reshape(-1)
        reference_dense_time_s = np.asarray(
            trajectories[0]["dense_time_s"], dtype=np.float32
        ).reshape(-1)
        dense_dt = float(trajectories[0]["dense_dt"])
        trajectory_horizon_s = float(trajectories[0]["trajectory_horizon_s"])

        expert_xy = []
        future_trajectory_dense = []
        sparse_indices = np.rint(reference_time_s / dense_dt).astype(np.int64) - 1
        if (
            reference_time_s.shape != (8,)
            or reference_dense_time_s.shape != (40,)
            or not np.isfinite(reference_time_s).all()
            or not np.isfinite(reference_dense_time_s).all()
            or dense_dt <= 0.0
            or trajectory_horizon_s <= 0.0
            or np.any(sparse_indices < 0)
            or np.any(sparse_indices >= 40)
        ):
            raise RuntimeError("Invalid Polynomial expert trajectory time contract")

        for ego_idx, trajectory in enumerate(trajectories):
            time_s = np.asarray(trajectory["time_s"], dtype=np.float32).reshape(-1)
            dense_time_s = np.asarray(
                trajectory.get("dense_time_s"), dtype=np.float32
            ).reshape(-1)
            sparse_xy = np.asarray(trajectory["xy"], dtype=np.float32)
            dense_xy = np.asarray(
                trajectory.get("future_trajectory_dense"), dtype=np.float32
            )
            if time_s.shape != (8,) or sparse_xy.shape != (8, 2):
                raise RuntimeError(
                    f"Sparse expert shape mismatch for ego {ego_idx}: "
                    f"time={time_s.shape}, xy={sparse_xy.shape}"
                )
            if dense_time_s.shape != (40,) or dense_xy.shape != (40, 2):
                raise RuntimeError(
                    f"Dense expert shape mismatch for ego {ego_idx}: "
                    f"time={dense_time_s.shape}, xy={dense_xy.shape}"
                )
            if not np.allclose(time_s, reference_time_s, atol=1e-6, rtol=0.0):
                raise RuntimeError(f"Planner sparse time-grid mismatch for ego {ego_idx}")
            if not np.allclose(
                dense_time_s, reference_dense_time_s, atol=1e-6, rtol=0.0
            ):
                raise RuntimeError(f"Planner dense time-grid mismatch for ego {ego_idx}")
            if not np.isclose(float(trajectory["dense_dt"]), dense_dt):
                raise RuntimeError("Dense expert dt mismatch across egos")
            if not np.isclose(
                float(trajectory["trajectory_horizon_s"]), trajectory_horizon_s
            ):
                raise RuntimeError("Dense expert horizon mismatch across egos")
            if not np.isfinite(sparse_xy).all() or not np.isfinite(dense_xy).all():
                raise RuntimeError(f"Non-finite Polynomial expert path for ego {ego_idx}")

            expected_sparse = dense_xy[sparse_indices]
            if not np.allclose(sparse_xy, expected_sparse, atol=1e-5, rtol=0.0):
                max_error = float(np.max(np.abs(sparse_xy - expected_sparse)))
                raise RuntimeError(
                    "Sparse/dense expert target inconsistency for ego "
                    f"{ego_idx}: max_abs_error={max_error:.6g}"
                )
            expert_xy.append(sparse_xy)
            future_trajectory_dense.append(dense_xy)

        result = {
            "expert_trajectory_xy": np.stack(expert_xy, axis=0).astype(
                np.float32, copy=False
            ),
            "trajectory_time_s": reference_time_s.copy(),
            "future_trajectory_dense": np.stack(
                future_trajectory_dense, axis=0
            ).astype(np.float32, copy=False),
            "dense_time_s": reference_dense_time_s.copy(),
            "dense_dt": np.float32(dense_dt),
            "trajectory_horizon_s": np.float32(trajectory_horizon_s),
            "polynomial_mode": str(polynomial_config.get("mode", "legacy")),
        }
        self.env.latest_expert_trajectory = result
        return result

    # APOLLO_EM_MINIMAL_PORT_V1
    def _publish_comparative_trajectory_plans(self, plans):
        """Publish a method-independent world-frame trajectory contract."""
        vehicles = list(self.env.controlled_vehicles)
        if len(plans) != len(vehicles):
            raise RuntimeError(
                f"Planner returned {len(plans)} trajectories for {len(vehicles)} controlled vehicles"
            )
        world_batch = []
        diagnostics = []
        for vehicle, plan in zip(vehicles, plans):
            xy = np.asarray(plan.get("xy"), dtype=np.float32)
            time_s = np.asarray(plan.get("time_s"), dtype=np.float32).reshape(-1)
            heading = np.asarray(plan.get("heading"), dtype=np.float32).reshape(-1)
            speed = np.asarray(plan.get("speed_mps"), dtype=np.float32).reshape(-1)
            accel = np.asarray(plan.get("accel_mps2", np.zeros_like(time_s)), dtype=np.float32).reshape(-1)
            n = time_s.size
            if (xy.shape != (n, 2) or heading.shape != (n,) or speed.shape != (n,)
                    or accel.shape != (n,) or n < 2):
                raise RuntimeError(
                    "Invalid comparative trajectory contract: "
                    f"xy={xy.shape}, time={time_s.shape}, heading={heading.shape}, "
                    f"speed={speed.shape}, accel={accel.shape}"
                )
            if not (np.isfinite(xy).all() and np.isfinite(time_s).all()
                    and np.isfinite(heading).all() and np.isfinite(speed).all()
                    and np.isfinite(accel).all()):
                raise RuntimeError("Comparative trajectory contains NaN or Inf")
            if np.any(np.diff(time_s) <= 0.0):
                raise RuntimeError("Comparative trajectory time axis must be strictly increasing")
            normalized = {
                "time_s": time_s.copy(),
                "xy": xy.copy(),
                "heading": heading.copy(),
                "speed_mps": np.maximum(speed, 0.0).copy(),
                "accel_mps2": accel.copy(),
                "source": str(plan.get("source", "trajectory-space-planner")),
                "diagnostics": copy.deepcopy(plan.get("diagnostics", {}) or {}),
            }
            vehicle.latest_comparative_trajectory_plan = normalized
            world_batch.append(normalized["xy"])
            diagnostics.append(normalized["diagnostics"])
        self.env.latest_comparative_trajectory_world = np.stack(world_batch, axis=0)
        self.env.latest_comparative_plan_diagnostics = diagnostics
        return plans

    def _run_apollo_em(self, vehicle_actions, planner_flag):
        """Run the opt-in minimal Apollo EM planner on a shared state snapshot."""
        apollo_config = dict(planner_flag.get("ApolloEM", {}) or {})
        if not bool(apollo_config.get("enabled", False)):
            return None
        from evaluation.comparative_planning.apollo_em.adapter import run_apollo_em_batch

        plans = run_apollo_em_batch(self.env, vehicle_actions, apollo_config)
        return self._publish_comparative_trajectory_plans(plans)

    def _run_transfuser_ar(self, features, planner_flag):
        """Run TransFuser-AR and convert its ego-local spline into world plans."""
        ar_config = dict(planner_flag.get("TransFuserAR", {}) or {})
        if not bool(ar_config.get("enabled", False)):
            return None
        if features is None:
            raise RuntimeError("TransFuser-AR requires planner scene features")
        checkpoint = ar_config.get("checkpoint")
        if not checkpoint:
            raise ValueError("Planner.TransFuserAR.checkpoint must be configured")
        from highway_env.planner.transfuser_ar.runtime import TransFuserARRuntime
        from highway_env.planner.geometry import ego_to_world_point, ego_to_world_vector

        runtime = getattr(self.env, "transfuser_ar_runtime", None)
        if runtime is None or str(getattr(runtime, "checkpoint", "")) != str(checkpoint):
            runtime = TransFuserARRuntime(
                checkpoint, device=str(ar_config.get("device", "auto"))
            )
            self.env.transfuser_ar_runtime = runtime
        output = runtime.infer(features)

        def as_numpy(value):
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            return np.asarray(value, dtype=np.float32)

        local_xy = as_numpy(output["trajectory_dense"])
        local_velocity = as_numpy(output["trajectory_dense_velocity"])
        local_acceleration = as_numpy(output["trajectory_dense_acceleration"])
        time_s = as_numpy(output["trajectory_dense_time_s"]).reshape(-1)
        vehicles = list(self.env.controlled_vehicles)
        expected = (len(vehicles), time_s.size, 2)
        if (local_xy.shape != expected or local_velocity.shape != expected
                or local_acceleration.shape != expected):
            raise RuntimeError(
                "TransFuser-AR output does not match the shared dense trajectory contract: "
                f"xy={local_xy.shape}, velocity={local_velocity.shape}, "
                f"acceleration={local_acceleration.shape}, expected={expected}"
            )

        plans = []
        for index, vehicle in enumerate(vehicles):
            origin = np.asarray(vehicle.position, dtype=np.float32).copy()
            origin_heading = float(vehicle.heading)
            world_xy = ego_to_world_point(local_xy[index], origin, origin_heading)
            world_velocity = ego_to_world_vector(local_velocity[index], origin_heading)
            world_acceleration = ego_to_world_vector(local_acceleration[index], origin_heading)
            speed = np.linalg.norm(world_velocity, axis=-1).astype(np.float32)
            heading = np.arctan2(
                world_velocity[:, 1], world_velocity[:, 0]
            ).astype(np.float32)
            heading[speed < 1e-4] = np.float32(origin_heading)
            heading_direction = np.stack((np.cos(heading), np.sin(heading)), axis=-1)
            longitudinal_acceleration = np.sum(
                world_acceleration * heading_direction, axis=-1
            ).astype(np.float32)
            sparse_output = output["trajectory"]
            sparse_steps = int(sparse_output.shape[1])
            plans.append({
                "time_s": time_s.copy(),
                "xy": world_xy,
                "heading": heading,
                "speed_mps": speed,
                "accel_mps2": longitudinal_acceleration,
                "source": "TransFuser-AR-GRU-Waypoint",
                "diagnostics": {
                    "inference_latency_ms": float(output["latency_ms"]),
                    "prediction_steps": sparse_steps,
                    "dense_points": int(time_s.size),
                    "checkpoint": str(checkpoint),
                },
            })
        self.env.latest_transfuser_ar_output = output
        self.env.latest_transfuser_ar_latency_ms = float(output["latency_ms"])
        return self._publish_comparative_trajectory_plans(plans)

    def act(
        self,
        action: Action,
    ) -> None:
        context = getattr(
            self.env.road,
            "longitudinal_control",
            None,
        )

        if (
            context is not None
            and context.kind == "lmpc"
        ):
            context.begin_frame(
                self.env.controlled_vehicles,
                self.GROUPS[int(action)],
            )

        vehicle_actions = (
            self.env.maker
            .group_action_to_vehicle_action(action)
        )

        if (
            context is not None
            and context.kind == "lmpc"
        ):
            for vehicle, acceleration in zip(
                self.env.controlled_vehicles,
                vehicle_actions["acceleration"],
            ):
                prediction = context.predictions.get(
                    vehicle._lon_id
                )

                if (
                    prediction is None
                    or not np.isclose(
                        prediction[1][0],
                        acceleration,
                    )
                ):
                    context.publish(
                        vehicle,
                        acceleration,
                    )

        planner_flag = self.env.config["Planner"]

        apollo_config = dict(planner_flag.get("ApolloEM", {}) or {})
        ar_config = dict(planner_flag.get("TransFuserAR", {}) or {})
        apollo_enabled = bool(apollo_config.get("enabled", False))
        ar_enabled = bool(ar_config.get("enabled", False))
        if apollo_enabled and ar_enabled:
            raise RuntimeError("ApolloEM and TransFuserAR cannot be enabled simultaneously")
        if (apollo_enabled or ar_enabled) and not bool(planner_flag.get("state", False)):
            raise RuntimeError("Comparative planner execution requires Planner.state=True")

        # Clear the previous frame's plan before planning. A failed planner call
        # must never leave a stale trajectory available to the low-level tracker.
        self.env.latest_comparative_trajectory_world = None
        self.env.latest_comparative_plan_diagnostics = []
        for vehicle in self.env.controlled_vehicles:
            vehicle.latest_comparative_trajectory_plan = None

        features = self._build_planner_features(
            vehicle_actions,
            planner_flag,
        )
        if apollo_enabled:
            self._run_apollo_em(vehicle_actions, planner_flag)
        elif ar_enabled:
            self._run_transfuser_ar(features, planner_flag)
        else:
            self._run_diffusion_shadow(
                features,
                planner_flag,
                target_lane_indices=vehicle_actions["lane index"],
            )

        env_state = (
            self.env.controlled_vehicles[0].env_state
        )
        index_group = self.GROUPS[env_state]

        for (
            lateral_action,
            lane_index,
            acceleration,
            action_type,
            car_id,
        ) in zip(
            vehicle_actions["lateral action"],
            vehicle_actions["lane index"],
            vehicle_actions["acceleration"],
            self.agents_action_types,
            range(len(self.agents_action_types)),
        ):
            action_type.act(
                lateral_action,
                lane_index,
                acceleration,
                planner_flag,
                index_group,
                car_id,
                self.env.controlled_vehicles,
            )

        # All three Polynomial trajectories exist here, but road.step()
        # has not yet advanced the simulation. Apollo owns its independent
        # path-speed trajectory and does not participate in expert capture.
        if apollo_enabled or ar_enabled:
            self.env.latest_expert_trajectory = None
        else:
            self._build_expert_trajectory(planner_flag)
    def get_available_actions(self):
        return itertools.product(
            *[
                action_type.get_available_actions()
                for action_type
                in self.agents_action_types
            ]
        )



def action_factory(env: "AbstractEnv", config: dict) -> ActionType:
    if config["type"] == "ContinuousAction":
        return ContinuousAction(env, **config)
    if config["type"] == "DiscreteAction":
        return DiscreteAction(env, **config)
    elif config["type"] == "DiscreteMetaAction":
        return DiscreteMetaAction(env, **config)
    elif config["type"] == "DiscreteAndContinuousMetaAction":
        return DiscreteAndContinuousMetaAction(env, **config)
    elif config["type"] == "MultiAgentAction":
        return MultiAgentAction(env, **config)
    else:
        raise ValueError("Unknown action_num type")

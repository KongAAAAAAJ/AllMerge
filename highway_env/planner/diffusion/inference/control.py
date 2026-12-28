"""Control-space Diffusion inference with optional Joint Trajectory Projection."""
from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch

from highway_env.planner.diffusion.training.control import load_control_checkpoint
from highway_env.planner.diffusion.common.execution import K2_CONTEXT, K2_TRAILER_CONTEXT
from highway_env.planner.diffusion.common.tensor_adapter import PlannerTensorAdapter
from highway_env.planner.diffusion.config.experiment import resolve_repo_file
from .platoon import plan_platoon


class ControlDiffusionRuntime:
    def __init__(self, checkpoint, device='auto', deterministic_seed=0,
                 inference_steps=None, *, jtp_enabled=False, jtp_config=None,
                 candidate_scoring=None, fuel_source=None):
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available()
                                   else 'cpu' if device == 'auto' else device)
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(path)
        self.model, payload = load_control_checkpoint(path, device='cpu')
        if candidate_scoring is not None:
            self.model.loss_config['candidate_scoring'].update(deepcopy(candidate_scoring))
            self.model._initialize_candidate_scoring_config()
        if fuel_source is not None and fuel_source != self.model._fuel_source():
            raise ValueError('Online fuel source must match the trained fuel objective')
        self.model.to(self.device).eval()
        self.adapter = PlannerTensorAdapter(self.model.scene_config, self.device)
        self.deterministic_seed = deterministic_seed
        self.inference_steps = inference_steps
        self.jtp_enabled = bool(jtp_enabled)
        self.jtp_projector = None
        self.jtp_config_path = None
        if self.jtp_enabled:
            if self.model.vehicle_model.kind != 'koopman_k2':
                raise ValueError('JTP requires a control-diffusion checkpoint with execution.model=koopman_k2')
            config_path = resolve_repo_file(jtp_config or 'configs/projection/jtp.yaml')
            if not config_path.is_file():
                raise FileNotFoundError(f'JTP configuration not found: {config_path}')
            from highway_env.planner.diffusion.projection import JointTrajectoryProjector
            # Reuse the exact frozen K2 module already loaded with the control
            # diffusion checkpoint. No second Koopman instance is constructed.
            self.jtp_projector = JointTrajectoryProjector(
                self.model.vehicle_model, config=config_path)
            projection_cfg = self.jtp_projector.cfg["execution"]
            model_dt = float(self.model.ctrl_cfg.dt)
            model_horizon = int(self.model.ctrl_cfg.horizon_steps)
            if not np.isclose(float(projection_cfg["dt_s"]), model_dt, atol=1.0e-8):
                raise ValueError(
                    f"JTP execution dt {projection_cfg['dt_s']} does not match "
                    f"control-diffusion dt {model_dt}"
                )
            if (int(projection_cfg["horizon_steps"]) != model_horizon
                    or int(projection_cfg["control_steps"]) != model_horizon):
                raise ValueError(
                    "JTP currently requires identity control interpolation and a "
                    f"matching control horizon; JTP={projection_cfg}, "
                    f"Diffusion horizon={model_horizon}"
                )
            self.jtp_config_path = str(config_path)
        self.last_latency_ms = None
        self.last_diffusion_latency_ms = None
        self.last_jtp_latency_ms = 0.0
        self.reset()

    def reset(self):
        self._intent_controls = None
        self._intent_time = None
        self._intent_ids = None

    def _context_from_features(self, numpy_features, device):
        state_dim = self.model.vehicle_model.koopman.state_dim
        keys = K2_TRAILER_CONTEXT if state_dim == 11 else K2_CONTEXT
        absent = [key for key in keys if key not in numpy_features]
        if absent:
            raise KeyError(f'K2 runtime requires synchronized observed context: {absent}')
        return {key: torch.as_tensor(numpy_features[key], dtype=torch.float32, device=device)
                for key in keys}

    @staticmethod
    def _wrap_angle(value):
        return torch.atan2(torch.sin(value), torch.cos(value))

    @classmethod
    def _apply_jtp_result(cls, prediction, jtp_result, context, dt_s=0.1):
        """Replace nominal output with the controls and rollout returned by JTP.

        JTP returns world-frame poses; the public Diffusion runtime contract is
        ego-at-planning-time local coordinates. The conversion keeps the
        existing action publisher and visualization API unchanged.
        """
        controls = jtp_result.controls.to(prediction['control'])
        world_pose = jtp_result.trajectories.to(prediction['pose'])
        states = jtp_result.states.to(prediction['pose'])
        ltr = jtp_result.ltr.to(prediction['pose'])
        pose0 = context['koopman_pose0_si'].to(world_pose)
        dx = world_pose[..., 0] - pose0[:, None, 0]
        dy = world_pose[..., 1] - pose0[:, None, 1]
        c0 = torch.cos(pose0[:, 2])[:, None]
        s0 = torch.sin(pose0[:, 2])[:, None]
        local_x = c0 * dx + s0 * dy
        local_y = -s0 * dx + c0 * dy
        local_yaw = cls._wrap_angle(world_pose[..., 2] - pose0[:, None, 2])
        local_pose = torch.stack((local_x, local_y, local_yaw), dim=-1)

        future_pose = local_pose[:, 1:]
        stride = max(1, int(round(0.5 / float(dt_s))))
        prediction['control'] = controls
        prediction['pose'] = local_pose
        prediction['trajectory_dense'] = future_pose[..., :2]
        prediction['trajectory'] = future_pose[:, stride - 1::stride, :2]
        prediction['states'] = states
        prediction['ltr'] = ltr
        prediction['speeds'] = states[..., 0]
        return prediction

    @staticmethod
    def _add_dense_derivatives(prediction, dt_s=0.1):
        dense = prediction['trajectory_dense']
        if dense.ndim != 3 or dense.shape[-1] != 2:
            raise ValueError('Control runtime trajectory_dense must be [B,H,2]')
        states = prediction.get('states')
        pose = prediction.get('pose')
        if states is not None and pose is not None:
            yaw = pose[:, 1:, 2]
            vx_body = states[:, 1:, 0]
            vy_body = states[:, 1:, 1]
            vx_local = vx_body * torch.cos(yaw) - vy_body * torch.sin(yaw)
            vy_local = vx_body * torch.sin(yaw) + vy_body * torch.cos(yaw)
            velocity = torch.stack((vx_local, vy_local), dim=-1)
        else:
            origin = torch.zeros_like(dense[:, :1])
            chain = torch.cat((origin, dense), dim=1)
            velocity = (chain[:, 1:] - chain[:, :-1]) / float(dt_s)
        heading = torch.atan2(velocity[..., 1], velocity[..., 0])
        prediction['trajectory_dense_velocity'] = velocity
        prediction['trajectory_dense_heading'] = heading
        return prediction

    @torch.no_grad()
    def infer(self, numpy_features, *, jtp_inputs=None, a1_road_geometry=None, platoon_inputs=None,
              collect_candidate_diagnostics=False):
        anchor_manager = getattr(self.model, "anchor_manager", None)
        anchor_kind = getattr(anchor_manager, "runtime_kind", None)
        adapter_input = dict(numpy_features)
        features = self.adapter.to_torch(adapter_input)
        # Full-resolution road geometry is required by Candidate Scoring for
        # A0/A1/A2. A1 additionally consumes it during anchor generation.
        road_geometry = a1_road_geometry if a1_road_geometry is not None else numpy_features
        if not isinstance(road_geometry, dict):
            raise RuntimeError("Control-space Candidate Scoring requires live road geometry")
        required = (
            "road_lane_geometry", "road_lane_point_mask", "road_lane_mask",
            "road_current_lane_slot", "road_target_lane_slot",
            "road_lane_connections", "road_lane_meta",
        )
        missing = [key for key in required if key not in road_geometry]
        if missing:
            raise KeyError(f"Control-space Candidate Scoring is missing road geometry fields: {missing}")
        batch_size = int(features["ego_state"].shape[0])
        for key in required:
            value = np.asarray(road_geometry[key])
            if value.shape[0] != batch_size:
                raise ValueError(
                    f"Live road geometry {key} has batch={value.shape[0]}, expected {batch_size}"
                )
            dtype = (torch.bool if key.endswith("_mask") or key == "road_lane_connections"
                     else torch.long if key.endswith("_slot") else torch.float32)
            features[key] = torch.as_tensor(value, device=self.device, dtype=dtype)
        generator = None
        if anchor_kind == 'a1' and isinstance(numpy_features['ego_state'], np.ndarray):
            # Retain host inputs only until online anchor construction.
            features['_a1_host'] = (numpy_features['ego_state'], road_geometry)
        if self.deterministic_seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(self.deterministic_seed))
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        total_start = time.perf_counter()

        context = {}
        if self.model.vehicle_model.kind == 'koopman_k2':
            context = self._context_from_features(numpy_features, self.device)
        if self.jtp_enabled:
            if not isinstance(jtp_inputs, dict) or not jtp_inputs.get('ready', False):
                raise RuntimeError(
                    'JTP is enabled but synchronized live K2 context is not ready. '
                    'The environment must warm up five 10-Hz state samples before inference.'
                )
        capture = {} if collect_candidate_diagnostics else None
        prediction, nominal_control, nominal_dense, projected, platoon_diagnostics = plan_platoon(
            self, features, context, platoon_inputs, generator, capture=capture)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.last_diffusion_latency_ms = (time.perf_counter()-total_start)*1000-self.last_jtp_latency_ms
        jtp_projection_returned = projected is not None
        jtp_constraints_satisfied = bool(projected.projector_constraints_satisfied) if projected else False
        jtp_status = str(projected.status) if projected else 'disabled'
        jtp_iterations = int(projected.iterations) if projected else 0
        jtp_diagnostics = dict(projected.diagnostics) if projected else {}
        jtp_control_delta_norm = 0.
        jtp_applied = False
        if projected is not None:
            control_scale = nominal_control.new_tensor(
                self.jtp_projector.cfg["control"]["trust_scale"]).view(1, 1, 2)
            delta = (projected.controls.to(nominal_control) - nominal_control) / control_scale
            jtp_control_delta_norm = float(torch.linalg.vector_norm(delta).detach().cpu())
            jtp_applied = (
                jtp_control_delta_norm >
                float(self.jtp_projector.cfg["projection"]["change_tolerance"])
            )

        self._add_dense_derivatives(prediction, dt_s=float(self.model.ctrl_cfg.dt))
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.last_latency_ms = (time.perf_counter() - total_start) * 1000.0

        result = {k: v.detach().cpu().numpy() if torch.is_tensor(v) else v
                  for k, v in prediction.items()}
        if capture is not None:
            # Execute the same anchors after timing, without sampling or selecting again.
            anchors = capture['anchor_controls']
            anchor_pred = self.model._all_predictions(anchors, capture.pop('prepared'), context)
            capture['anchor_poses'] = anchor_pred['poses']
            result['candidate_diagnostics'] = {k: v.detach().cpu().numpy() for k, v in capture.items()}
        result['control_nominal'] = nominal_control.cpu().numpy()
        result['platoon_diagnostics'] = platoon_diagnostics
        result['online_candidate_scoring'] = {
            'efficiency': dict(self.model.loss_config['candidate_scoring']['efficiency']),
            'fuel_source': self.model._fuel_source(),
        }
        result['trajectory_dense_nominal'] = nominal_dense.cpu().numpy()
        result['jtp_enabled'] = np.asarray(self.jtp_enabled, dtype=np.bool_)
        result['jtp_projector_constraints_satisfied'] = np.asarray(
            jtp_constraints_satisfied, dtype=np.bool_)
        result['jtp_projection_returned'] = np.asarray(jtp_projection_returned, dtype=np.bool_)
        result['jtp_applied'] = np.asarray(jtp_applied, dtype=np.bool_)
        result['jtp_status'] = jtp_status
        result['jtp_diagnostics'] = jtp_diagnostics
        result['jtp_iterations'] = np.asarray(jtp_iterations, dtype=np.int32)
        final_metrics = jtp_diagnostics.get('final_metrics', {})
        result['jtp_max_violation'] = np.asarray(
            float(final_metrics.get('max_violation', np.nan)), dtype=np.float32)
        result['jtp_control_delta_norm'] = np.asarray(jtp_control_delta_norm, dtype=np.float32)
        result['jtp_latency_ms'] = np.asarray(self.last_jtp_latency_ms, dtype=np.float32)
        iterations = [step for vehicle in jtp_diagnostics.get('per_vehicle', [])
                      for step in vehicle['projection']]
        for name, field, scale in (
            ('linearization', 'linearization_ms', 1),
            ('qp_build', 'qp_build_ms', 1), ('qp_setup', 'qp_setup_ms', 1),
            ('qp_solve', 'solver_solve_time_s', 1000),
            ('validation', 'nonlinear_validation_ms', 1),
        ):
            result['jtp_' + name + '_ms'] = sum(step.get(field, 0.0) for step in iterations) * scale
        result['diffusion_latency_ms'] = np.asarray(self.last_diffusion_latency_ms, dtype=np.float32)
        result['latency_ms'] = np.asarray(self.last_latency_ms, dtype=np.float32)
        result['trajectory_time_s'] = np.arange(1, 9, dtype=np.float32) * .5
        result['trajectory_dense_time_s'] = (
            np.arange(1, int(self.model.ctrl_cfg.horizon_steps) + 1, dtype=np.float32)
            * float(self.model.ctrl_cfg.dt))
        anchor_manager = getattr(self.model, "anchor_manager", None)
        anchor_kind = getattr(anchor_manager, "runtime_kind", "dynamic")
        result["anchor_runtime_kind"] = anchor_kind
        if anchor_kind == "a0":
            result["a0_bank_sha256"] = anchor_manager.bank_sha256
        if anchor_kind == "a1":
            result["a1_generation_latency_ms"] = np.asarray(
                float(anchor_manager.last_latency_ms), dtype=np.float32
            )
            result["a1_valid_counts"] = np.asarray(
                anchor_manager.last_valid_counts, dtype=np.int16
            )
        if anchor_kind in ("a2", "a3"):
            result[f"{anchor_kind}_candidate_count"] = np.asarray(
                int(anchor_manager.builder.num_candidates), dtype=np.int16
            )
            result[f"{anchor_kind}_selection_latency_ms"] = np.asarray(
                float(anchor_manager.last_latency_ms), dtype=np.float32
            )
            result[f"{anchor_kind}_valid_candidate_counts"] = np.asarray(
                anchor_manager.last_valid_counts, dtype=np.int16
            )
            result[f"{anchor_kind}_scores"] = anchor_manager.last_scores.detach().cpu().numpy()
            result[f"{anchor_kind}_selected_indices"] = (
                anchor_manager.last_selected_indices.detach().cpu().numpy()
            )
        return result

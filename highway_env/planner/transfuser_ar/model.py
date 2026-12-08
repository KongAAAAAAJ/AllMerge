from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Mapping

import torch
from torch import nn

from highway_env.planner.diffusion.common.encoders import StructuredSceneEncoder
from highway_env.planner.diffusion.common.spline import ClampedCubicTrajectorySpline
from highway_env.planner.diffusion.common.tensor_adapter import PlannerTensorAdapter
from highway_env.planner.diffusion.config.model import build_structured_diffusion_config

from .config import TransFuserARConfig
from .decoder import TransFuserGRUDecoder


FEATURE_KEYS = (
    "ego_state",
    "agent_states",
    "agent_valid_mask",
    "map_polylines",
    "map_valid_mask",
    "target_point",
    "target_lane_polyline",
)


class SceneContextAggregator(nn.Module):
    """Parameter-free SceneEncoding -> 512D TransFuser context adapter.

    The shared AllMerge scene encoder emits four 128D token groups. Ego and
    target tokens are retained directly; agent and map tokens are pooled with
    their padding masks. No new trainable fusion parameters are introduced.
    """

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        valid = (~padding_mask).to(dtype=tokens.dtype)
        weights = valid.unsqueeze(-1)
        numerator = (tokens * weights).sum(dim=1)
        denominator = weights.sum(dim=1).clamp_min(1.0)
        return numerator / denominator

    def forward(self, scene) -> torch.Tensor:
        ego = scene.ego_token.squeeze(1)
        agents = self._masked_mean(scene.agent_tokens, scene.agent_padding_mask)
        maps = self._masked_mean(scene.map_tokens, scene.map_padding_mask)
        target = scene.target_token.squeeze(1)
        context = torch.cat((ego, agents, maps, target), dim=-1)
        if context.shape[-1] != 512:
            raise ValueError(f"Expected 512D TransFuser context, got {context.shape[-1]}")
        return context


class TransFuserARPlanner(nn.Module):
    """TransFuser-based autoregressive waypoint planner for AllMerge.

    The AllMerge StructuredSceneEncoder and tensor scaling are reused without
    modification. Only the output-generation network is TransFuser-specific.
    Scene encoder construction intentionally precedes the GRU decoder so that,
    under the same seed and model config, its initial parameters match the
    scene encoder created first by ControlDiffusionPlanner.
    """

    def __init__(self, model_config=None, ar_config=None) -> None:
        super().__init__()
        self.scene_config = build_structured_diffusion_config(**(model_config or {}))
        self.ar_config = TransFuserARConfig(**(ar_config or {}))
        self.ar_config.validate(self.scene_config)

        # Keep this construction order aligned with ControlDiffusionPlanner:
        # adapter -> StructuredSceneEncoder -> method-specific output network.
        self.adapter = PlannerTensorAdapter(self.scene_config, torch.device("cpu"))
        self.scene_encoder = StructuredSceneEncoder(self.scene_config, self.adapter)
        self.context_aggregator = SceneContextAggregator()
        self.decoder = TransFuserGRUDecoder(
            context_dim=4 * self.scene_config.d_model,
            hidden_size=self.ar_config.gru_hidden_size,
            prediction_steps=self.ar_config.prediction_steps,
        )
        self.spline = ClampedCubicTrajectorySpline(
            horizon_s=self.ar_config.horizon_s,
            sparse_dt=self.ar_config.sparse_dt,
            dense_dt=self.ar_config.dense_dt,
        )

    def scene_config_dict(self) -> dict:
        return asdict(self.scene_config)

    def ar_config_dict(self) -> dict:
        return asdict(self.ar_config)

    def _prepare_features(self, features: Mapping[str, object]) -> Dict[str, torch.Tensor]:
        missing = [key for key in FEATURE_KEYS if key not in features]
        if missing:
            raise KeyError(f"TransFuser-AR features missing keys: {missing}")
        device = next(self.parameters()).device
        # PlannerTensorAdapter is the single source of feature conversion and
        # physical-unit validation used by the AllMerge diffusion planner.
        self.adapter.device = device
        converted = self.adapter.to_torch(dict(features))
        prepared = {key: converted[key] for key in FEATURE_KEYS}
        for key in ("agent_valid_mask", "map_valid_mask"):
            prepared[key] = prepared[key].to(dtype=torch.bool)
        return prepared

    def _sync_adapter_device(self, device: torch.device) -> None:
        self.adapter.device = device
        for name in ("ego_scale", "agent_scale", "map_scale", "target_point_scale", "trajectory_scale"):
            value = getattr(self.adapter, name)
            if value.device != device:
                setattr(self.adapter, name, value.to(device))

    def _forward_prepared(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        device = features["ego_state"].device
        self._sync_adapter_device(device)
        scene = self.scene_encoder(features)
        context = self.context_aggregator(scene)
        # Preserve the original TransFuser behavior: the GRU receives the
        # physical ego-local target point, not the normalized encoder copy.
        target_point = features["target_point"]
        return self.decoder(context, target_point)

    def forward(self, features: Mapping[str, object]) -> torch.Tensor:
        """Return physical ego-local sparse waypoints [B,8,2] at 0.5 s intervals."""
        prepared = self._prepare_features(features)
        return self._forward_prepared(prepared)

    def predict_dense(self, features: Mapping[str, object]) -> dict:
        """Return sparse and 10 Hz interpolated trajectories in ego-local meters."""
        prepared = self._prepare_features(features)
        sparse_xy = self._forward_prepared(prepared)
        batch = sparse_xy.shape[0]
        start_xy = sparse_xy.new_zeros((batch, 2))
        # ego_state[0:2] are body-frame vx/vy in SI units. At the current
        # ego-local origin, body and local axes coincide.
        start_velocity_xy = prepared["ego_state"][:, :2].to(sparse_xy)
        dense_position_all, dense_velocity_all, dense_acceleration_all = self.spline.evaluate(
            sparse_xy,
            start_xy,
            start_velocity_xy,
        )
        dense_position = dense_position_all[:, 1:, :]
        dense_velocity = dense_velocity_all[:, 1:, :]
        dense_acceleration = dense_acceleration_all[:, 1:, :]
        dense_heading = torch.atan2(dense_velocity[..., 1], dense_velocity[..., 0])

        return {
            "trajectory": sparse_xy,
            "trajectory_time_s": self.spline.knot_time_s[1:].to(sparse_xy),
            "trajectory_dense_with_origin": dense_position_all,
            "trajectory_dense": dense_position,
            "trajectory_dense_velocity": dense_velocity,
            "trajectory_dense_acceleration": dense_acceleration,
            "trajectory_dense_heading": dense_heading,
            "trajectory_dense_time_s": self.spline.dense_time_s[1:].to(sparse_xy),
            "source": "transfuser_ar",
        }

from __future__ import annotations

import torch
from torch import nn


class TransFuserGRUDecoder(nn.Module):
    """Waypoint decoder adapted from TransFuser 2022 ``forward_gru``.

    The original Join MLP, GRUCell dimensions, target-point conditioning,
    three-channel output layer, and cumulative xy-increment generation are
    retained. The prediction horizon is extended from four to eight steps.
    """

    def __init__(self, context_dim: int = 512, hidden_size: int = 64,
                 prediction_steps: int = 8) -> None:
        super().__init__()
        if context_dim != 512:
            raise ValueError(f"Original TransFuser Join MLP expects 512 features, got {context_dim}")
        if hidden_size != 64:
            raise ValueError(f"Original TransFuser GRU hidden size is 64, got {hidden_size}")
        if prediction_steps <= 0:
            raise ValueError("prediction_steps must be positive")

        self.prediction_steps = int(prediction_steps)
        self.join = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.GRUCell(input_size=4, hidden_size=64)
        self.output = nn.Linear(64, 3)

    def forward(self, scene_context: torch.Tensor,
                target_point_xy: torch.Tensor) -> torch.Tensor:
        if scene_context.ndim != 2 or scene_context.shape[-1] != 512:
            raise ValueError("scene_context must have shape [B,512]")
        if target_point_xy.shape != (scene_context.shape[0], 2):
            raise ValueError("target_point_xy must have shape [B,2]")

        hidden = self.join(scene_context)
        previous_xy = scene_context.new_zeros((scene_context.shape[0], 2))
        waypoints = []

        for _ in range(self.prediction_steps):
            gru_input = torch.cat((previous_xy, target_point_xy), dim=-1)
            hidden = self.decoder(gru_input, hidden)
            delta = self.output(hidden)[:, :2]
            previous_xy = previous_xy + delta
            waypoints.append(previous_xy)

        return torch.stack(waypoints, dim=1)

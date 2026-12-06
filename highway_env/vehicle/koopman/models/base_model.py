"""Neural Koopman predictor for single-Cab and articulated Cab/Trailer states."""
from __future__ import annotations

import torch
from torch import nn

STATE_NAMES = (
    "vx_mps", "vy_mps", "body_yaw_rate_radps", "roll_rad", "euler_roll_rate_radps",
)
CAB_TRAILER_STATE_NAMES = (
    "cab_vx_mps", "cab_vy_mps", "cab_yaw_rate_euler_radps", "cab_roll_rad",
    "cab_roll_rate_euler_radps", "trailer_vx_mps", "trailer_vy_mps",
    "trailer_yaw_rate_euler_radps", "trailer_roll_rad",
    "trailer_roll_rate_euler_radps", "articulation_rad",
)
CONTROL_NAMES = ("ax_ref_mps2", "front_wheel_delta_ref_rad")


class NeuralKoopmanK0(nn.Module):
    def __init__(self, history_steps=5, latent_dim=32, hidden_dim=128, state_dim=5,
                 state_mean=None, state_std=None, control_mean=None, control_std=None):
        super().__init__()
        self.history_steps = int(history_steps)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.state_dim = int(state_dim)
        if (self.history_steps < 1 or self.state_dim not in (5, 11)
                or self.latent_dim < self.state_dim or self.hidden_dim < 8):
            raise ValueError("history_steps >=1, state_dim in {5,11}, latent_dim >= state_dim, hidden_dim >=8 required")

        def _buffer(value, dim, default):
            if value is None:
                value = [default] * dim
            tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
            if tensor.numel() != dim or not torch.isfinite(tensor).all():
                raise ValueError("Invalid normalization buffer")
            return tensor

        self.register_buffer("state_mean", _buffer(state_mean, self.state_dim, 0.0))
        self.register_buffer("state_std", _buffer(state_std, self.state_dim, 1.0).clamp_min(1e-5))
        self.register_buffer("control_mean", _buffer(control_mean, 2, 0.0))
        self.register_buffer("control_std", _buffer(control_std, 2, 1.0).clamp_min(1e-5))

        in_dim = self.history_steps * self.state_dim + (self.history_steps - 1) * 2
        self.lift_net = (
            nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(),
                           nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                           nn.Linear(hidden_dim, latent_dim - self.state_dim))
            if latent_dim > self.state_dim else None
        )
        self.A = nn.Parameter(torch.eye(latent_dim) * 0.995)
        self.B = nn.Parameter(torch.randn(latent_dim, 2) * 0.005)
        self.decode_correction = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, self.state_dim),
        )
        nn.init.zeros_(self.decode_correction[-1].weight)
        nn.init.zeros_(self.decode_correction[-1].bias)
        self.ltr_head = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.SiLU(),
                                      nn.Linear(hidden_dim, 1))

    def normalize_state(self, states):
        return (states - self.state_mean) / self.state_std

    def normalize_control(self, controls):
        return (controls - self.control_mean) / self.control_std

    def lift(self, state_hist, control_hist):
        if state_hist.ndim != 3 or state_hist.shape[1:] != (self.history_steps, self.state_dim):
            raise ValueError(f"state_hist must be [B,{self.history_steps},{self.state_dim}]")
        if control_hist.shape != (state_hist.shape[0], self.history_steps - 1, 2):
            raise ValueError(f"control_hist must be [B,{self.history_steps - 1},2]")
        states = self.normalize_state(state_hist)
        controls = self.normalize_control(control_hist)
        features = torch.cat((states.flatten(1), controls.flatten(1)), dim=-1)
        extra = self.lift_net(features) if self.lift_net is not None else states.new_zeros((len(states), 0))
        return torch.cat((states[:, -1], extra), dim=-1)

    def decode_normalized(self, latent):
        return latent[..., :self.state_dim] + self.decode_correction(latent)

    def decode(self, latent):
        return self.decode_normalized(latent) * self.state_std + self.state_mean

    def forward(self, state_hist, control_hist, future_controls):
        if (future_controls.ndim != 3 or future_controls.shape[0] != state_hist.shape[0]
                or future_controls.shape[-1] != 2):
            raise ValueError("future_controls must be [B,horizon,2]")
        latent = self.lift(state_hist, control_hist)
        rows = [latent]
        for control in future_controls.unbind(1):
            u = self.normalize_control(control)
            latent = latent @ self.A.T + u @ self.B.T
            rows.append(latent)
        latent = torch.stack(rows, dim=1)
        return self.decode(latent), latent

    def decode_ltr(self, latent):
        return torch.tanh(self.ltr_head(latent).squeeze(-1))

    def predict_all(self, state_hist, control_hist, future_controls, initial_pose=None,
                    initial_trailer_pose=None, dt=0.1):
        states, latent = self.forward(state_hist, control_hist, future_controls)
        result = {"states": states, "ltr": self.decode_ltr(latent), "latent": latent}
        if initial_pose is not None:
            result["pose"] = rollout_pose(states, initial_pose, dt)
        if self.state_dim == 11 and initial_trailer_pose is not None:
            result["trailer_pose"] = rollout_trailer_pose(states, initial_trailer_pose, dt)
        elif self.state_dim == 11 and initial_pose is not None:
            raise ValueError("K2-CabTrailer requires initial_trailer_pose for Trailer pose rollout")
        return result

    def settings(self):
        names = STATE_NAMES if self.state_dim == 5 else CAB_TRAILER_STATE_NAMES
        return {"history_steps": self.history_steps, "latent_dim": self.latent_dim,
                "hidden_dim": self.hidden_dim, "state_dim": self.state_dim,
                "state_names": names, "output_ltr": True,
                "reference_point": "trucksim_sprung_mass_origin" if self.state_dim == 11 else None}


def _rollout_body_pose(vx, vy, yaw_rate, initial_pose, dt):
    if initial_pose.shape != (vx.shape[0], 3):
        raise ValueError("Initial body pose must be [B,3]")
    yaw_increment = 0.5 * (yaw_rate[:, :-1] + yaw_rate[:, 1:]) * dt
    yaw = torch.cat((initial_pose[:, 2:3],
                     initial_pose[:, 2:3] + torch.cumsum(yaw_increment, dim=1)), dim=1)
    world_x_dot = vx * torch.cos(yaw) - vy * torch.sin(yaw)
    world_y_dot = vx * torch.sin(yaw) + vy * torch.cos(yaw)
    dx = 0.5 * (world_x_dot[:, :-1] + world_x_dot[:, 1:]) * dt
    dy = 0.5 * (world_y_dot[:, :-1] + world_y_dot[:, 1:]) * dt
    x = torch.cat((initial_pose[:, 0:1], initial_pose[:, 0:1] + torch.cumsum(dx, dim=1)), dim=1)
    y = torch.cat((initial_pose[:, 1:2], initial_pose[:, 1:2] + torch.cumsum(dy, dim=1)), dim=1)
    return torch.stack((x, y, yaw), dim=-1)


def rollout_pose(states, initial_pose, dt):
    """Integrate Cab reference-origin velocity and Euler yaw rate."""
    if states.ndim != 3 or states.shape[-1] < 5 or initial_pose.shape != (states.shape[0], 3):
        raise ValueError("Incorrect Cab states or initial_pose shape")
    if dt <= 0:
        raise ValueError("dt must be positive")
    return _rollout_body_pose(states[..., 0], states[..., 1], states[..., 2], initial_pose, dt)


def rollout_trailer_pose(states, initial_trailer_pose, dt):
    """Integrate the independently predicted Trailer reference-origin motion."""
    if states.ndim != 3 or states.shape[-1] != 11:
        raise ValueError("Trailer pose rollout requires 11D Cab/Trailer states")
    if dt <= 0:
        raise ValueError("dt must be positive")
    return _rollout_body_pose(states[..., 5], states[..., 6], states[..., 7],
                              initial_trailer_pose, dt)

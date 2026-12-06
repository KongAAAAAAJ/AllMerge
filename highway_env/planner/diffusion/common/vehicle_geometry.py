"""Unified ego vehicle geometry for rigid trucks and articulated semi-trailers."""
from __future__ import annotations

from collections.abc import Mapping

import torch


def _rotate(vector: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cosine = torch.cos(yaw)
    sine = torch.sin(yaw)
    x = cosine * vector[..., 0] - sine * vector[..., 1]
    y = sine * vector[..., 0] + cosine * vector[..., 1]
    return torch.stack((x, y), dim=-1)


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def articulated_body_poses(
    cab_poses: torch.Tensor,
    initial_body_poses: torch.Tensor,
    body_dimensions: torch.Tensor,
    geometry_config: Mapping,
    *,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate the trailer pose from the observed current articulation state.

    Args:
        cab_poses: Predicted Cab-center poses [B,T,3], including current time.
        initial_body_poses: Current observed Cab/Trailer poses [B,2,3], in the
            current Cab-local frame. Body order is (Cab, Trailer).
        body_dimensions: Current observed body dimensions [B,2,2], ordered
            (length, width) and (Cab, Trailer).
        geometry_config: P2 nominal tractor/trailer geometry.
        dt: Prediction time step in seconds.

    Returns:
        Body poses [B,2,T,3] and dimensions [B,2,2].

    The trailer yaw follows the no-lateral-slip axle-group constraint. Its
    initial relative pose and kingpin-to-center vector are recovered from the
    observed Cab/Trailer boxes, avoiding a second approximation of the initial
    articulation angle or trailer center.
    """
    if cab_poses.ndim != 3 or cab_poses.shape[-1] != 3:
        raise ValueError("cab_poses must be [B,T,3]")
    batch, steps = cab_poses.shape[:2]
    if initial_body_poses.shape != (batch, 2, 3):
        raise ValueError("ego_body_poses_initial must be [B,2,3] in Cab/Trailer order")
    if body_dimensions.shape != (batch, 2, 2):
        raise ValueError("ego_body_dimensions must be [B,2,2] in Cab/Trailer order")
    if not torch.isfinite(initial_body_poses).all():
        raise ValueError("Initial Cab/Trailer poses must be finite")
    if not torch.isfinite(body_dimensions).all() or (body_dimensions <= 0).any():
        raise ValueError("Cab/Trailer dimensions must be finite and positive")
    if steps < 2 or dt <= 0:
        raise ValueError("Articulated geometry requires at least two poses and positive dt")

    cab_to_rear = float(geometry_config["cab_center_to_rear_axle_m"])
    fifth_wheel_ahead = float(geometry_config["fifth_wheel_ahead_of_rear_axle_m"])
    hitch_to_axle = float(geometry_config["trailer_kingpin_to_axle_group_m"])
    if hitch_to_axle <= 0:
        raise ValueError("trailer_kingpin_to_axle_group_m must be positive")
    body_order = tuple(geometry_config.get("body_order", ("cab", "trailer")))
    if body_order != ("cab", "trailer"):
        raise ValueError("Articulated body_order must be [cab, trailer]")
    cab_center_to_hitch = cab_to_rear + fifth_wheel_ahead

    observed_cab = initial_body_poses[:, 0]
    observed_trailer = initial_body_poses[:, 1]
    relative_xy_observed = observed_trailer[:, :2] - observed_cab[:, :2]
    relative_xy_cab = _rotate(relative_xy_observed, -observed_cab[:, 2])
    relative_yaw = _wrap_angle(observed_trailer[:, 2] - observed_cab[:, 2])

    cab0 = cab_poses[:, 0]
    trailer0_xy = cab0[:, :2] + _rotate(relative_xy_cab, cab0[:, 2])
    trailer0_yaw = cab0[:, 2] + relative_yaw
    trailer_yaws = [trailer0_yaw]

    cab_forward = torch.stack((torch.cos(cab_poses[..., 2]), torch.sin(cab_poses[..., 2])), dim=-1)
    hitch_xy = cab_poses[..., :2] + cab_center_to_hitch * cab_forward

    for step in range(1, steps):
        hitch_velocity = (hitch_xy[:, step] - hitch_xy[:, step - 1]) / float(dt)
        previous_yaw = trailer_yaws[-1]
        trailer_lateral = torch.stack((-torch.sin(previous_yaw), torch.cos(previous_yaw)), dim=-1)
        trailer_yaw_rate = (hitch_velocity * trailer_lateral).sum(dim=-1) / hitch_to_axle
        trailer_yaws.append(previous_yaw + trailer_yaw_rate * float(dt))

    trailer_yaw = torch.stack(trailer_yaws, dim=1)
    hitch0 = hitch_xy[:, 0]
    initial_hitch_to_center_world = hitch0 - trailer0_xy
    initial_hitch_to_center_local = _rotate(initial_hitch_to_center_world, -trailer0_yaw)
    hitch_to_center = _rotate(
        initial_hitch_to_center_local[:, None, :].expand(-1, steps, -1),
        trailer_yaw,
    )
    trailer_xy = hitch_xy - hitch_to_center
    trailer_poses = torch.cat((trailer_xy, trailer_yaw.unsqueeze(-1)), dim=-1)
    body_poses = torch.stack((cab_poses, trailer_poses), dim=1)
    return body_poses, body_dimensions


def resolve_ego_body_geometry(
    ego_poses: torch.Tensor,
    ego_dimensions: torch.Tensor,
    geometry_config: Mapping | None,
    features: Mapping[str, torch.Tensor] | None,
    *,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select rigid or articulated ego geometry from the active data source.

    Rigid mode returns the original tensors without reshaping or arithmetic,
    preserving the TruckSim single-OBB path exactly.
    """
    config = dict(geometry_config or {})
    model = str(config.get("model", "rigid"))
    if model == "rigid":
        return ego_poses, ego_dimensions
    if model != "articulated":
        raise ValueError(f"Unsupported ego vehicle geometry model: {model!r}")
    if features is None:
        raise KeyError("Articulated TruckDrive geometry requires current body observations")
    required = ("ego_body_poses_initial", "ego_body_dimensions")
    missing = [key for key in required if key not in features]
    if missing:
        raise KeyError(f"Articulated TruckDrive geometry is missing features: {missing}")
    initial_body_poses = features["ego_body_poses_initial"].to(ego_poses)
    if "ego_articulation_angle" in features:
        observed = _wrap_angle(
            initial_body_poses[:, 0, 2] - initial_body_poses[:, 1, 2]
        )
        supplied = _wrap_angle(features["ego_articulation_angle"].to(ego_poses).reshape(-1))
        if not torch.allclose(observed, supplied, atol=1.0e-4, rtol=0.0):
            raise ValueError("ego_articulation_angle disagrees with the observed Cab/Trailer poses")
    return articulated_body_poses(
        ego_poses,
        initial_body_poses,
        features["ego_body_dimensions"].to(ego_poses),
        config,
        dt=dt,
    )

from __future__ import annotations

from typing import Mapping

import torch


CONTROL_SCALE = (2.5, 0.08)


def geometry_valid_mask(strategy: str, features: Mapping, targets: Mapping | None,
                        xy: torch.Tensor) -> torch.Tensor:
    """Geometric availability mask; A1 traffic mode_valid_mask is intentionally ignored."""
    strategy = str(strategy).lower()
    finite = torch.isfinite(xy).all(dim=(-1, -2))
    if strategy in ("dynamic", "a1"):
        path_length = torch.linalg.vector_norm(xy[:, :, 1:] - xy[:, :, :-1], dim=-1).sum(dim=-1)
        return finite & (path_length > 0.5)
    mask = features.get("mode_valid_mask")
    if mask is None:
        return finite
    return finite & mask.to(device=xy.device, dtype=torch.bool)


def _pairwise_mean_distance(values: torch.Tensor, valid: torch.Tensor,
                            scale: torch.Tensor | None = None) -> torch.Tensor:
    if scale is not None:
        values = values / scale.to(device=values.device, dtype=values.dtype)
    pair = torch.linalg.vector_norm(values[:, :, None] - values[:, None, :], dim=-1).mean(dim=-1)
    count = values.shape[1]
    upper = torch.triu(torch.ones((count, count), dtype=torch.bool, device=values.device), diagonal=1)
    pair_mask = valid[:, :, None] & valid[:, None, :] & upper[None]
    denominator = pair_mask.sum(dim=(1, 2)).clamp_min(1).to(values.dtype)
    result = (pair * pair_mask).sum(dim=(1, 2)) / denominator
    return torch.where(pair_mask.sum(dim=(1, 2)) > 0, result,
                       torch.full_like(result, float("nan")))


def compute_anchor_metrics(*, xy: torch.Tensor, controls: torch.Tensor,
                           expert_xy: torch.Tensor, valid: torch.Tensor,
                           safety: Mapping[str, torch.Tensor],
                           expected_anchor_count: int = 10) -> dict[str, torch.Tensor]:
    """Compute minADE, Safe Ratio, trajectory diversity and control diversity."""
    if xy.ndim != 4 or xy.shape[-2:] != (8, 2):
        raise ValueError(f"Anchor trajectories must be [B,M,8,2], got {tuple(xy.shape)}")
    if controls.shape != (xy.shape[0], xy.shape[1], 40, 2):
        raise ValueError(f"Anchor controls must be [B,M,40,2], got {tuple(controls.shape)}")
    if xy.shape[1] != int(expected_anchor_count):
        raise ValueError(f"Expected {expected_anchor_count} anchors, got {xy.shape[1]}")
    if expert_xy.shape != (xy.shape[0], 8, 2) or valid.shape != xy.shape[:2]:
        raise ValueError("Expert trajectory or geometry-valid mask has an incompatible shape")
    valid = valid.bool()
    counts = valid.sum(dim=1)
    if not torch.all(counts == int(expected_anchor_count)):
        bad = torch.nonzero(counts != int(expected_anchor_count)).flatten().tolist()
        raise RuntimeError(
            f"Every evaluated scene must contain {expected_anchor_count} geometric anchors; "
            f"invalid batch indices={bad}, counts={counts.tolist()}. "
            "Do not mark zero-filled A1 slots as valid."
        )
    ade = torch.linalg.vector_norm(xy - expert_xy[:, None], dim=-1).mean(dim=-1)
    minade = ade.masked_fill(~valid, torch.inf).min(dim=1).values
    hard_safe = safety["hard_safe"].bool() & valid
    safe_count = hard_safe.sum(dim=1)
    safe_ratio = safe_count.to(xy.dtype) / counts.to(xy.dtype)
    trajectory_diversity = _pairwise_mean_distance(xy, valid)
    control_diversity = _pairwise_mean_distance(
        controls, valid, scale=controls.new_tensor(CONTROL_SCALE)
    )
    return {
        "anchor_minade_m": minade,
        "safe_ratio": safe_ratio,
        "safe_anchor_count": safe_count,
        "valid_anchor_count": counts,
        "trajectory_diversity_m": trajectory_diversity,
        "control_diversity_normalized": control_diversity,
        "per_anchor_ade_m": ade,
        "per_anchor_safe": hard_safe,
    }


def compute_planning_minade(candidate_xy: torch.Tensor, expert_xy: torch.Tensor,
                            valid_modes: torch.Tensor) -> torch.Tensor:
    """Best ADE among valid diffusion-generated execution trajectories."""
    if candidate_xy.ndim != 4 or candidate_xy.shape[-2:] != (8, 2):
        raise ValueError(f"Diffusion candidates must be [B,M,8,2], got {tuple(candidate_xy.shape)}")
    if expert_xy.shape != (candidate_xy.shape[0], 8, 2):
        raise ValueError("Expert trajectory must be [B,8,2]")
    if valid_modes.shape != candidate_xy.shape[:2] or not valid_modes.bool().any(dim=1).all():
        raise ValueError("Every scene needs at least one geometrically valid diffusion candidate")
    distance = torch.linalg.vector_norm(candidate_xy - expert_xy[:, None], dim=-1)
    ade = distance.mean(dim=-1)
    return ade.masked_fill(~valid_modes.bool(), torch.inf).min(dim=1).values


def trajectory_safety(model, features, targets, prediction, valid, teacher):
    """Identical hard labels and per-trajectory training losses for both sets."""
    from highway_env.planner.anchor_scoring.safety import anchor_safety_cost
    from highway_env.planner.diffusion.common.safety_losses import (
        pairwise_vehicle_safety, road_boundary_safety_loss)
    from highway_env.planner.diffusion.common.background_prediction import background_frenet_poses
    poses = prediction['poses']
    batch, modes = poses.shape[:2]
    cfg = model.loss_config['safety']
    args = {key: float(cfg[key]) for key in (
        'collision_margin_m', 'ttc_threshold_s', 'softplus_temperature_m',
        'collision_distance_scale_m', 'ttc_distance_scale_m')}
    args['dt'] = model.ctrl_cfg.dt
    bg, dimensions, bg_valid = background_frenet_poses(
        features['agent_states'], features['agent_valid_mask'], features['ego_state'],
        model.ctrl_cfg.horizon_steps, model.ctrl_cfg.dt, road_features=features)
    repeat = lambda value: value[:, None].expand(batch, modes, *value.shape[1:]).reshape(batch*modes, *value.shape[1:])
    flat = poses.flatten(0, 1)
    body = poses.new_tensor([cfg['vehicle_length_m'], cfg['vehicle_width_m']]).expand(batch*modes, 2)
    background = pairwise_vehicle_safety(flat, body, repeat(bg), repeat(dimensions), repeat(bg_valid), **args)
    partners = targets['platoon_reference_poses'].to(poses)
    if partners.shape[1] > 0:
        platoon = pairwise_vehicle_safety(
            flat, body, repeat(partners), body[:, None].expand(-1, partners.shape[1], -1),
            torch.ones((batch*modes, partners.shape[1]), device=poses.device, dtype=torch.bool), **args)
        intertruck_collision = platoon['collision_loss_per_sample'].reshape(batch, modes)
        ttc_intertruck = platoon['ttc_loss_per_sample'].reshape(batch, modes)
    else:
        intertruck_collision = poses.new_zeros((batch, modes))
        ttc_intertruck = poses.new_zeros((batch, modes))
    road = road_boundary_safety_loss(flat, body, *[repeat(features[key]) for key in (
        'road_lane_geometry', 'road_lane_point_mask', 'road_lane_mask',
        'road_lane_connections', 'road_current_lane_slot', 'road_target_lane_slot')],
        softplus_temperature_m=float(cfg['softplus_temperature_m']), distance_scale_m=float(cfg['road_distance_scale_m']))
    losses = {
        'background_collision': background['collision_loss_per_sample'].reshape(batch, modes),
        'intertruck_collision': intertruck_collision,
        'ttc_background': background['ttc_loss_per_sample'].reshape(batch, modes),
        'ttc_intertruck': ttc_intertruck,
        'road_boundary': road['loss_per_sample'].reshape(batch, modes),
        'ltr': poses.new_zeros((batch, modes)),
    }
    losses['ttc'] = (
        losses['ttc_background'] if partners.shape[1] == 0 else
        .5 * (losses['ttc_background'] + losses['ttc_intertruck'])
    )
    if model._weight('ltr') > 0:
        losses['ltr'] = torch.relu(prediction['ltr'][:, :, 1:].abs() - model.loss_config['ltr']['limit']).square().mean(-1)
    total = sum(model._weight(key) * losses[key] for key in (
        'background_collision', 'intertruck_collision', 'ttc', 'road_boundary', 'ltr'))
    hard = anchor_safety_cost(features, poses[:, :, 5::5, :2], valid=valid, **teacher)
    return dict(hard=hard, losses=losses, loss=total, scores=torch.exp(-total))


def safety_record(safety, valid, index):
    """CSV diagnostics retain all mode slots alongside their availability mask."""
    return {
        'valid_modes': valid[index].cpu().tolist(),
        'valid_mode_count': int(valid[index].sum().cpu()),
        'per_mode_hard_safe': safety['hard']['hard_safe'][index].cpu().tolist(),
        'per_mode_safe_score': safety['scores'][index].cpu().tolist(),
        'per_mode_safe_loss': safety['loss'][index].cpu().tolist(),
        **{f'per_mode_{key}_loss': value[index].cpu().tolist() for key, value in safety['losses'].items()},
    }


def compute_planning_metrics(anchor_xy, generated_xy, expert_xy, valid, safety, selector_scores):
    from scipy.optimize import linear_sum_assignment
    if not torch.all(valid.sum(1) == valid.shape[1]):
        raise ValueError('W1 evaluation requires K valid anchor/generated modes per scene')
    top = selector_scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :3]
    if top.shape[1] != 3:
        raise ValueError('Top-3 evaluation requires at least three modes')
    top_xy = generated_xy.gather(1, top[:, :, None, None].expand(-1, -1, 8, 2))
    distance = torch.linalg.vector_norm(anchor_xy[:, :, None] - generated_xy[:, None], dim=-1).mean(-1)
    w1 = []
    for matrix in distance.cpu().numpy():
        rows, cols = linear_sum_assignment(matrix)
        w1.append(float(matrix[rows, cols].mean()))
    return {
        'planning_minade_m': compute_planning_minade(generated_xy, expert_xy, valid),
        'planning_safe_ratio': (safety['hard']['hard_safe'] & valid).sum(1) / valid.sum(1),
        'planning_safe_score': (safety['scores'] * valid).sum(1) / valid.sum(1),
        'anchor_generation_w1_m': generated_xy.new_tensor(w1),
        'generated_diversity_m': _pairwise_mean_distance(generated_xy, valid),
        'top3_mean_safe_score': safety['scores'].gather(1, top).mean(1),
        'top3_diversity_m': _pairwise_mean_distance(top_xy, torch.ones_like(top, dtype=torch.bool)),
        'top3_mode_indices': top,
    }

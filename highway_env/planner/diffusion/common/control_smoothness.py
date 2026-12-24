"""Physical-unit first-difference regularization of generated control candidates."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class ControlSmoothnessConfig:
    # Missing block means the original objective, including old checkpoints.
    acceleration_rate_weight: float = 0.0
    steering_rate_weight: float = 0.0
    acceleration_rate_scale_mps3: float = 2.0
    steering_rate_scale_radps: float = 0.05

    def __post_init__(self):
        for key in ('acceleration_rate_weight', 'steering_rate_weight',
                    'acceleration_rate_scale_mps3', 'steering_rate_scale_radps'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'control_smoothness.{key} must be a finite number')
            if value < 0 or ('scale' in key and value == 0):
                raise ValueError(f'Invalid control_smoothness.{key}={value}')


def control_smoothness_objective(controls, valid_modes, dt, config):
    """Controls are SI [B,M,H,2]; only valid modes contribute to the mean."""
    if controls.ndim != 4 or controls.shape[-1] != 2 or controls.shape[-2] < 2:
        raise ValueError('Expected physical controls [B,M,H>=2,2]')
    if valid_modes.shape != controls.shape[:2] or valid_modes.dtype != torch.bool:
        raise ValueError('Expected boolean valid_modes [B,M]')
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')
    # Select before differencing: invalid padded modes cannot contaminate loss.
    valid_controls = controls[valid_modes]
    if valid_controls.shape[0] == 0:
        raise ValueError('Control smoothness requires at least one valid mode')
    # Compute in float32 or higher, avoiding reduced-precision differences.
    if valid_controls.dtype in (torch.float16, torch.bfloat16):
        valid_controls = valid_controls.float()
    rates = torch.diff(valid_controls, dim=-2) / dt
    a_loss = (rates[..., 0] / config.acceleration_rate_scale_mps3).square().mean()
    d_loss = (rates[..., 1] / config.steering_rate_scale_radps).square().mean()
    weighted = (config.acceleration_rate_weight * a_loss
                + config.steering_rate_weight * d_loss)
    # Disabled terms do not alter the previous optimization graph.
    if config.acceleration_rate_weight == 0 and config.steering_rate_weight == 0:
        weighted = controls.new_zeros(())
    return weighted, {
        'acceleration_rate_loss': a_loss.detach(),
        'steering_rate_loss': d_loss.detach(),
        'control_smoothness_loss': weighted.detach(),
        'acceleration_rate_rms': rates[..., 0].detach().square().mean().sqrt(),
        'steering_rate_rms': rates[..., 1].detach().square().mean().sqrt(),
    }


@torch.no_grad()
def execution_jerk_diagnostics(poses, dt):
    """Selected nominal K2 poses [B,H+1,3]; position jerk in terminal-node body axes.

    These monitoring scalars are not a training objective or a substitute for
    the formal V4 evaluation. No new K2 rollout is performed.
    """
    if poses.ndim != 3 or poses.shape[-1] != 3 or poses.shape[-2] < 4:
        raise ValueError('Expected selected poses [B,H+1>=4,3]')
    if poses.dtype in (torch.float16, torch.bfloat16):
        poses = poses.float()
    j = torch.diff(poses[..., :2], n=3, dim=-2) / dt**3
    yaw = poses[:, 3:, 2]
    c, s = yaw.cos(), yaw.sin()
    jx = c * j[..., 0] + s * j[..., 1]
    jy = -s * j[..., 0] + c * j[..., 1]
    return {
        'execution_longitudinal_jerk_rms': jx.square().mean().sqrt(),
        'execution_lateral_jerk_rms': jy.square().mean().sqrt(),
    }

"""A3 anchor propagation using the same frozen execution backend as diffusion."""
import hashlib
import json
import torch
from .execution import VehicleExecution
from ..config.experiment import load_mode_yaml


def k2_identity(execution):
    if execution.kind != 'koopman_k2':
        raise ValueError('A3 requires Koopman K2 execution')
    digest = hashlib.sha256(json.dumps(execution.koopman_metadata, sort_keys=True).encode())
    for name, tensor in sorted(execution.koopman.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_anchor_execution(diffusion_config, device):
    cfg = load_mode_yaml(diffusion_config)
    execution = VehicleExecution(cfg['execution'], dt=cfg['control']['dt'],
                                 wheelbase_m=cfg['control']['wheelbase_m']).to(device).eval()
    if execution.kind != 'koopman_k2':
        raise ValueError('A3 requires Koopman K2 execution')
    return execution


@torch.no_grad()
def dynamics_anchor_xy(execution, controls, features, context, valid):
    poses = execution(controls, features, context)['poses']
    return poses[:, :, 5::5, :2].masked_fill(~valid.bool()[..., None, None], 0.)

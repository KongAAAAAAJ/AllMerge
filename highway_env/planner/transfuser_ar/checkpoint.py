from __future__ import annotations

import os
from pathlib import Path

import torch


ARCHITECTURE = "AllMerge_TransFuser_AR_V1"


def atomic_torch_save(payload, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path, device="cpu"):
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict) or payload.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Not an {ARCHITECTURE} checkpoint: {path}")
    required = ("scene_config", "ar_config", "model_state", "epoch")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"TransFuser-AR checkpoint missing fields: {missing}")
    return payload

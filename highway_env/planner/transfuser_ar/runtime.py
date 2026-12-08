from __future__ import annotations

import time

import torch

from .checkpoint import load_checkpoint
from .model import TransFuserARPlanner


class TransFuserARRuntime:
    """Small inference wrapper returning AllMerge-compatible local trajectories."""

    def __init__(self, checkpoint, device="auto") -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        payload = load_checkpoint(checkpoint, device="cpu")
        self.model = TransFuserARPlanner(
            model_config=payload["scene_config"],
            ar_config=payload["ar_config"],
        )
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.to(self.device).eval()
        self.checkpoint = str(checkpoint)

    def infer(self, features):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            result = self.model.predict_dense(features)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        result["latency_ms"] = (time.perf_counter() - start) * 1000.0
        return result

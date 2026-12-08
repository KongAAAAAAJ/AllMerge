"""CPU smoke test for the installed TransFuser-AR model and shared backbone init."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from highway_env.planner.diffusion.common.encoders import StructuredSceneEncoder
from highway_env.planner.diffusion.common.tensor_adapter import PlannerTensorAdapter
from highway_env.planner.diffusion.config.model import build_structured_diffusion_config
from highway_env.planner.transfuser_ar.model import TransFuserARPlanner
from highway_env.planner.transfuser_ar.checkpoint import ARCHITECTURE, atomic_torch_save
from highway_env.planner.transfuser_ar.runtime import TransFuserARRuntime


def _features(batch=3):
    rng = np.random.default_rng(7)
    return {
        "ego_state": rng.normal(0.0, 0.1, (batch, 14)).astype(np.float32),
        "agent_states": rng.normal(0.0, 0.1, (batch, 16, 11)).astype(np.float32),
        "agent_valid_mask": np.zeros((batch, 16), dtype=np.bool_),
        "map_polylines": rng.normal(0.0, 0.1, (batch, 8, 32, 10)).astype(np.float32),
        "map_valid_mask": np.zeros((batch, 8), dtype=np.bool_),
        "target_point": np.tile(np.asarray([[45.0, 1.5]], dtype=np.float32), (batch, 1)),
        "target_lane_polyline": rng.normal(0.0, 0.1, (batch, 32, 10)).astype(np.float32),
    }


def main():
    seed = 2026
    model_config = {"num_modes": 10, "reg_head_type": "mlp"}
    scene_cfg = build_structured_diffusion_config(**model_config)

    # ControlDiffusionPlanner constructs adapter and StructuredSceneEncoder
    # before constructing its method-specific denoiser. The AR planner follows
    # the same RNG construction prefix, so the scene encoder starts identically.
    torch.manual_seed(seed)
    reference_adapter = PlannerTensorAdapter(scene_cfg, torch.device("cpu"))
    reference_encoder = StructuredSceneEncoder(scene_cfg, reference_adapter)
    reference_state = reference_encoder.state_dict()

    torch.manual_seed(seed)
    model = TransFuserARPlanner(model_config=model_config)
    for key, value in model.scene_encoder.state_dict().items():
        if not torch.equal(value, reference_state[key]):
            raise AssertionError(f"Shared scene-backbone initialization mismatch at {key}")

    features = _features(batch=3)
    sparse = model(features)
    if tuple(sparse.shape) != (3, 8, 2):
        raise AssertionError(f"Unexpected sparse trajectory shape: {tuple(sparse.shape)}")
    if not torch.isfinite(sparse).all():
        raise AssertionError("Sparse prediction contains NaN/Inf")

    loss = torch.nn.functional.l1_loss(sparse, torch.zeros_like(sparse))
    loss.backward()
    if model.scene_encoder.ego_encoder.net[0].weight.grad is None:
        raise AssertionError("Scene encoder did not receive gradients")
    if model.decoder.decoder.weight_ih.grad is None:
        raise AssertionError("GRU decoder did not receive gradients")

    model.eval()
    with torch.inference_mode():
        dense = model.predict_dense(features)
    expected = {
        "trajectory": (3, 8, 2),
        "trajectory_dense_with_origin": (3, 41, 2),
        "trajectory_dense": (3, 40, 2),
        "trajectory_dense_velocity": (3, 40, 2),
        "trajectory_dense_acceleration": (3, 40, 2),
        "trajectory_dense_heading": (3, 40),
    }
    for key, shape in expected.items():
        if tuple(dense[key].shape) != shape:
            raise AssertionError(f"{key}: got {tuple(dense[key].shape)}, expected {shape}")
        if not torch.isfinite(dense[key]).all():
            raise AssertionError(f"{key} contains NaN/Inf")

    with tempfile.TemporaryDirectory(prefix="transfuser_ar_smoke_") as directory:
        checkpoint = Path(directory) / "smoke.pt"
        atomic_torch_save({
            "architecture": ARCHITECTURE,
            "scene_config": model.scene_config_dict(),
            "ar_config": model.ar_config_dict(),
            "model_state": model.state_dict(),
            "epoch": 1,
        }, checkpoint)
        runtime = TransFuserARRuntime(checkpoint, device="cpu")
        runtime_result = runtime.infer(features)
        if runtime_result["trajectory_dense"].shape != (3, 40, 2):
            raise AssertionError("Runtime checkpoint round-trip returned an invalid dense trajectory")
        if not np.isfinite(runtime_result["latency_ms"]):
            raise AssertionError("Runtime latency is not finite")

    print("[PASS] TransFuser-AR sparse output: [3,8,2]")
    print("[PASS] Dense spline output: [3,40,2] plus origin [3,41,2]")
    print("[PASS] Scene encoder and GRU both receive end-to-end gradients")
    print("[PASS] Scene encoder initialization matches the shared TRACE construction prefix")
    print("[PASS] Checkpoint save/load and runtime inference round-trip")
    print("[PASS] All outputs are finite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

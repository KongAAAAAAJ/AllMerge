# AllMerge TransFuser-AR V1

## 1. Purpose

This module adds a TransFuser-based autoregressive waypoint-planning baseline to the AllMerge project. It does not modify TRACE or the existing diffusion implementation.

The port retains the original TransFuser 2022 waypoint decoder design:

- Join MLP: `512 -> 256 -> 128 -> 64`, ReLU activations.
- `GRUCell(input_size=4, hidden_size=64)`.
- Per-step input: previous ego-local `(x, y)` plus the physical ego-local target point `(x, y)`.
- `Linear(64, 3)` output head; the first two outputs are accumulated as XY increments.
- Eight autoregressive steps at 0.5 s, giving a 4 s horizon.

The original camera/LiDAR Multi-scale Transformer Fusion backbone is not ported. The baseline reuses the AllMerge scene input pipeline and `StructuredSceneEncoder`.

## 2. Shared scene backbone and initialization

The following existing AllMerge modules are reused directly:

- `AllMergeFeatureBuilder`
- `PlannerTensorAdapter`
- `StructuredSceneEncoder`
- `SceneEncoding`
- `ClampedCubicTrajectorySpline`

The `SceneEncoding` tokens are converted to the original TransFuser decoder's 512D context without adding trainable parameters:

`[ego_token, masked_mean(agent_tokens), masked_mean(map_tokens), target_token]`.

The `StructuredSceneEncoder` is instantiated before the TransFuser-specific decoder. This deliberately matches the constructor prefix in `ControlDiffusionPlanner`, where the adapter and scene encoder are constructed before the diffusion denoiser. Therefore, when both methods use the same PyTorch version, model config and training seed, their scene encoders start from identical initial parameters. They are then trained independently and end-to-end using their respective native objectives.

The training run saves `scene_backbone_init.pt` and records its SHA256 in every checkpoint. This provides an auditable record of the baseline's initial scene encoder.

## 3. Coordinates and trajectory contract

- Input feature arrays use the existing AllMerge ego-centric coordinate convention.
- The scene encoder normalizes its own input features using `PlannerTensorAdapter`.
- To preserve the original TransFuser waypoint decoder behavior, the GRU receives the physical target point in meters, and predicts physical XY increments in meters.
- No CARLA LiDAR mounting offset or original TransFuser lateral-axis sign flip is applied.
- Sparse output: `[B, 8, 2]`, at 0.5, 1.0, ..., 4.0 s.
- Dense output: `[B, 40, 2]`, at 0.1, 0.2, ..., 4.0 s. The spline's 41-point output includes the current origin; the public dense output omits that origin.
- The spline uses current ego body-frame `vx, vy` as its initial velocity boundary condition.

## 4. Training

Default config: `configs/train/transfuser_ar.yaml`.

It inherits the current TRACE fuel-ablation base config, including the TruckSim closed-loop expert source, dataset splits, batch size, epochs, learning rate, weight decay, patience and seed. The TransFuser-AR-specific output directory is separate.

From the AllMerge repository root:

```powershell
python scripts/diagnostics/smoke_transfuser_ar.py

python scripts/training/train_transfuser_ar.py `
  --config configs/train/transfuser_ar.yaml
```

Optional smoke training (one batch per epoch, two epochs, small subset):

```powershell
python scripts/training/train_transfuser_ar.py `
  --config configs/train/transfuser_ar.yaml `
  --limit-samples 128 `
  --max-steps 1 `
  --max-epochs 2 `
  --output-dir outputs/transfuser_ar_smoke
```

The trainer uses only the original waypoint imitation objective, `L1(predicted_waypoints, expert_waypoints)`. It does not use diffusion, anchors, Koopman, JTP, fuel, safety or trajectory-refinement losses.

Resume:

```powershell
python scripts/training/train_transfuser_ar.py `
  --config configs/train/transfuser_ar.yaml `
  --resume G:/all_merge/outputs/compare/transfuser_ar/last.pt
```

Outputs include `best.pt`, `last.pt`, `loss.csv`, `training_run.json` and `scene_backbone_init.pt`.

## 5. Open-loop evaluation

```powershell
python evaluation/transfuser_ar/open_loop.py `
  --checkpoint G:/all_merge/outputs/compare/transfuser_ar/best.pt `
  --dataset-root G:/all_merge/outputs/expert_dataset/expert_trucksim_dual_100k `
  --split test
```

The evaluator reports sparse and dense ADE/FDE and mean batch inference latency, with per-sample CSV output.

## 6. Runtime API

```python
from highway_env.planner.transfuser_ar import TransFuserARRuntime

runtime = TransFuserARRuntime("path/to/best.pt", device="cuda")
result = runtime.infer(feature_builder.build_batch())

sparse_xy = result["trajectory"]             # [B, 8, 2]
dense_xy = result["trajectory_dense"]        # [B, 40, 2]
dense_velocity = result["trajectory_dense_velocity"]
latency_ms = result["latency_ms"]
```

This V1 package does not register the planner in `evaluation/comparative_planning/runner.py` and does not modify the shared closed-loop tracking controller. Those are subsequent integration steps after independent training and open-loop validation.

## 7. Smoke tests

```powershell
python scripts/diagnostics/smoke_transfuser_ar.py
python -m pytest tests/test_transfuser_ar.py -q
```

## 8. Source attribution

The waypoint decoder is adapted from the original TransFuser 2022 repository by Autonomous Vision Group. The original MIT license is included as `LICENSE_TRANSFUSER_MIT.txt`. The AllMerge structured scene encoder, adapter and spline remain project-owned source files and are imported rather than copied.

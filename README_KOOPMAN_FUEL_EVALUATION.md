# K2-Fuel Prediction Evaluation

This evaluation module compares the ordinary K2 execution predictor with the independent VT-CPFM fuel model against K2-Fuel Direct V2.

## Evaluation protocol

- Evaluation data: the frozen `test` partition in `configs/koopman/experiment.yaml`, which points to `v1_fuel` and `v1_fuel.json`.
- K2 + VT-CPFM: the ordinary K2 checkpoint trained on the original expert dataset, followed by the existing VT-CPFM power-based fuel model.
- K2-Fuel (Ours): the direct fuel prediction checkpoint trained on `v1_fuel`.
- Both methods receive identical held-out `v1_fuel` state histories, control sequences, payload conditions, and 4-s prediction windows.
- The K2 baseline retains its own training normalization. Only the K2-Fuel checkpoint is required to match the frozen `v1_fuel` split hash.
- The VT-CPFM coefficients are read from `configs/train/diffusion.yaml`; no coefficients are recalibrated by this evaluation module.

## Metrics

For each prediction window:

- Fuel-rate MAE and RMSE are calculated against `fuel_rate_kgps10` in kg/s.
- Accumulated-fuel relative error is `abs(predicted horizon fuel - TruckSim horizon fuel) / TruckSim horizon fuel * 100`. Predicted fuel is integrated over the 40 future intervals; TruckSim ground truth uses the sum of `fuel_mass_kg10` over the same intervals.
- Engine-speed RMSE compares the predicted future RPM samples with `engine_rpm10`, excluding the initial sample.
- Engine-torque RMSE compares the predicted interval-average torque with `engine_torque_nm10`.

Both VT-CPFM and K2-Fuel produce fuel rate in L/s under the existing project coefficient convention. Evaluation converts both methods to kg/s and converts accumulated liters to kilograms using the K2-Fuel checkpoint density of 0.84 kg/L. Metrics are first aggregated within each held-out sequence and then macro-averaged across sequences, so each sequence contributes equally.

The K2 + VT-CPFM row reports `--` for engine-speed and engine-torque RMSE because this baseline predicts fuel consumption from vehicle power and does not estimate these two auxiliary quantities. K2-Fuel reports both auxiliary errors.

## Run

Run from the AllMerge project root after K2-Fuel Direct V2 training has completed:

```powershell
python highway_env/vehicle/koopman/scripts/evaluate_fuel_prediction.py --split test --device cuda
```

Optional checkpoint/config overrides:

```powershell
python highway_env/vehicle/koopman/scripts/evaluate_fuel_prediction.py `
  --split test `
  --k2-checkpoint outputs/koopman/checkpoints/v0/k2/best.pt `
  --k2-fuel-checkpoint outputs/koopman/checkpoints/v2_direct_fuel/k2/best.pt `
  --vt-cpfm-config configs/train/diffusion.yaml `
  --device cuda
```

Use `--split val` only for a quick validation run. The formal paper results should use `test`.

## Outputs

The default output directory is `outputs/koopman/evaluation/v2_direct_fuel/fuel_prediction/test/` and contains:

- `koopman_fuel_validation.csv`: the five paper metrics.
- `koopman_fuel_validation.tex`: a LaTeX table using the manuscript label `tab:koopman_fuel_validation`.
- `per_sequence_metrics.csv`: sequence-level metrics for both methods.
- `per_window_metrics.csv`: metrics and accumulated fuel for every 4-s prediction window.
- `summary.json`: checkpoint paths, split hash, density, VT-CPFM coefficients, data roles, and aggregate results.

The module does not modify training, planner, dataset, or checkpoint files.

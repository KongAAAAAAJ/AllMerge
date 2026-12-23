# Four-method Comparative Planning Evaluation

This entry evaluates four planners in matched closed-loop TruckSim episodes:

1. `trace_k2_fuel`: TRACE with the K2 integrated fuel objective.
2. `trace_k2_vt_cpfm`: TRACE with the independent VT-CPFM fuel objective.
3. `apollo_em`: the adapted Apollo Release 3.0 DP path / DP ST / QP spline ST planner.
4. `transfuser_ar`: the TransFuser-based autoregressive waypoint planner.

The two TRACE variants execute projected controls by default; set `evaluation.trajectory_tracking.trace_execution_mode: pure_pursuit` to track the final projected trajectory instead.
Apollo EM and TransFuser-AR produce time-parameterized world-frame trajectories
and use the same low-level trajectory tracking interface:
Pure Pursuit steering plus the existing FOLLOWVehicle speed controller. Both
trajectory-space methods use the same tracking parameters and TruckSim actuator
mapping. No TRACE candidate generation, scoring, projection or training loss is changed.

## Paired protocol

All methods use the same registered scenario, seed, payload, road friction,
controlled-vehicle spawn state, background-traffic seed, target-point feature
builder, and 10-Hz policy frequency. Each episode starts with exactly four
Polynomial warmup cycles. This common warmup gives TRACE the four applied
controls needed to initialize its live K2 context and prevents Apollo or
TransFuser-AR from changing the state before the paired planning start.

After warmup, each method replans at 10 Hz over a 4-s horizon and returns
40 future samples at 0.1-s intervals. The runner verifies the method-specific
execution source, the shared `[N,40,2]` world-frame plan contract, and paired
initial-state / target-point signatures before aggregation.

## Planner implementations

### Apollo EM

The adapted Apollo port retains the core algorithmic chain:

- Frenet DP path search.
- DP ST speed search.
- Piecewise-quintic QP ST speed optimization.

It uses AllMerge lane geometry, vehicle snapshots, and constant-velocity
obstacle prediction. The complete Apollo ROS/Cyber/HDMap/Perception runtime and
the full PATH_DECIDER / SPEED_DECIDER task modules are not migrated. This is
an adapted Apollo EM baseline, not a binary-compatible reproduction of the
complete Apollo stack. See `apollo_em/SOURCE_MAPPING.md`.

### TransFuser-AR

The runtime loads the checkpoint's recorded scene and AR configurations and
strictly validates the state dictionary. It consumes the same live structured
scene features as TRACE, predicts eight ego-local waypoints at 0.5-s intervals,
and uses the existing cubic spline to produce 40 future positions, velocities
and accelerations at 10 Hz. The runner transforms these values into the world
frame before sending them to the shared trajectory tracker.

The default smoke checkpoint is `outputs/transfuser_ar_smoke/best.pt`. It is
intended to validate loading, planning, tracking, TruckSim execution and report
generation. Its two-epoch training metrics are not suitable for scientific
performance claims or final paper comparisons. The runner detects this exact
checkpoint and restricts it to one episode per scenario. Before formal
evaluation, replace the config path with the converged checkpoint written by
`configs/train/transfuser_ar.yaml` (normally
`G:/all_merge/outputs/compare/transfuser_ar/best.pt`) or pass
`--checkpoint-transfuser-ar <path>`.

## Configuration

Edit `evaluation/comparative_planning/config.yaml` to set:

- the two TRACE training configs;
- the Apollo adapted planner config;
- the TransFuser-AR config and checkpoint;
- scenario classes, payload cases, seeds and episode count;
- common trajectory-tracking lookahead and speed-preview settings.

`warmup_steps` is fixed at four to preserve paired initialization.

## Validation and smoke evaluation

First run the no-TruckSim preflight. It loads the real Smoke Train checkpoint,
executes Apollo and TransFuser-AR planning, and checks their shared tracker:

```powershell
python scripts/diagnostics/smoke_comparative_planning.py
```

Then validate all four method configurations, the two TRACE checkpoints, the
TruckSim models and fuel calibration:

```powershell
python -m evaluation.comparative_planning.runner --check-only
```

Run one paired four-method TruckSim smoke evaluation:

```powershell
python -m evaluation.comparative_planning.runner `
  --scenarios straight `
  --physical-cases L4_MU08-Fuel `
  --episodes 1 `
  --seed-start 0 `
  --duration 5.0 `
  --warmup-steps 4 `
  --group-action 3 `
  --output-dir outputs/comparative_planning_smoke
```

The smoke run should create one episode for each of the four methods. Check
`episodes/<method>/<physical_case>/<scenario>/seed_000.json` and `.npz`, then
inspect the paired signatures and planning-call counts. It also generates the
same CSV, JSON, figures and LaTeX table as the full runner.

After the smoke run passes and TransFuser-AR has been formally trained,
update the checkpoint path as described above, then launch the full paired
evaluation using the settings in `config.yaml`:

```powershell
python -m evaluation.comparative_planning.runner
```

Saved results can be re-rendered without rerunning TruckSim:

```powershell
python -m evaluation.comparative_planning.replot `
  --summary G:/all_merge/outputs/evaluation/comparative_planning/paper_results/comparison_summary.json `
  --episode-root G:/all_merge/outputs/evaluation/comparative_planning `
  --output-dir outputs/comparative_planning_replot
```

## Metrics and outputs

The runner records actual collision, road departure and stability flags at each
10-Hz executed frame, fuel from the calibrated FuelRate map, clearance, speed,
jerk, planning latency and planned paths. The common four-step warmup is excluded.
Main metrics use the common valid time prefix for each matched task; observed
frame rates and frame coverage are also reported. Fuel is integrated on common
intervals and distance-normalized after integration, with no complete-episode
filter. See README.md for the precise protocol. No NGCR or PGCT is evaluated.

Primary outputs include `episodes.csv`, `frames.csv`, `run_manifest.json`,
`paper_results/comparison_summary.json`, `paper_metrics.csv`,
`scenario_metrics.csv`, `payload_metrics.csv`, `payload_scenario_metrics.csv`,
`planning_comparison_table.tex`, and the PDF/PNG/SVG paper figures.

ADE/FDE are included in the main table when formal paired external open-loop results are supplied. Average Velocity, Mean Longitudinal Progress Speed and Travel Distance are included in all V3 results. See README.md for the external schema, mode switch and exact metric definitions.

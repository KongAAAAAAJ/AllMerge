# Comparative Planning Evaluation

This package adds an independent closed-loop comparative evaluation entry for the
current first-stage paper setting:

- `TRACE (K2-Fuel)`
- `TRACE (K2+VT-CPFM)`

The methods differ in their planning-training fuel objectives: `koopman_fuel`
versus `vt_cpfm`. Both may use a K2 execution model with a fuel readout.
`TRACE (K2-Fuel)` requires that readout; `TRACE (K2+VT-CPFM)` permits it to be
present or absent. Selecting VT-CPFM does not require an ordinary K2 checkpoint
without a fuel readout. Evaluation records the actual `fuel_enabled` setting.

The package remains isolated under `evaluation/comparative_planning/` and does
not modify training code, existing evaluation entries, project models, or the
scenario source.

## What this version adds

Compared with the previous comparative-evaluation package, this update replaces
`goal_completion_distribution` with four manuscript-candidate statistical
figures:

1. `safety_distribution`
   - minimum clearance to any vehicle
   - episode safety-event count
2. `efficiency_distribution`
   - episode-mean executed speed
   - platoon goal completion time on successful episodes
3. `ride_comfort_distribution`
   - RMS longitudinal jerk
   - RMS lateral jerk
4. `expert_trajectory_deviation_distribution`
   - ADE to the expert trajectory
   - FDE to the expert trajectory

The existing outputs are still preserved:

- `planning_comparison`
- `fuel_economy_distribution`
- `chassis_stability_distribution`
- `planning_latency_distribution`
- `planning_comparison_table.tex`

## Expert trajectory deviation source

The expert-trajectory deviation figure is optional and is sourced from paired
TRACE open-loop evaluation outputs. Pass one directory per method using:

```bash
--expert-open-loop-dir trace_k2_fuel=<OPEN_LOOP_DIR_FOR_K2_FUEL>
--expert-open-loop-dir trace_k2_vt_cpfm=<OPEN_LOOP_DIR_FOR_K2_VT_CPFM>
```

Each directory must contain `manifest.json` and `samples.csv` produced by
`evaluation/trace_planning/open_loop.py`, and the two runs must use the same
held-out dataset split and inference seeds.

## Newly recorded closed-loop episode fields

Each episode JSON now also records:

- `min_clearance_m`
- `min_platoon_spacing_m`
- `mean_speed_mps`
- `distance_mean_m`
- `rms_longitudinal_jerk_mps3`
- `rms_lateral_jerk_mps3`
- `max_abs_longitudinal_accel_mps2`
- `max_abs_lateral_accel_mps2`

Each episode NPZ also records `accel_mps2` in addition to the previously saved
state, LTR, fuel, and trajectory arrays.

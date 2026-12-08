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

## IEEE publication rendering

The runner keeps its existing arguments and statistical definitions. All eight
figures now use fixed final sizes: 7.16 inches for multi-panel figures and
3.5 inches for planning latency. Fonts are 8?9 pt with Times New Roman preferred
and DejaVu Serif as fallback. Rendering uses local Matplotlib settings and has no
runtime dependency on a SciPilot installation.

Existing PDF/PNG names are preserved. Each figure also has SVG, a 600-DPI PNG,
a grayscale PNG, and a `.qa.json` audit. `figure_captions.md` explains sample
selection, box plots, n, and the distinction between pooled-call P95 in the
latency plot and scenario-macro P95 in the table. `figure_quality_report.json`
collects layout warnings and omitted-value counts. Automated checks do not
replace visual review of both color and grayscale previews.

Continuous groups with n >= 10 show boxes and raw observations; smaller groups
show observations and medians. Safety-event counts use raw observations and
medians at integer ticks. Payload labels denote categorical physical model IDs.
Trajectory viewports include both methods' executed paths, first plans and
targets; road geometry and background vehicles outside the viewport are cropped.

The LaTeX table requires `\usepackage{booktabs}`. It preserves the original
numeric precision, missing-value markers, columns and label; no scaling wrapper
is needed.

### Re-render saved results without simulation

From the project root:

```powershell
python -m evaluation.comparative_planning.replot `
  --summary G:/all_merge/outputs/evaluation/comparative_planning/paper_results/comparison_summary.json `
  --episode-root G:/all_merge/outputs/evaluation/comparative_planning `
  --output-dir outputs/comparative_planning_replot
```

The default selection and labels come from `run_manifest.json` under the episode
root. For a relocated manifest, pass `--manifest PATH`. Without selection metadata,
pass `--figure-scenarios straight,merge_in,merge_out --figure-seed 0` explicitly.
`--episode-root` is the directory containing `episodes/`, not `episodes/` itself.
Archives use the saved path when available and fall back to the JSON's sibling
`.npz` after relocation. Missing representative episodes fail explicitly.

Replot does not load checkpoints, import the simulation runner, validate a new
experiment or claim that incomplete data is complete. It reads an existing
summary; full experiment aggregation still uses the runner's unchanged paired
completeness validation. Keep previews in a separate output directory.

<!-- APOLLO_EM_MINIMAL_PORT_V1 -->
## Apollo EM Planner minimal port (opt-in)

The optional Apollo r3.0 adapted planner is installed under
`evaluation/comparative_planning/apollo_em/`. It retains the Frenet DP path,
DP ST speed and piecewise-quintic QP ST speed algorithms while using AllMerge
lane geometry, vehicle snapshots and the existing FOLLOWVehicle tracking and
TruckSim actuator paths. It is disabled by default.

Enable it in the environment's `Planner` configuration with
`ApolloEM.enabled: true` and point `ApolloEM.config_yaml` to
`evaluation/comparative_planning/apollo_em/config.yaml`. The comparative
runner's `METHODS` registry and worker dispatch are deliberately unchanged by
this installer; Apollo method registration and unified episode reporting are a
subsequent integration step. See the package `README.md` and
`SOURCE_MAPPING.md` for the exact porting boundary and upstream mapping.


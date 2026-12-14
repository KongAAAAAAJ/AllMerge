# Apollo EM Stage A: four-scenario snapshot diagnosis

Based on the uploaded AllMerge-main (1)(5).zip and Stage A V1 results.
V2 replaces Apollo core files and diagnostics only; runner, shared controller
and Compare YAML are unchanged. Uses the same four registered
scenario classes, seeded scene generator, three-truck spawn settings, group
action, Apollo YAML, batch planning entry (`MultiAgentAction._run_apollo_em`),
and shared tracker as the current Compare implementation.

## Run from the AllMerge project root

```cmd
python -m evaluation.comparative_planning.apollo_em.diagnostics.run_four_scenario_probe
```

Defaults: all four scenarios, seed 0, two intent modes, three controlled
vehicles, 40 future points at 0.1 s, no TruckSim and no simulation advancement.
The reported L4_MU08-Fuel is the reference case from Compare configuration only;
payload and friction are NOT active in the kinematics snapshot. No model or
checkpoint is required. The 5 s episode config is retained but this is not an
episode rollout. The optional `--warmup-steps 4` runs four Polynomial kinematics
steps first; it does not reproduce TruckSim warmup states exactly.

- `rule`: actual Rule group-action lane requests, which may legitimately be keep-lane.
- `scenario`: same seed, prescribed scenario target lane (if available); this
  isolates the ability to plan lane changes and does not override the formal runner.

Examples:

```cmd
python -m evaluation.comparative_planning.apollo_em.diagnostics.run_four_scenario_probe --scenarios straight --intent scenario --output-dir outputs/apollo_em_stage_a_straight
python -m evaluation.comparative_planning.apollo_em.diagnostics.run_four_scenario_probe --seeds 3 --output-dir outputs/apollo_em_stage_a_3seeds
python -m evaluation.comparative_planning.apollo_em.diagnostics.run_four_scenario_probe --warmup-steps 4 --output-dir outputs/apollo_em_stage_a_warmup
```

Default output: `outputs/apollo_em_stage_a_v2`. The output directory must not already exist, to prevent overwriting diagnostics.
Use a fresh output path when rerunning. Seeded scene construction does not rely
on a second reset. All three plans are produced from one stationary scene in front-to-rear order;
the followers use the already planned predecessor trajectory and PID speed cap.
tracker outputs are evaluated after the batch but never applied in this probe.
The feature builder is not run because Apollo uses its own scene adapter; the
batch timing includes Apollo planning and publication, not upper-level decision,
scene feature construction, tracker, or physics. Per-stage timers capture actual
path/DP/QP invocations; they do not re-plan. Timings are CPU/environment dependent.

## Results

- `manifest.json`: configuration, source hashes, seed and environment metadata.
- `summary.json`: counts and descriptive latency P95 by scenario and intent.
- `vehicle_metrics.csv`: each controlled vehicle's plan, lane intention, solver,
  risk and tracker diagnostics.
- `<scenario>/seed_000/<intent>/diagnostics.json`: detailed per-batch report.
- `raw_planning.json`: full DP path, coarse DP ST, final QP profile, ST bands,
  predicted collision/clearance traces, and tracker diagnostics.
- `trajectories.npz`: world trajectories and road geometry.
- `world_trajectories.png/.pdf`: selected paths, predicted motion, road geometry,
  background actors (gray rectangles, dotted constant-velocity paths); dashed
  colored lines = spatial DP path; solid = final timed trajectory; red circles =
  predicted footprint violation or intersection; square = start, cross = end.
- `path_speed_diagnostics.png/.pdf`: ST occupancy, DP vs final, speed, acceleration,
  jerk by truck.
- `error.json`: retained exception traceback for an unsuccessful case.

Safety checks are geometric estimates: sampled rectangular vehicle footprints
against lane surfaces, pairwise planned truck rectangles, constant-velocity
background rectangles, and both sides of the DP-selected ST corridor. The controlled vehicle
length and width are loaded from `configs/data/expert_collection.yaml` (8.0 m
by 2.6 m in the supplied snapshot), before optional warmup. These checks use the
configured nominal geometry and only 40 prediction samples, not continuous
collision detection, measured chassis stability or TruckSim ground truth.
`quality_ok` is deliberately strict: DP and OSQP solved without replacement trajectories, no path
collision/boundary flags, correct requested lane, targetward progress when lane
change is requested, no sampled violations, ST excess <= 0.05 m and acceleration/
speed within configured QP limits (+0.05 tolerance), and the predicted
bumper gap when following must be at least the configured PID minimum gap
(5 m by default, with 0.05 m tolerance). A full lane change within
4 s is not required; the end lateral error is reported. Also inspect whether
the scenario-intent probe actually requested a change, and compare the Rule
intent against the scenario goal; a keep-lane result is not evidence of lane
change capability. `xy_speed_consistency_max_mps` and max jerk are diagnostic
rather than pass/fail thresholds. A non-zero exit code of 2 means quality/timing
review needed, while 1 means a case raised an exception. A small-sample P95 is
not a closed-loop real-time certification. A batch over 100 ms requires review.

The V2 installer replaces only its listed Apollo files; no legacy algorithm
branch or alternative solver is installed. It refuses unexpected source hashes.

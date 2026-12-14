# Comparative Planning Evaluation

One native TruckSim closed-loop runner for `trace_k2_fuel`, `trace_k2_vt_cpfm`,
`apollo_em` (Apollo EM adapted from Release 3.0) and `transfuser_ar`.
Apollo and TransFuser-AR use the existing shared trajectory tracker. The Apollo
platoon follower acceleration cap is retained. TRACE uses its existing direct
projected-control execution. See `apollo_em/SOURCE_MAPPING.md` for the adapted
algorithm provenance. No changes to the four planners or physical plant are
required by this evaluation revision.

## Fixed-horizon protocol

- Four scenarios: `straight`, `curved`, `merge_in`, `merge_out`.
- Three controlled trucks, nominal 8.0 m by 2.6 m footprint and 5.5 m wheelbase
  read from `configs/data/expert_collection.yaml`; collision diagonal updated
  before native attachment.
- Three physical cases, ten paired seeds by default. 5 s total including four
  common Polynomial warmup steps at 10 Hz; 46 subsequent planning calls unless
  collision or footprint departure ends the episode early. Reaching the target
  lane is not a termination condition for Compare. Warmup is included in fuel
  and safety but excluded from planning-call latency.
- NPZ pose and heading use the existing native-to-scene transform exposed as
  vehicle position and heading. Dynamics and fuel use native measured signals.
  `clearance_m` is the minimum rectangular footprint distance to another
  controlled or background vehicle at each time, `platoon_spacing_m` is the
  minimum controlled-vehicle centre separation, and `platoon_clearance_m` is
  the minimum controlled-vehicle footprint separation. The corresponding
  `min_*` JSON fields are temporal minima. Zero footprint separation means
  touching or overlapping rectangles; collision events retain the simulator's
  existing collision semantics. Clearance is sampled, not continuous-time.
- Main table: CER, RDR, CSVR, total fuel, per-truck FC, P95 planning latency.
  Safety/stability use every episode, including early termination. Fuel uses
  the intersection of full-horizon collision-free and road-departure-free
  episodes with finite total and per-truck fuel values across selected methods
  for each physical case and scenario. No extrapolated fuel for shorter runs.
  Fuel comes from the existing FuelRate map, measured RPM and applied throttle.
  Main table macro-averages scenarios; missing fuel coverage is disclosed.
  Latency measures the whole post-warmup action/planning call, including shared
  feature building and tracking, not the TruckSim integration or report.
- Scene figures follow the supplied scenario order (all four by default), not a
  performance-based selection. Apollo-only and other method subsets are valid.

Old goal-terminated/native-coordinate episodes and their summaries cannot be
combined with this protocol (`fixed_horizon_scene_frame_v1`). Use new output
folders and rerun all selected methods; do not relabel old records.

## Commands (from the repository root, Windows Anaconda Prompt)

Apollo-only fixed-horizon smoke, followed by a four-method paired smoke:

```cmd
python -m evaluation.comparative_planning.runner --methods apollo_em --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/apollo_em_stage_b_fixed --check-only
python -m evaluation.comparative_planning.runner --methods apollo_em --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/apollo_em_stage_b_fixed
python -m evaluation.comparative_planning.runner --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/compare_four_smoke --check-only
python -m evaluation.comparative_planning.runner --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/compare_four_smoke
```

Then formal comparison (480 episodes by default):

```cmd
python -m evaluation.comparative_planning.runner --check-only
python -m evaluation.comparative_planning.runner
```

The two TRACE trained checkpoints resolve from their configured training output
folders; the default TransFuser-AR checkpoint now points to the full training
output `G:/all_merge/outputs/compare/transfuser_ar/best.pt`, not the smoke-train
artifact. If actual files are elsewhere use `--checkpoint-k2-fuel`,
`--checkpoint-k2-vt-cpfm`, `--checkpoint-transfuser-ar` with the real paths. The
known two-epoch TransFuser checkpoint is blocked for multi-seed runs even at
preflight. `--check-only` verifies artifacts and physical model configuration,
not convergence or runtime success. `--save-video` enables optional native
video. `--aggregate-only` uses the requested saved protocol and the selected
method artifacts; it does not simulate new episodes.

## Outputs

`episodes/`, `episodes.csv`, `run_manifest.json`, and `paper_results/` with
`comparison_summary.json`, overall/scenario CSVs, LaTeX table, report and
IEEE-styled PDF/SVG/PNG figures with grayscale previews and quality audits.
Safety, stability, speed/distance, comfort, fuel and latency distributions are
retained. Expert ADE/FDE are optional: provide `--expert-open-loop-dir
METHOD=PATH` for each selected method using matched held-out dataset and sample
identities. Missing expert data is labeled, not inferred from closed-loop paths.

Re-render a new-protocol summary without simulation:

```cmd
python -m evaluation.comparative_planning.replot --summary G:/all_merge/outputs/evaluation/comparative_planning/paper_results/comparison_summary.json --output-dir outputs/comparative_planning_replot
```

Optional `--episode-root`, `--manifest`, `--figure-scenarios` and `--figure-seed`
select a relocated archive or preselected scenes. Replot is not a new validation
run. The LaTeX table uses `booktabs`; visual review of generated figures remains
necessary.

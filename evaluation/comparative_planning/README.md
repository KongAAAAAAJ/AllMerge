# Comparative Planning Evaluation

One native TruckSim closed-loop runner for `trace_k2_fuel`, `trace_k2_vt_cpfm`,
`apollo_em` (Apollo EM adapted from Release 3.0) and `transfuser_ar`.
Apollo and TransFuser-AR use the existing shared trajectory tracker. The Apollo
platoon follower acceleration cap is retained. TRACE uses direct projected-control execution by default, or the identical Pure Pursuit/speed tracker when configured. See `apollo_em/SOURCE_MAPPING.md` for the adapted
algorithm provenance. Planner generation, candidate scoring, JTP, training losses and the physical plant are unchanged.

## Fixed-horizon protocol

- Four scenarios: `straight`, `curved`, `merge_in`, `merge_out`.
- Three controlled trucks, nominal 8.0 m by 2.6 m footprint and 5.5 m wheelbase
  read from `configs/data/expert_collection.yaml`; collision diagonal updated
  before native attachment.
- Three physical cases, ten paired seeds by default. 5 s total, including four
  common Polynomial warmup steps at 10 Hz. The 46 subsequent execution frames
  are evaluated unless collision or footprint departure terminates the run.
  Warmup is excluded from all method metrics; goal arrival does not terminate.
- At each executed step, record simulator collision and rectangular footprint
  departure flags, all four executed stability flags, clearance, state, fuel,
  distance, jerk and planner latency. NPZ state indices include the initial
  state; interval signals start at the first step. `frames.csv` uses interval
  end timestamps and excludes the warmup. No unexecuted states are fabricated.
- The main table uses the common prefix of post-warmup frames for each matched
  physical case, scenario and seed. CFR, RDFR and CSVFR are frame rates with
  equal scenario weights; all observed rates and observed/paired coverage are
  also reported. Later terminal events can be censored by pairing, so both
  rates and coverage must be interpreted together. These are sampled terminal
  frame frequencies, not episode failure probabilities.
- Fuel uses all common finite fuel/distance intervals (including terminal
  intervals), integrated from the existing FuelRate map, measured RPM and
  applied throttle. Total fuel is the sum on paired intervals; per-truck FC
  is the mean of each truck's integrated fuel/distance ratio. P95 pools paired
  planner calls, excluding IPC, feature construction and execution. Jerk RMS
  pools squared per-frame jerk across vehicles. No full-episode fuel filter.
- Scene figures follow the supplied scenario order (all four by default), not a
  performance-based selection. Apollo-only and other method subsets are valid.

Older evaluation protocols cannot be combined with `paired_execution_frame_v3`.
Use a new output directory for each execution mode and rerun all methods.

## Commands (from the repository root, Windows Anaconda Prompt)

Apollo-only fixed-horizon smoke, followed by a four-method paired smoke:

```cmd
python -m evaluation.comparative_planning.runner --methods apollo_em --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/apollo_em_stage_b_fixed --check-only
python -m evaluation.comparative_planning.runner --methods apollo_em --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/apollo_em_stage_b_fixed
python -m evaluation.comparative_planning.runner --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/compare_four_smoke --check-only
python -m evaluation.comparative_planning.runner --physical-cases L4_MU08-Fuel --episodes 1 --output-dir outputs/compare_four_smoke
```

Then formal comparison (480 comparison episodes plus 120 Polynomial reference episodes by default):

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

`episodes/`, `episodes.csv`, `frames.csv`, `run_manifest.json`, and `paper_results/` with
`comparison_summary.json`, overall/scenario/payload CSVs, LaTeX table, report and
IEEE-styled PDF/SVG/PNG figures with grayscale previews and quality audits.
Safety, stability, efficiency, comfort, fuel and latency distributions are retained.

## TRACE execution mode (YAML)

```yaml
evaluation:
  trajectory_tracking:
    trace_execution_mode: direct_control  # or pure_pursuit
    lookahead_distance_m: 12.0
    speed_preview_s: 0.2
```

Both TRACE variants use the same setting. In Pure Pursuit mode the final selected
Koopman trajectory after JTP (nominal if --no-jtp) is published to the existing
tracker after four Polynomial warmup steps. No new controller is implemented.
The resulting controls can differ from JTP commands; feasibility of projected
controls is not a guarantee for tracker-executed controls. Planner latency
retains its existing definition excluding execution. The runner records the
execution mode, actual tracker reference commands and projected first control.
Road departure/collision termination is unchanged.

## Formal external open-loop inputs

Set `evaluation.expert_open_loop_dirs` in config.yaml, or pass the existing
`--expert-open-loop-dir METHOD=PATH` for every selected comparison method.
The CLI overrides YAML paths. Leave the mapping empty for a closed-loop-only
smoke test; ADE/FDE stay unavailable. Do not use incomplete mappings or dummy
metrics for a formal table. Each external directory must contain the following
contract (placeholders below describe fields, not data):

- `manifest.json`: `method`, `dataset` (same identifier across methods), `split`
  (`test`), `data_source` (`trucksim`), `trajectory_source` (`trucksim_closed_loop`),
  `trajectory_stage` (`final_selected`), `horizon_steps` (40), `dt_s` (0.1),
  `seeds` (list of inference seeds), `samples_per_seed` (integer),
  `reference_sha256` (digest of the shared frozen test reference set),
  `checkpoint_sha256` (null for Apollo), `config_sha256`; TRACE also supplies
  `jtp_enabled` and `jtp_config_sha256` consistent with the compare run.
- `samples.csv` header:
  `sample_index,inference_seed,scenario,physical_case,reference_sha256,ade_m,fde_m`.
  Each row identifies the same ego, expert frame and reference across methods;
  `reference_sha256` is the digest of that sample's identical reference trajectory.
  Include every selected case/scenario. Report 40 future points at 0.1 s,
  excluding time zero. Use the final selected trajectory (TRACE after JTP),
  not best-of-K or independently executed closed-loop paths.

The runner validates declared identities, hashes, pairing, finite errors and
coverage; it cannot independently prove the producer generated its reported
trajectory. It aggregates ADE/FDE by case and scenario; the main table and
ADE/FDE figures use the primary case. Existing TRACE nominal open-loop and AR
per_sample.csv are not formal inputs; a shared external evaluator/exporter
(including Apollo) must generate these files. This revision only implements
import/aggregation, not the external inference producer.

Once V3 closed-loop results exist, set the external paths and rerun the same
command with `--aggregate-only` and the original output directory/model/mode
settings to update the paper table without stepping TruckSim.

## Driving efficiency

Average Velocity = mean actual planar speed over paired post-warmup frames.
Mean Longitudinal Progress Speed = mean signed change in arc coordinate per
second, projected onto the fixed scenario target lane and its intended successor
(if present), sampled from the common road geometry. No lane-index reset and no
method-specific planned trajectory is used. The reference polyline and each
vehicle's projected coordinate are saved in NPZ. Travel Distance = mean per-truck
accumulated actual path length per matched task, including zero-distance tasks.
The other observed-frame efficiency statistics are also exported. These values
are not evidence of navigation completion; interpret with safety and coverage.


Re-render a new-protocol summary without simulation:

```cmd
python -m evaluation.comparative_planning.replot --summary G:/all_merge/outputs/evaluation/comparative_planning/paper_results/comparison_summary.json --output-dir outputs/comparative_planning_replot
```

Optional `--episode-root`, `--manifest`, `--figure-scenarios` and `--figure-seed`
select a relocated archive or preselected scenes. Replot is not a new validation
run. The LaTeX table uses `booktabs`; visual review of generated figures remains
necessary.

import csv
import json
import tempfile
import unittest
import numpy as np
from pathlib import Path

from evaluation.comparative_planning.metrics import (
    load_expert_deviation_distribution,
    summarize_comparison, execution_frames, STABILITY_COMPONENTS, road_progress_coordinates, attach_expert_deviation,
)


METHODS = ["trace_k2_fuel", "trace_k2_vt_cpfm"]
SCENARIOS = ["straight", "merge_in"]
CASES = ["L0_MU08-Fuel", "L4_MU08-Fuel"]


def _frames(n=2, method_index=0, seed=0):
    warmup = 4
    t = np.arange(n + warmup + 1) * .1
    positions = np.zeros((n + warmup + 1, 3, 2))
    positions[:, :, 0] = np.arange(n + warmup + 1)[:, None] * 2
    states = np.zeros((3, n + warmup + 1, 5))
    states[:, :, 0] = 20
    accel = np.zeros((3, n + warmup + 1, 2))
    accel[:, :, 0] = t
    flags = {name: np.zeros((3, n + warmup), dtype=bool) for name in STABILITY_COMPONENTS}
    flags["ltr"][0, :warmup] = True  # ignored in the evaluated window
    if seed and n:
        flags["ltr"][0, -1] = True
    flags["any"] = flags["ltr"].copy()
    ltr = np.zeros((3, n + warmup + 1))
    ltr[:, 1:] = flags["ltr"] * .7
    return execution_frames(time_s=t, position=positions, states=states, ltr=ltr,
        accel=accel, clearance=np.ones((n + warmup + 1, 3)), collision=np.zeros(n + warmup + 1, bool),
        road_departure=np.zeros(n + warmup + 1, bool), stability=flags,
        fuel_mass=np.full((n + warmup, 3), .001 * (method_index + 1)), density=1.,
        warmup_steps=warmup, latency=[5. + method_index + j for j in range(n)], progress_s=positions[...,0])


def _rows():
    return [dict(method=m, scenario=s, seed=seed, physical_case=c,
                 payload_kg=0. if c.startswith("L0") else 3500.,
                 expected_frames=2, frames=_frames(1 if i == 1 and seed == 1 and s == "merge_in" else 2, i, seed),
                 collision=False, road_departure=False, full_horizon_completed=True)
            for c in CASES for s in SCENARIOS for seed in (0, 1) for i, m in enumerate(METHODS)]


class ComparativeMetricsTests(unittest.TestCase):
    def test_summary_exposes_frame_distribution_payloads(self):
        summary = summarize_comparison(_rows(), methods=METHODS, scenarios=SCENARIOS,
            primary_case=CASES[1], payload_cases=CASES)
        self.assertNotIn("cer_pct", summary["overall"][METHODS[0]])
        self.assertNotIn("ngcr_pct", summary["overall"][METHODS[0]])
        self.assertNotIn("pgct_s", summary["overall"][METHODS[0]])
        self.assertEqual(summary["scenario_metrics"][METHODS[0]]["merge_in"]["paired_fuel_frames"], 3)
        for key in ("fuel_distribution", "stability_distribution", "safety_distribution", "efficiency_distribution", "comfort_distribution"):
            self.assertEqual(len(summary[key]), 28)
        self.assertFalse(summary["expert_deviation_distribution"]["available"])
        json.dumps(summary)

    def test_frame_alignment_excludes_warmup_and_includes_terminal(self):
        frames = _frames(2, seed=1)
        self.assertEqual([f["frame_index"] for f in frames], [1, 2])
        np.testing.assert_allclose([f["time_s"] for f in frames], [.5, .6])
        self.assertFalse(frames[0]["stability_violation"])
        self.assertTrue(frames[1]["stability_violation"])
        self.assertAlmostEqual(frames[1]["vehicle_stability_violation_fraction"], 1/3)
        self.assertAlmostEqual(frames[0]["rms_longitudinal_jerk_mps3"], 1.)
        self.assertEqual(frames[0]["fuel_l_per_truck"], [.001]*3)
        self.assertEqual(frames[0]["distance_m_per_truck"], [2.]*3)
        self.assertEqual(frames[1]["planning_latency_ms"], 6.)

    def test_observed_rates_retain_events_after_common_prefix(self):
        rows = _rows()
        for r in rows:
            if r["scenario"] == "merge_in" and r["seed"] == 1:
                r["frames"][-1]["collision"] = True
        summary = summarize_comparison(rows, methods=METHODS, scenarios=SCENARIOS,
            primary_case=CASES[1], payload_cases=CASES)
        a, b = [summary["scenario_metrics"][m]["merge_in"] for m in METHODS]
        self.assertEqual(a["cfr_pct"], 0.)
        self.assertEqual(a["observed_cfr_pct"], 25.)
        self.assertAlmostEqual(b["cfr_pct"], 100/3)
        self.assertEqual(a["observed_frame_coverage_pct"], 100.)
        self.assertEqual(b["observed_frame_coverage_pct"], 75.)
        self.assertEqual(a["paired_frame_coverage_pct"], 75.)

    def test_pooled_p95_and_equal_scenario_rate(self):
        rows = _rows()
        for r in rows:
            if r["method"] == METHODS[0] and r["physical_case"] == CASES[1]:
                if r["scenario"] == "straight":
                    r["frames"][0]["planning_latency_ms"] = 100.
                    r["frames"][0]["collision"] = True
        summary = summarize_comparison(rows, methods=METHODS, scenarios=SCENARIOS,
            primary_case=CASES[1], payload_cases=CASES)
        overall = summary["overall"][METHODS[0]]
        self.assertEqual(overall["cfr_pct"], 25.)
        self.assertAlmostEqual(overall["p95_latency_ms"], np.percentile([100, 6, 100, 6, 5, 6, 5], 95))

    def test_different_frame_timestamps_are_rejected(self):
        rows = _rows()
        rows[1]["frames"][0]["time_s"] += .1
        with self.assertRaisesRegex(ValueError, "Paired frame timestamps differ"):
            summarize_comparison(rows, methods=METHODS, scenarios=SCENARIOS,
                primary_case=CASES[1], payload_cases=CASES)

    def test_open_loop_expert_deviation_loader_validates_paired_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mapping = {}
            for method_index, method in enumerate(METHODS):
                run_dir = root / method
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "manifest.json").write_text(json.dumps({
                    "dataset": "/tmp/fake_dataset",
                    "method": method, "horizon_steps": 40, "dt_s": 0.1,
                    "split": "test", "trajectory_source": "trucksim_closed_loop",
                    "trajectory_stage": "final_selected", "reference_sha256": "shared",
                    "data_source": "trucksim",
                    "samples_per_seed": 2,
                    "seeds": [0],
                }), encoding="utf-8")
                with (run_dir / "samples.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.DictWriter(stream, fieldnames=[
                        "sample_index", "inference_seed", "scenario", "physical_case", "reference_sha256", "ade_m", "fde_m", "minade_k_m", "minfde_k_m"
                    ])
                    writer.writeheader()
                    for sample_index in (0, 1):
                        writer.writerow({
                            "sample_index": sample_index,
                            "inference_seed": 0, "scenario": SCENARIOS[sample_index], "physical_case": CASES[1], "reference_sha256": str(sample_index),
                            "ade_m": 0.5 + 0.1 * method_index + 0.01 * sample_index,
                            "fde_m": 1.0 + 0.1 * method_index + 0.02 * sample_index,
                            "minade_k_m": 0.3,
                            "minfde_k_m": 0.7,
                        })
                mapping[method] = run_dir
            distribution = load_expert_deviation_distribution(mapping, METHODS)
            self.assertTrue(distribution["available"])
            self.assertEqual(len(distribution["records"]), 4)
            self.assertEqual(len(distribution["verified_runs"]), 2)
            summary = summarize_comparison([r for r in _rows() if r["physical_case"] == CASES[1]], methods=METHODS,
                scenarios=SCENARIOS, primary_case=CASES[1], payload_cases=[CASES[1]])
            attach_expert_deviation(summary, distribution)
            self.assertAlmostEqual(summary["overall"][METHODS[0]]["ade_m"], .505)
            self.assertEqual(summary["overall"][METHODS[0]]["expert_samples"], 2)
            # Paired ground-truth identities must also match.
            manifest_path = mapping[METHODS[1]] / "manifest.json"
            data = json.loads(manifest_path.read_text()); data["reference_sha256"] = "different"
            manifest_path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_expert_deviation_distribution(mapping, METHODS)

    def test_route_progress_and_distance(self):
        route = [[0.,0.],[10.,0.],[10.,0.],[10.,10.]]
        coords = road_progress_coordinates(np.array([[[8.,.1]], [[10.1,2.]], [[10.1,1.]]]), route)
        np.testing.assert_allclose(coords[:,0], [8,12,11])
        summary = summarize_comparison(_rows(), methods=METHODS, scenarios=SCENARIOS,
            primary_case=CASES[1], payload_cases=CASES)
        self.assertAlmostEqual(summary["overall"][METHODS[0]]["mean_longitudinal_progress_speed_mps"], 20.)
        self.assertAlmostEqual(summary["overall"][METHODS[0]]["travel_distance_m"], 3.5)
        self.assertAlmostEqual(summary["overall"][METHODS[0]]["observed_travel_distance_m"], 4.)


if __name__ == "__main__":
    unittest.main()

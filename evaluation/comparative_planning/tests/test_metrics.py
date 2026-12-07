import csv
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.comparative_planning.metrics import (
    load_expert_deviation_distribution,
    summarize_comparison,
    wilson_interval,
)


METHODS = ["trace_k2_fuel", "trace_k2_vt_cpfm"]
SCENARIOS = ["straight", "merge_in"]
CASES = ["L0_MU08-Fuel", "L4_MU08-Fuel"]


def _rows():
    rows = []
    for case in CASES:
        for scenario in SCENARIOS:
            for seed in (0, 1):
                for method_index, method in enumerate(METHODS):
                    success = not (method_index == 1 and seed == 1 and scenario == "merge_in")
                    rows.append({
                        "method": method,
                        "scenario": scenario,
                        "seed": seed,
                        "physical_case": case,
                        "payload_kg": 0.0 if case.startswith("L0") else 4000.0,
                        "success": success,
                        "goal_completion_time_s": 3.0 + seed if success else None,
                        "collision": False,
                        "road_departure": False,
                        "stability_violation": bool(seed == 1),
                        "max_abs_ltr": 0.4 + 0.01 * seed,
                        "max_abs_roll_deg": 4.0 + seed,
                        "total_fuel_l": 1.0 + method_index * 0.1 + seed * 0.01,
                        "per_truck_fc_l_per_100km": 30.0 + method_index + seed,
                        "planning_latency_ms": [5.0 + method_index, 6.0 + method_index],
                        "initial_state_signature": f"{case}-{scenario}-{seed}",
                        "min_clearance_m": 5.0 - 0.1 * seed - 0.2 * method_index,
                        "min_platoon_spacing_m": 10.0 - 0.1 * seed,
                        "mean_speed_mps": 17.0 + method_index,
                        "distance_mean_m": 80.0 + seed,
                        "rms_longitudinal_jerk_mps3": 0.7 + 0.05 * method_index,
                        "rms_lateral_jerk_mps3": 0.9 + 0.05 * seed,
                        "max_abs_lateral_accel_mps2": 1.4 + 0.1 * method_index,
                    })
    return rows


class ComparativeMetricsTests(unittest.TestCase):
    def test_wilson_interval_is_bounded_and_contains_rate(self):
        lower, upper = wilson_interval(8, 10)
        self.assertLessEqual(0.0, lower)
        self.assertLessEqual(lower, 0.8)
        self.assertLessEqual(0.8, upper)
        self.assertLessEqual(upper, 1.0)

    def test_summary_exposes_candidate_distribution_payloads(self):
        summary = summarize_comparison(
            _rows(), methods=METHODS, scenarios=SCENARIOS,
            primary_case="L4_MU08-Fuel", payload_cases=CASES,
        )
        self.assertEqual(summary["overall"][METHODS[0]]["ngcr_pct"], 100.0)
        self.assertEqual(summary["overall"][METHODS[1]]["ngcr_pct"], 75.0)
        self.assertEqual(summary["scenario_metrics"][METHODS[0]]["merge_in"]["paired_fuel_episodes"], 1)
        self.assertEqual(summary["scenario_metrics"][METHODS[1]]["merge_in"]["paired_fuel_episodes"], 1)
        self.assertEqual(len(summary["fuel_distribution"]), 2 * 2 * 3)
        self.assertEqual(len(summary["stability_distribution"]), len(_rows()))
        self.assertEqual(len(summary["safety_distribution"]), len(_rows()))
        self.assertEqual(len(summary["efficiency_distribution"]), len(_rows()))
        self.assertEqual(len(summary["comfort_distribution"]), len(_rows()))
        self.assertFalse(summary["expert_deviation_distribution"]["available"])
        json.dumps(summary)

    def test_open_loop_expert_deviation_loader_validates_paired_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mapping = {}
            for method_index, method in enumerate(METHODS):
                run_dir = root / method
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "manifest.json").write_text(json.dumps({
                    "dataset": "/tmp/fake_dataset",
                    "split": "val",
                    "data_source": "paired-test",
                    "samples_per_seed": 2,
                    "seeds": [0],
                }), encoding="utf-8")
                with (run_dir / "samples.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.DictWriter(stream, fieldnames=[
                        "sample_index", "inference_seed", "ade_m", "fde_m", "minade_k_m", "minfde_k_m"
                    ])
                    writer.writeheader()
                    for sample_index in (0, 1):
                        writer.writerow({
                            "sample_index": sample_index,
                            "inference_seed": 0,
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


if __name__ == "__main__":
    unittest.main()

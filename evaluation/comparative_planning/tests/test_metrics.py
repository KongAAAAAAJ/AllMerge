import json
import unittest

from evaluation.comparative_planning.metrics import summarize_comparison, wilson_interval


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
                    })
    return rows


class ComparativeMetricsTests(unittest.TestCase):
    def test_wilson_interval_is_bounded_and_contains_rate(self):
        lower, upper = wilson_interval(8, 10)
        self.assertLessEqual(0.0, lower)
        self.assertLessEqual(lower, 0.8)
        self.assertLessEqual(0.8, upper)
        self.assertLessEqual(upper, 1.0)

    def test_summary_uses_paired_fuel_and_all_episodes_for_ngcr(self):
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
        self.assertEqual(summary["goal_distribution"][METHODS[1]]["successes"], 3)
        json.dumps(summary)


if __name__ == "__main__":
    unittest.main()

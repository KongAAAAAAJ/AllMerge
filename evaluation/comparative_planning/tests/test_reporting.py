import tempfile
import unittest
from pathlib import Path

from evaluation.comparative_planning.metrics import summarize_comparison
from evaluation.comparative_planning.reporting import METRIC_PANELS, generate_paper_outputs
from evaluation.comparative_planning.tests.test_metrics import _frames


METHODS = [
    "trace_k2_fuel", "trace_k2_vt_cpfm", "apollo_em", "transfuser_ar"
]
SCENARIOS = ["straight", "curved", "merge_in", "merge_out"]
CASES = ["L0_MU08-Fuel", "L4_MU08-Fuel"]


class ComparativeReportingTests(unittest.TestCase):
    def test_paper_outputs_generate_all_manuscript_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for case in CASES:
                for scenario in SCENARIOS:
                    for seed in (0, 1):
                        for method_index, method in enumerate(METHODS):
                            row = {
                                "vehicle_dimensions": [{"length_m": 8., "width_m": 2.6}] * 3,
                                "evaluation_duration_s": 3.0 + seed,
                                "method": method, "scenario": scenario, "seed": seed,
                                "physical_case": case,
                                "payload_kg": 0.0 if case.startswith("L0") else 4000.0,
                                "full_horizon_completed": True,
                                "collision": False, "road_departure": False,
                                "frames": _frames(2, method_index, seed),
                                "expected_frames": 2,
                            }
                            rows.append(row)

            summary = summarize_comparison(
                rows, methods=METHODS, scenarios=SCENARIOS,
                primary_case="L4_MU08-Fuel", payload_cases=CASES,
            )
            summary["expert_deviation_distribution"] = {
                "available": True,
                "note": "unit-test",
                "verified_runs": [],
                "records": [
                    {"method": METHODS[0], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 0, "inference_seed": 0, "ade_m": 0.5, "fde_m": 0.9},
                    {"method": METHODS[0], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 1, "inference_seed": 0, "ade_m": 0.6, "fde_m": 1.0},
                    {"method": METHODS[1], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 0, "inference_seed": 0, "ade_m": 0.4, "fde_m": 0.8},
                    {"method": METHODS[1], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 1, "inference_seed": 0, "ade_m": 0.45, "fde_m": 0.85},
                    {"method": METHODS[2], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 0, "inference_seed": 0, "ade_m": 0.7, "fde_m": 1.1},
                    {"method": METHODS[2], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 1, "inference_seed": 0, "ade_m": 0.8, "fde_m": 1.2},
                    {"method": METHODS[3], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 0, "inference_seed": 0, "ade_m": 1.2, "fde_m": 2.1},
                    {"method": METHODS[3], "physical_case": CASES[1], "scenario": SCENARIOS[0], "sample_index": 1, "inference_seed": 0, "ade_m": 1.3, "fde_m": 2.2},
                ],
            }
            method_labels = {
                METHODS[0]: "TRACE (K2-Fuel)",
                METHODS[1]: "TRACE (K2+VT-CPFM)",
                METHODS[2]: "Apollo EM Planner",
                METHODS[3]: "TransFuser-AR",
            }
            paper_dir = root / "paper_results"
            generate_paper_outputs(summary, method_labels, paper_dir)

            expected = [
                paper_dir / "planning_comparison_table.tex",
                *[paper_dir / "figures" / f"{name}.pdf" for name in METRIC_PANELS],
            ]
            self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in expected))


if __name__ == "__main__":
    unittest.main()

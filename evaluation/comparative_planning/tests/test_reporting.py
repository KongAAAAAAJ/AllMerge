import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.comparative_planning.metrics import summarize_comparison
from evaluation.comparative_planning.reporting import generate_paper_outputs


METHODS = [
    "trace_k2_fuel", "trace_k2_vt_cpfm", "apollo_em", "transfuser_ar"
]
SCENARIOS = ["straight", "merge_in"]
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
                            episode_dir = root / "episodes" / method / case / scenario
                            episode_dir.mkdir(parents=True, exist_ok=True)
                            npz_path = episode_dir / f"seed_{seed:03d}.npz"
                            road_meta = [{
                                "center_key": "road_lane_0_center",
                                "left_key": "road_lane_0_left",
                                "right_key": "road_lane_0_right",
                            }]
                            xy = np.stack([np.linspace(0, 50, 40), np.zeros(40)], axis=-1).astype(np.float32)
                            positions = np.zeros((3, 3, 2), dtype=np.float32)
                            positions[:, :, 0] = np.arange(3)[:, None] * 5.0
                            positions[:, :, 1] = np.arange(3)[None, :] * 4.0
                            planned = np.tile(xy[None, None], (1, 3, 1, 1))
                            targets = np.asarray([[[50, 0], [50, 4], [50, 8]]], dtype=np.float32)
                            np.savez_compressed(
                                npz_path,
                                road_lane_meta=np.asarray(json.dumps(road_meta)),
                                road_lane_0_center=np.asarray([[0, 0], [50, 0]], dtype=np.float32),
                                road_lane_0_left=np.asarray([[0, 2], [50, 2]], dtype=np.float32),
                                road_lane_0_right=np.asarray([[0, -2], [50, -2]], dtype=np.float32),
                                background_positions=np.zeros((3, 2, 2), dtype=np.float32),
                                position_m=positions,
                                planned_xy_world=planned,
                                target_points_world=targets,
                            )
                            row = {
                                "method": method, "scenario": scenario, "seed": seed,
                                "physical_case": case,
                                "payload_kg": 0.0 if case.startswith("L0") else 4000.0,
                                "success": True, "goal_completion_time_s": 3.0 + seed,
                                "collision": False, "road_departure": False,
                                "stability_violation": False,
                                "max_abs_ltr": 0.4, "max_abs_roll_deg": 4.0,
                                "total_fuel_l": 1.0 + method_index * 0.1,
                                "per_truck_fc_l_per_100km": 30.0 + method_index,
                                "planning_latency_ms": [5.0 + method_index, 6.0 + method_index],
                                "initial_state_signature": f"{case}-{scenario}-{seed}",
                                "episode_npz": str(npz_path.resolve()),
                                "min_clearance_m": 4.0 - 0.1 * method_index,
                                "min_platoon_spacing_m": 9.5,
                                "mean_speed_mps": 18.0 + method_index,
                                "distance_mean_m": 70.0 + seed,
                                "rms_longitudinal_jerk_mps3": 0.8 + 0.02 * method_index,
                                "rms_lateral_jerk_mps3": 0.9 + 0.01 * seed,
                                "max_abs_lateral_accel_mps2": 1.5 + 0.1 * method_index,
                            }
                            rows.append(row)
                            (episode_dir / f"seed_{seed:03d}.json").write_text(
                                json.dumps(row), encoding="utf-8"
                            )

            summary = summarize_comparison(
                rows, methods=METHODS, scenarios=SCENARIOS,
                primary_case="L4_MU08-Fuel", payload_cases=CASES,
            )
            summary["expert_deviation_distribution"] = {
                "available": True,
                "note": "unit-test",
                "verified_runs": [],
                "records": [
                    {"method": METHODS[0], "sample_index": 0, "inference_seed": 0, "ade_m": 0.5, "fde_m": 0.9},
                    {"method": METHODS[0], "sample_index": 1, "inference_seed": 0, "ade_m": 0.6, "fde_m": 1.0},
                    {"method": METHODS[1], "sample_index": 0, "inference_seed": 0, "ade_m": 0.4, "fde_m": 0.8},
                    {"method": METHODS[1], "sample_index": 1, "inference_seed": 0, "ade_m": 0.45, "fde_m": 0.85},
                    {"method": METHODS[2], "sample_index": 0, "inference_seed": 0, "ade_m": 0.7, "fde_m": 1.1},
                    {"method": METHODS[2], "sample_index": 1, "inference_seed": 0, "ade_m": 0.8, "fde_m": 1.2},
                    {"method": METHODS[3], "sample_index": 0, "inference_seed": 0, "ade_m": 1.2, "fde_m": 2.1},
                    {"method": METHODS[3], "sample_index": 1, "inference_seed": 0, "ade_m": 1.3, "fde_m": 2.2},
                ],
            }
            method_labels = {
                METHODS[0]: "TRACE (K2-Fuel)",
                METHODS[1]: "TRACE (K2+VT-CPFM)",
                METHODS[2]: "Apollo EM Planner",
                METHODS[3]: "TransFuser-AR",
            }
            paper_dir = root / "paper_results"
            generate_paper_outputs(summary, method_labels, SCENARIOS, 0, paper_dir)

            expected = [
                paper_dir / "planning_comparison_table.tex",
                paper_dir / "figures" / "planning_comparison.pdf",
                paper_dir / "figures" / "fuel_economy_distribution.pdf",
                paper_dir / "figures" / "chassis_stability_distribution.pdf",
                paper_dir / "figures" / "safety_distribution.pdf",
                paper_dir / "figures" / "efficiency_distribution.pdf",
                paper_dir / "figures" / "ride_comfort_distribution.pdf",
                paper_dir / "figures" / "expert_trajectory_deviation_distribution.pdf",
                paper_dir / "figures" / "planning_latency_distribution.pdf",
            ]
            self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in expected))


if __name__ == "__main__":
    unittest.main()

"""Online A1 anchors from observed scenes and exact lane geometry."""
from __future__ import annotations

import numpy as np
import torch

from highway_env.planner.adaptive_anchors import (
    AdaptiveCandidateBuilder,
    compact_map_features,
    select_diverse_anchors,
)

DEFAULT_NUM_MODES = 10


def mode_names(num_modes: int):
    return tuple(f"DYNAMIC_DIVERSE_{i:02d}" for i in range(int(num_modes)))


class A1AnchorBuilder:
    """Generate a shared candidate pool and retain K diversity-only anchors.

    The raw road-geometry export is converted to the same compact map-feature
    contract consumed by the online A1/A2 candidate generator. This keeps the
    A1 online builder synchronized with the active diffusion path.
    """

    def __init__(self, config: dict):
        self.cfg = dict(config or {})
        self.candidate_builder = AdaptiveCandidateBuilder(
            self.cfg.get(
                "candidate_generation",
                {"config_path": "configs/anchors/control_candidate_pool.yaml"},
            )
        )
        self.num_selected = int(self.cfg.get("num_selected", DEFAULT_NUM_MODES))
        if self.num_selected <= 0:
            raise ValueError("num_selected must be positive")
        if self.num_selected > self.candidate_builder.num_candidates:
            raise ValueError(
                f"num_selected={self.num_selected} exceeds candidate pool "
                f"{self.candidate_builder.num_candidates}"
            )
        self.mode_names = mode_names(self.num_selected)
        self.trajectory_weight = float(self.cfg.get("trajectory_weight", 1.0))
        self.control_weight = float(self.cfg.get("control_weight", 1.0))
        self.length = float(self.candidate_builder.base.config.get("ego_length_m", 8.0))
        self.width = float(self.candidate_builder.base.config.get("ego_width_m", 2.6))

    def build(self, sample: dict) -> dict:
        ego_state = np.asarray(sample["ego_state"], dtype=np.float32)
        maps, map_valid = compact_map_features(sample)
        pool = self.candidate_builder.build_single(
            ego_state=ego_state,
            map_polylines=maps,
            map_valid_mask=map_valid,
            target_acceleration=float(ego_state[2]) if ego_state.size > 2 else 0.0,
        )
        return self.select_pool(pool, ego_state)

    def select_pool(self, pool, ego_state):
        controls = torch.from_numpy(pool["coarse_controls"][None])
        trajectories = torch.from_numpy(pool["coarse_trajectories"][None])
        valid = torch.from_numpy(pool["mode_valid_mask"][None])
        selected = select_diverse_anchors(
            controls, trajectories, valid,
            num_selected=self.num_selected,
            trajectory_weight=self.trajectory_weight,
            control_weight=self.control_weight,
        )[0].numpy()
        selected_controls = pool["coarse_controls"][selected]
        selected_xy = pool["coarse_trajectories"][selected]
        _, dense_future = self.candidate_builder._rollout_many(
            selected_controls, max(float(ego_state[0]), 0.0), return_dense=True
        )
        dense = np.concatenate(
            [np.zeros((self.num_selected, 1, 2), dtype=np.float32), dense_future],
            axis=1,
        )
        return {
            "a1_coarse_controls": selected_controls.astype(np.float32),
            "a1_coarse_trajectories": selected_xy.astype(np.float32),
            "a1_dense_trajectories": dense.astype(np.float32),
            "a1_valid_mask": np.ones((self.num_selected,), dtype=bool),
            "a1_invalid_reasons": np.full(
                (self.num_selected,), "valid", dtype="U40"
            ),
        }

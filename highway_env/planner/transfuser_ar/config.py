from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TransFuserARConfig:
    """AllMerge adaptation settings for the original TransFuser waypoint GRU."""

    prediction_steps: int = 8
    sparse_dt: float = 0.5
    horizon_s: float = 4.0
    dense_dt: float = 0.1
    gru_hidden_size: int = 64
    gru_input_size: int = 4
    gru_output_size: int = 3
    concat_target_point: bool = True

    def validate(self, scene_config) -> None:
        if self.prediction_steps != int(scene_config.horizon_steps):
            raise ValueError(
                "TransFuser-AR prediction_steps must match the shared scene config "
                f"horizon_steps ({self.prediction_steps} != {scene_config.horizon_steps})"
            )
        if abs(self.sparse_dt - float(scene_config.trajectory_dt)) > 1e-9:
            raise ValueError(
                "TransFuser-AR sparse_dt must match the shared scene config "
                f"trajectory_dt ({self.sparse_dt} != {scene_config.trajectory_dt})"
            )
        if abs(self.prediction_steps * self.sparse_dt - self.horizon_s) > 1e-6:
            raise ValueError("prediction_steps * sparse_dt must equal horizon_s")
        if self.gru_hidden_size != 64:
            raise ValueError("Original TransFuser-2022 waypoint GRU uses hidden_size=64")
        if self.gru_input_size != 4 or not self.concat_target_point:
            raise ValueError("This port preserves the original 4D [previous_xy, target_xy] GRU input")
        if self.gru_output_size != 3:
            raise ValueError("This port preserves the original 3D output head; only xy is used")
        if self.dense_dt <= 0.0 or self.horizon_s <= 0.0:
            raise ValueError("horizon_s and dense_dt must be positive")
        if abs(self.horizon_s / self.dense_dt - round(self.horizon_s / self.dense_dt)) > 1e-6:
            raise ValueError("horizon_s must be divisible by dense_dt")

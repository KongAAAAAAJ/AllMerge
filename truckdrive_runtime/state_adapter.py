"""Transform TruckSim Cab/Trailer body-reference poses into one TRACE frame."""
from __future__ import annotations

import numpy as np


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray([[c, -s], [s, c]], dtype=np.float64)


class TruckDriveStateAdapter:
    def __init__(self, config: dict):
        reference = config["reference"]
        self.cab_offset = np.asarray(
            reference["cab_export_reference_to_cab_center_body_m"], dtype=np.float64
        )
        self.trailer_offset = np.asarray(
            reference["trailer_export_reference_to_trailer_center_body_m"], dtype=np.float64
        )
        if self.cab_offset.shape != (2,) or self.trailer_offset.shape != (2,):
            raise ValueError("Cab/Trailer reference offsets must each contain [x, y]")
        if not np.isfinite(np.r_[self.cab_offset, self.trailer_offset]).all():
            raise ValueError("Cab/Trailer reference offsets must be finite")
        self.offsets_verified = bool(reference.get("reference_offsets_verified", False))

    @staticmethod
    def _to_center(pose: np.ndarray, offset_body: np.ndarray) -> np.ndarray:
        result = np.asarray(pose, dtype=np.float64).copy()
        if result.ndim != 2 or result.shape[1] != 3:
            raise ValueError("Pose sequence must have shape [T, 3]")
        for i in range(len(result)):
            result[i, :2] += _rotation(float(result[i, 2])) @ offset_body
        return result

    @staticmethod
    def _align_with_cab_frame(
        native_pose: np.ndarray,
        native_cab_initial: np.ndarray,
        gt_cab_initial: np.ndarray,
    ) -> np.ndarray:
        native = np.asarray(native_pose, dtype=np.float64)
        native_cab_initial = np.asarray(native_cab_initial, dtype=np.float64)
        target = np.asarray(gt_cab_initial, dtype=np.float64)
        if native.ndim != 2 or native.shape[1] != 3:
            raise ValueError("Native pose sequence must have shape [T, 3]")
        if native_cab_initial.shape != (3,) or target.shape != (3,):
            raise ValueError("Cab initial poses must have shape [3]")
        yaw_offset = float(wrap_angle(target[2] - native_cab_initial[2]))
        rotation = _rotation(yaw_offset)
        aligned = native.copy()
        aligned[:, :2] = target[:2] + (native[:, :2] - native_cab_initial[:2]) @ rotation.T
        aligned[:, 2] = wrap_angle(native[:, 2] + yaw_offset)
        return aligned

    def pose_sequences_to_local(self, cab_raw_poses, trailer_raw_poses, gt_cab_initial_pose):
        cab_center = self._to_center(cab_raw_poses, self.cab_offset)
        trailer_center = self._to_center(trailer_raw_poses, self.trailer_offset)
        cab_local = self._align_with_cab_frame(
            cab_center, cab_center[0], gt_cab_initial_pose
        )
        # Apply exactly the same SE(2) transform to the trailer. Independent
        # trailer alignment would hide an incorrect initial hitch relationship.
        trailer_local = self._align_with_cab_frame(
            trailer_center, cab_center[0], gt_cab_initial_pose
        )
        return cab_local, trailer_local

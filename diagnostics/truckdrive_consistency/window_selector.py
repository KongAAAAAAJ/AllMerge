"""Load and align P1/P2 TruckDrive scene windows for consistency diagnosis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


P1_SCHEMA = "trace_truckdrive_v2"
P2_SCHEMA = "trace_truckdrive_control_v2"


def load_scene_pair(p1_root, p2_root, scene_id):
    p1_root, p2_root = Path(p1_root), Path(p2_root)
    p1_manifest = json.loads((p1_root / "reports" / "manifest.json").read_text(encoding="utf-8"))
    p2_manifest = json.loads((p2_root / "manifest.json").read_text(encoding="utf-8"))
    if p1_manifest.get("timeline_policy") != "pose_10hz_box_5hz_lane_1hz_causal_v1":
        raise ValueError("P1 must use the multi-rate Pose-master timeline; regenerate P1")
    if p2_manifest.get("timeline_policy") != "pose_10hz_box_5hz_lane_1hz_causal_v1":
        raise ValueError("P2 must use the multi-rate Pose-master timeline; regenerate P2")
    if p1_manifest.get("schema_version") != P1_SCHEMA:
        raise ValueError(f"P1 schema must be {P1_SCHEMA}")
    if p2_manifest.get("schema_version") != P2_SCHEMA:
        raise ValueError(f"P2 schema must be {P2_SCHEMA}")
    if p1_manifest.get("reference_point") != "cab_bbox_center":
        raise ValueError("P1 must use the V2 Cab bounding-box-center reference")
    if p2_manifest.get("reference_point") != "cab_bbox_center":
        raise ValueError("P2 must use the V2 Cab bounding-box-center reference")

    def scene_record(manifest):
        records = [x for x in manifest["scene_files"] if x["scene_id"] == scene_id]
        if len(records) != 1:
            raise ValueError(f"Expected exactly one {scene_id} record in manifest")
        return records[0]

    p1_record, p2_record = scene_record(p1_manifest), scene_record(p2_manifest)
    if p1_record["name"] != p2_record["name"]:
        raise ValueError("P1/P2 scene filenames do not match")
    with np.load(p1_root / "scenes" / p1_record["name"], allow_pickle=False) as archive:
        p1 = {key: archive[key].copy() for key in archive.files}
    with np.load(p2_root / "scenes" / p2_record["name"], allow_pickle=False) as archive:
        p2 = {key: archive[key].copy() for key in archive.files}

    p1_frames = np.asarray(p1["frame_index"], dtype=np.int64)
    p2_frames = np.asarray(p2["frame_index"], dtype=np.int64)
    if len(np.unique(p1_frames)) != len(p1_frames) or len(np.unique(p2_frames)) != len(p2_frames):
        raise ValueError("P1/P2 frame_index must be unique within a scene")
    if set(p1_frames.tolist()) != set(p2_frames.tolist()):
        raise ValueError("P1/P2 frame_index sets differ; regenerate aligned P1/P2 outputs")
    return p1, p2, p1_manifest, p2_manifest


def select_windows(p1: dict, p2: dict, selection: dict, *, frame_indices=None):
    p1_rows = {int(frame): i for i, frame in enumerate(p1["frame_index"])}
    p2_rows = {int(frame): i for i, frame in enumerate(p2["frame_index"])}
    candidates = []
    for frame in sorted(p2_rows):
        i1, i2 = p1_rows[frame], p2_rows[frame]
        controls = np.asarray(p2["reconstructed_expert_controls"][i2], dtype=np.float64)
        valid = np.asarray(p2["control_future_valid_mask"][i2], dtype=bool)
        if not bool(p2["future_complete"][i2]) or not valid.all() or not np.isfinite(controls).all():
            continue
        # P3 initialisation must coincide with a native Cab/Trailer observation.
        if not bool(np.asarray(p1['ego_body_observed_mask_hist'][i1, -1], dtype=bool).all()):
            continue
        obs_future = np.asarray(p1['ego_body_observed_mask_future'][i1], dtype=bool).all(axis=1)
        if int(obs_future.sum()) < 18:
            continue
        motion = np.asarray(p1["ego_motion_history"][i1, -1], dtype=np.float64)
        articulation = float(p1["ego_articulation_hist"][i1, -1])
        speed = float(p2["kinematic_future_speed"][i2, 0])
        if not np.isfinite(motion[:5]).all() or not np.isfinite([articulation, speed]).all():
            continue
        if abs(float(motion[1])) > float(selection["max_abs_initial_lateral_speed_mps"]):
            continue
        if abs(float(motion[4])) > float(selection["max_abs_initial_yaw_rate_radps"]):
            continue
        if abs(float(np.rad2deg(articulation))) > float(selection["max_abs_initial_articulation_deg"]):
            continue
        if not (float(selection["min_initial_speed_mps"]) <= speed <= float(selection["max_initial_speed_mps"])):
            continue
        candidates.append({
            "frame_index": frame,
            "p1_row": i1,
            "p2_row": i2,
            "initial_speed_mps": speed,
            "initial_lateral_speed_mps": float(motion[1]),
            "initial_yaw_rate_radps": float(motion[4]),
            "initial_articulation_deg": float(np.rad2deg(articulation)),
        })

    if frame_indices is not None:
        requested = [int(x) for x in frame_indices]
        by_frame = {item["frame_index"]: item for item in candidates}
        missing = [x for x in requested if x not in by_frame]
        if missing:
            raise ValueError(f"Requested frames are not eligible under initial-state filters: {missing}")
        return [by_frame[x] for x in requested], len(candidates)

    count = min(int(selection["num_windows"]), len(candidates))
    if count < 1:
        raise ValueError("No eligible TruckDrive windows satisfy the initial-state and control masks")
    indices = np.linspace(0, len(candidates) - 1, count, dtype=int)
    return [candidates[i] for i in indices], len(candidates)


def window_payload(p1: dict, p2: dict, selected: dict) -> dict:
    i1, i2 = int(selected["p1_row"]), int(selected["p2_row"])
    cab_gt = np.asarray(p2["trajectory_poses"][i2], dtype=np.float64)
    trailer_initial = np.asarray(p1["ego_body_poses_hist"][i1, -1, 1], dtype=np.float64)
    trailer_future = np.asarray(p1["ego_body_poses_future"][i1, :, 1], dtype=np.float64)
    trailer_gt = np.concatenate((trailer_initial[None, :], trailer_future), axis=0)
    articulation = np.concatenate((
        np.asarray([p1["ego_articulation_hist"][i1, -1]], dtype=np.float64),
        np.asarray(p1["ego_articulation_future"][i1], dtype=np.float64),
    ))
    observation_mask = np.r_[bool(np.asarray(p1['ego_body_observed_mask_hist'][i1, -1], dtype=bool).all()),
                             np.asarray(p1['ego_body_observed_mask_future'][i1], dtype=bool).all(axis=1)]
    controls = np.asarray(p2["reconstructed_expert_controls"][i2], dtype=np.float64)
    speeds = np.asarray(p2["kinematic_future_speed"][i2], dtype=np.float64)
    if cab_gt.shape != (41, 3) or trailer_gt.shape != (41, 3):
        raise ValueError("TruckDrive V2 diagnostic requires 41 Cab and Trailer poses")
    if controls.shape != (40, 2) or speeds.shape != (41,):
        raise ValueError("TruckDrive V2 diagnostic requires 40 controls and 41 speed states")
    return {
        **selected,
        "cab_gt_local": cab_gt,
        "trailer_gt_local": trailer_gt,
        "articulation_gt_rad": articulation,
        "controls": controls,
        "speed_gt_mps": speeds,
        "initial_motion_body": np.asarray(p1["ego_motion_history"][i1, -1], dtype=np.float64),
        "native_observation_mask": observation_mask,
    }

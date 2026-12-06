"""Build 10 Hz windows on the Pose master timeline with multi-rate masks."""
from collections import Counter
import numpy as np
from .geometry import local_poses, local_vector, wrap
from .feature_builder import build_features, RejectedWindow


def build_windows(scene, tracks, maps, cfg):
    h = cfg['trajectory']['history_steps']
    H = cfg['trajectory']['horizon_steps']
    dt = float(cfg['trajectory']['dt_s'])
    stride = int(cfg['trajectory']['stride_steps'])
    rows, rejected = [], Counter()
    pose_times = np.asarray(scene.times, dtype=np.float64)
    pose_sync = np.asarray(scene.sync, dtype=np.int64)
    map_indices = np.asarray([v[0] for v in maps], dtype=np.int64)
    body_idx = tracks['ego_body_indices']
    body_idx_causal = tracks['ego_body_indices_causal']
    poses = tracks['cab_pose_world']
    poses_causal = tracks['cab_pose_causal_world']
    motion = tracks['cab_motion_world']
    raw = tracks['track_states']
    causal_raw = tracks['track_states_causal']

    pose_dt = np.diff(pose_times)
    for t in range(h - 1, len(pose_times) - H, stride):
        hist = np.arange(t - h + 1, t + 1)
        fut = np.arange(t + 1, t + H + 1)
        all_idx = np.r_[hist, fut]
        clock = pose_times[all_idx]
        grid = np.arange(len(all_idx), dtype=np.float64) * dt
        if np.any(np.abs(np.diff(clock) - dt) > .015) or np.max(np.abs(clock - clock[0] - grid)) > .015:
            rejected['non_contiguous_pose_10hz'] += 1
            continue
        if (body_idx[all_idx] < 0).any():
            rejected['missing_ego_body_target'] += 1
            continue
        if (body_idx_causal[hist] < 0).any():
            rejected['missing_ego_body_causal_history'] += 1
            continue
        if not np.isfinite(poses_causal[t]).all() or not np.isfinite(poses[fut]).all():
            rejected['missing_cab_pose'] += 1
            continue
        if not np.isfinite(motion[hist, :5]).all():
            rejected['missing_history_motion'] += 1
            continue

        m = int(np.searchsorted(map_indices, t, side='right') - 1)
        if m < 0:
            rejected['no_causal_map'] += 1
            continue
        map_age = float(pose_times[t] - maps[m][1])
        if map_age < -1e-6 or map_age > cfg['road_geometry']['max_snapshot_age_s']:
            rejected['no_causal_map'] += 1
            continue

        origin = poses_causal[t]
        hp = poses_causal[hist]
        fp = poses[fut]
        try:
            features, quality = build_features(origin, motion[t], fp, maps[m][2], tracks, t, cfg)
        except RejectedWindow as exc:
            rejected[str(exc)] += 1
            continue

        body_target = raw[all_idx[:, None], body_idx[all_idx]]
        body_hist_causal = causal_raw[hist[:, None], body_idx_causal[hist]]
        body_pose_hist = local_poses(body_hist_causal[..., :3], origin)
        body_pose_future = local_poses(body_target[h:, :, :3], origin)
        articulation_hist = wrap(body_pose_hist[:, 0, 2] - body_pose_hist[:, 1, 2])
        articulation_future = wrap(body_pose_future[:, 0, 2] - body_pose_future[:, 1, 2])
        local_future = local_poses(fp, origin).astype(np.float32)
        pose_hist = local_poses(hp, origin).astype(np.float32)
        local_motion = motion[hist].copy()
        for i, pose in enumerate(hp):
            local_motion[i, :2] = local_vector(local_motion[i, :2], pose[2])
            local_motion[i, 2:4] = local_vector(local_motion[i, 2:4], pose[2])

        n = cfg['features']['max_agents']
        af = np.zeros((n, H + 1, 3), np.float32)
        am = np.zeros((n, H + 1), bool)
        ao = np.zeros((n, H + 1), bool)
        ai = np.zeros((n, H + 1), bool)
        ad = np.zeros((n, H + 1, 2), np.float32)
        for slot, j in enumerate(quality['agent_track_slots']):
            if j < 0:
                continue
            time_idx = np.r_[t, fut]
            valid = tracks['track_valid'][time_idx, j]
            am[slot] = valid
            ao[slot] = tracks['track_observed_mask'][time_idx, j]
            ai[slot] = tracks['track_interpolated_mask'][time_idx, j]
            af[slot, valid] = local_poses(raw[time_idx[valid], j, :3], origin)
            ad[slot, valid] = raw[time_idx[valid], j, 7:9]

        cab_j = body_idx[:, 0]
        cab_observed = tracks['track_observed_mask'][all_idx, cab_j[all_idx]]
        trailer_j = body_idx[:, 1]
        trailer_observed = tracks['track_observed_mask'][all_idx, trailer_j[all_idx]]
        cab_interpolated = tracks['track_interpolated_mask'][all_idx, cab_j[all_idx]]
        trailer_interpolated = tracks['track_interpolated_mask'][all_idx, trailer_j[all_idx]]

        # Most recent native annotation at or before the current Pose tick.
        box_pose = np.asarray([f.pose_index for f in scene.boxes], dtype=np.int64)
        box_row = int(np.searchsorted(box_pose, t, side='right') - 1)
        annotation_time = float(scene.boxes[box_row].time) if box_row >= 0 else float('nan')
        annotation_sync = int(scene.boxes[box_row].sync) if box_row >= 0 else -1
        annotation_age = float(pose_times[t] - pose_times[box_pose[box_row]]) if box_row >= 0 else float('inf')

        row = {
            **features, **quality,
            'trajectory_poses': np.vstack((np.zeros((1, 3), np.float32), local_future)),
            'trajectory_dense': local_future[:, :2],
            'trajectory': local_future[4::5, :2],
            'trajectory_observed_mask': np.r_[cab_observed[h - 1], cab_observed[h:]].astype(bool),
            'trajectory_interpolated_mask': np.r_[cab_interpolated[h - 1], cab_interpolated[h:]].astype(bool),
            'ego_pose_history': pose_hist,
            'ego_motion_history': local_motion.astype(np.float32),
            'ego_body_poses_hist': body_pose_hist.astype(np.float32),
            'ego_body_poses_future': body_pose_future.astype(np.float32),
            'ego_body_dimensions': body_hist_causal[-1, :, 7:9].astype(np.float32),
            'ego_body_dimensions_history': body_hist_causal[:, :, 7:9].astype(np.float32),
            'ego_body_dimensions_future': body_target[h:, :, 7:9].astype(np.float32),
            'ego_body_observed_mask_hist': np.column_stack((cab_observed[:h], trailer_observed[:h])),
            'ego_body_observed_mask_future': np.column_stack((cab_observed[h:], trailer_observed[h:])),
            'ego_body_interpolated_mask_future': np.column_stack((cab_interpolated[h:], trailer_interpolated[h:])),
            'ego_articulation_hist': articulation_hist.astype(np.float32),
            'ego_articulation_future': articulation_future.astype(np.float32),
            'agent_future_poses': af, 'agent_future_valid_mask': am,
            'agent_future_observed_mask': ao, 'agent_future_interpolated_mask': ai,
            'agent_future_dimensions': ad,
            'platoon_reference_poses': np.empty((0, H + 1, 3), np.float32),
            'ego_index': np.int64(0), 'frame_index': np.int64(t),
            'sync_key': np.int64(pose_sync[t]), 'pose0_world': origin,
            'pose_timestamp_s': float(pose_times[t]),
            'annotation_timestamp_s': annotation_time,
            'annotation_sync_key': np.int64(annotation_sync),
            'annotation_age_s': np.float32(annotation_age),
            'map_timestamp_s': float(maps[m][1]),
            'map_sync_key': np.int64(pose_sync[int(maps[m][0])]),
            'dense_dt': np.float32(dt), 'trajectory_horizon_s': np.float32(H * dt),
            'training_ready': False,
        }
        rows.append(row)

    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
    return arrays, dict(rejected)

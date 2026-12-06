"""Build pose-grid tracks from asynchronous TruckDrive annotations.

Pose is the 10 Hz master clock. Bounding-box observations remain explicitly
marked at their native 5 Hz cadence. Intermediate target states are interpolated
only between adjacent observations (at most two pose ticks apart); prediction-time
states use the latest past observation and constant-velocity propagation only.
"""
import numpy as np
from .geometry import wrap

TRACK_FIELDS = ('x_global','y_global','yaw_global','vel_x','vel_y','acc_x','acc_y','length','width')
EGO_CLASSES = ('Vehicle-EgoVehicle-Cab','Vehicle-EgoVehicle-Trailer')


def valid_box(obj):
    return (obj['Tracking_ID'] >= 0 and all(k in obj for k in TRACK_FIELDS)
            and np.isfinite([obj[k] for k in TRACK_FIELDS]).all()
            and obj['length'] > 0 and obj['width'] > 0)


def _body_indices(valid, classes, parents, track_ids):
    out = np.full((valid.shape[0], 2), -1, np.int64)
    for t in range(valid.shape[0]):
        for j in np.flatnonzero(valid[t]):
            cls = classes[t, j]
            if cls in EGO_CLASSES:
                k = EGO_CLASSES.index(cls)
                if out[t, k] >= 0:
                    raise ValueError(f'duplicate ego body at pose index {t}: {cls}')
                out[t, k] = j
        cab, trailer = out[t]
        if cab >= 0 and trailer >= 0:
            if parents[t, trailer] != str(track_ids[cab]).split(':')[-1]:
                out[t, 1] = -1
    return out


def build_tracks(scene, *, max_interpolation_pose_steps=2, max_causal_age_pose_steps=1):
    """Return target tracks and strictly causal input tracks on the Pose grid."""
    n_pose = len(scene.sync)
    n_box = len(scene.boxes)
    keys = sorted({o['id'] for f in scene.boxes for o in f.objects if valid_box(o)})
    indices = {k: i for i, k in enumerate(keys)}
    n_tracks = len(keys)
    raw_shape = (n_box, n_tracks)
    raw_states = np.full((*raw_shape, 9), np.nan, np.float64)
    raw_valid = np.zeros(raw_shape, bool)
    raw_classes = np.full(raw_shape, '', dtype='U64')
    raw_parents = np.full(raw_shape, '', dtype='U64')
    raw_hard = np.full(raw_shape, '', dtype='U16')
    raw_interp = np.zeros(raw_shape, bool)
    transforms = []
    invalid = 0

    for bi, frame in enumerate(scene.boxes):
        accepted = [o for o in frame.objects if valid_box(o)]
        invalid += len(frame.objects) - len(accepted)
        if not accepted:
            raise ValueError(f'{scene.name}: no valid boxes at sync {frame.sync}')
        mat = np.asarray(accepted[0]['velodyne2global'], float)
        if mat.shape != (4, 4) or not np.isfinite(mat).all():
            raise ValueError(f'{scene.name}: invalid annotation transform at sync {frame.sync}')
        transforms.append(mat)
        for obj in accepted:
            j = indices[obj['id']]
            if raw_valid[bi, j]:
                raise ValueError(f'duplicate object {obj["id"]} at sync {frame.sync}')
            if not np.allclose(mat, obj['velodyne2global'], atol=1e-6):
                raise ValueError('inconsistent annotation transform within a frame')
            raw_states[bi, j] = [obj[k] for k in TRACK_FIELDS]
            raw_valid[bi, j] = True
            raw_classes[bi, j] = obj['class-id']
            raw_parents[bi, j] = str(obj['Parent_id'])
            raw_hard[bi, j] = str(obj['hardLabel_3d'])
            raw_interp[bi, j] = str(obj['interpolated']).lower() == 'true'

    box_pose = np.asarray([f.pose_index for f in scene.boxes], dtype=np.int64)
    if np.any(box_pose < 0) or np.any(box_pose >= n_pose) or len(np.unique(box_pose)) != len(box_pose):
        raise ValueError(f'{scene.name}: bounding-box sync keys do not map uniquely to Pose indices')
    if np.any(np.diff(box_pose) <= 0):
        raise ValueError(f'{scene.name}: bounding-box observations are not ordered on Pose timeline')

    # Native observations embedded in the 10 Hz Pose timeline.
    shape = (n_pose, n_tracks)
    states = np.full((*shape, 9), np.nan, np.float64)
    valid = np.zeros(shape, bool)
    observed = np.zeros(shape, bool)
    interpolated = np.zeros(shape, bool)
    classes = np.full(shape, '', dtype='U64')
    parents = np.full(shape, '', dtype='U64')
    hard = np.full(shape, '', dtype='U16')

    for bi, pose_i in enumerate(box_pose):
        states[pose_i] = raw_states[bi]
        valid[pose_i] = raw_valid[bi]
        observed[pose_i] = raw_valid[bi]
        classes[pose_i] = raw_classes[bi]
        parents[pose_i] = raw_parents[bi]
        hard[pose_i] = raw_hard[bi]

    # Interpolate only one missing 10 Hz tick between adjacent 5 Hz observations.
    for j in range(n_tracks):
        obs_rows = np.flatnonzero(raw_valid[:, j])
        for left_bi, right_bi in zip(obs_rows[:-1], obs_rows[1:]):
            left_i, right_i = int(box_pose[left_bi]), int(box_pose[right_bi])
            gap = right_i - left_i
            if gap <= 1 or gap > max_interpolation_pose_steps:
                continue
            if raw_classes[left_bi, j] != raw_classes[right_bi, j] or raw_parents[left_bi, j] != raw_parents[right_bi, j]:
                continue
            t0, t1 = float(scene.times[left_i]), float(scene.times[right_i])
            if t1 <= t0:
                continue
            for pose_i in range(left_i + 1, right_i):
                alpha = (float(scene.times[pose_i]) - t0) / (t1 - t0)
                a, b = raw_states[left_bi, j], raw_states[right_bi, j]
                row = a + alpha * (b - a)
                row[2] = a[2] + alpha * float(wrap(b[2] - a[2]))
                states[pose_i, j] = row
                valid[pose_i, j] = True
                interpolated[pose_i, j] = True
                classes[pose_i, j] = raw_classes[left_bi, j]
                parents[pose_i, j] = raw_parents[left_bi, j]
                hard[pose_i, j] = raw_hard[left_bi, j]

    # Causal view: last observed box at or before each Pose tick. No future boxes
    # are consulted. One 10 Hz tick of CV propagation bridges the 5 Hz cadence.
    causal = np.full_like(states, np.nan)
    causal_valid = np.zeros(shape, bool)
    causal_age = np.full(shape, np.inf, np.float32)
    causal_classes = np.full_like(classes, '')
    causal_parents = np.full_like(parents, '')
    observed_pose_by_track = [box_pose[np.flatnonzero(raw_valid[:, j])] for j in range(n_tracks)]
    for j in range(n_tracks):
        obs_pose = observed_pose_by_track[j]
        if not len(obs_pose):
            continue
        obs_rows = np.flatnonzero(raw_valid[:, j])
        for pose_i in range(n_pose):
            k = int(np.searchsorted(obs_pose, pose_i, side='right') - 1)
            if k < 0:
                continue
            source_pose = int(obs_pose[k])
            age_steps = pose_i - source_pose
            if age_steps > max_causal_age_pose_steps:
                continue
            source_row = int(obs_rows[k])
            row = raw_states[source_row, j].copy()
            age_s = float(scene.times[pose_i] - scene.times[source_pose])
            row[0] += row[3] * age_s
            row[1] += row[4] * age_s
            # Estimate yaw rate from the two latest native observations only.
            if k >= 1:
                prev_row = int(obs_rows[k - 1])
                dt_obs = float(scene.times[source_pose] - scene.times[int(obs_pose[k - 1])])
                if dt_obs > 0:
                    yaw_rate = float(wrap(raw_states[source_row, j, 2] - raw_states[prev_row, j, 2])) / dt_obs
                    row[2] += yaw_rate * age_s
            causal[pose_i, j] = row
            causal_valid[pose_i, j] = True
            causal_age[pose_i, j] = age_s
            causal_classes[pose_i, j] = raw_classes[source_row, j]
            causal_parents[pose_i, j] = raw_parents[source_row, j]

    body_indices = _body_indices(valid, classes, parents, np.asarray(keys))
    body_indices_causal = _body_indices(causal_valid, causal_classes, causal_parents, np.asarray(keys))

    cab_pose = np.full((n_pose, 3), np.nan, np.float64)
    cab_pose_causal = np.full((n_pose, 3), np.nan, np.float64)
    cab_motion = np.full((n_pose, 9), np.nan, np.float64)
    for i in range(n_pose):
        j = body_indices[i, 0]
        if j >= 0:
            cab_pose[i] = states[i, j, :3]
        jc = body_indices_causal[i, 0]
        if jc >= 0:
            row = causal[i, jc]
            cab_pose_causal[i] = row[:3]
            cab_motion[i, :4] = row[3:7]
            obs_pose = observed_pose_by_track[jc]
            k = int(np.searchsorted(obs_pose, i, side='right') - 1)
            if k >= 1:
                source_pose = int(obs_pose[k])
                prev_pose = int(obs_pose[k - 1])
                source_row = int(np.flatnonzero(raw_valid[:, jc])[k])
                prev_row = int(np.flatnonzero(raw_valid[:, jc])[k - 1])
                dt_obs = float(scene.times[source_pose] - scene.times[prev_pose])
                if dt_obs > 0:
                    cab_motion[i, 4] = float(wrap(raw_states[source_row, jc, 2] - raw_states[prev_row, jc, 2])) / dt_obs

    # Keep localization motion as a separate provenance stream.
    yaw = np.unwrap(scene.rpy[:, 2])
    p = scene.xyz[:, :2]
    velocity = np.full_like(p, np.nan)
    acceleration = np.full_like(p, np.nan)
    rates = np.full_like(scene.rpy, np.nan)
    dt = np.diff(scene.times)
    velocity[1:] = np.diff(p, axis=0) / dt[:, None]
    acceleration[2:] = np.diff(velocity[1:], axis=0) / dt[1:, None]
    rates[1:] = np.diff(np.unwrap(scene.rpy, axis=0), axis=0) / dt[:, None]
    pose_motion = np.column_stack((velocity, acceleration, rates[:, 2], scene.rpy[:, 0], rates[:, 0], scene.rpy[:, 1], rates[:, 1]))
    bad = np.flatnonzero(abs(dt - .1) > .015) + 1
    for i in bad:
        pose_motion[i:min(i + 2, len(pose_motion))] = np.nan

    # Native annotation data is retained for auditability and observed-only metrics.
    return dict(
        cab_pose_world=cab_pose, cab_pose_causal_world=cab_pose_causal,
        cab_motion_world=cab_motion, track_ids=np.asarray(keys),
        track_states=states, track_valid=valid, track_observed_mask=observed,
        track_interpolated_mask=interpolated, track_classes=classes,
        track_parent_ids=parents, track_hard_labels=hard,
        track_interpolated=interpolated, ego_body_indices=body_indices,
        track_states_causal=causal, track_valid_causal=causal_valid,
        track_causal_age_s=causal_age, track_classes_causal=causal_classes,
        track_parent_ids_causal=causal_parents, ego_body_indices_causal=body_indices_causal,
        raw_box_track_states=raw_states, raw_box_track_valid=raw_valid,
        raw_box_pose_indices=box_pose, raw_box_track_classes=raw_classes, raw_box_track_interpolated=raw_interp,
        raw_box_track_parent_ids=raw_parents, annotation_transforms=np.stack(transforms),
        invalid_boxes=invalid, pose_world=np.column_stack((p, yaw)), pose_motion=pose_motion,
    )

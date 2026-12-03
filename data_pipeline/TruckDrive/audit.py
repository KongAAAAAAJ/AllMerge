"""Report data availability without claiming training readiness."""
import numpy as np


def scene_report(scene,tracks,arrays,rejected):
    n=len(arrays.get('ego_state',[])); indices=[f.pose_index for f in scene.boxes]
    sync_delta=scene.times[indices]-np.array([f.time for f in scene.boxes]); total=int(tracks['track_valid'].sum())
    return dict(scene_id=scene.name,pose_frames=len(scene.sync),box_frames=len(scene.boxes),lane_snapshots=len(scene.lanes),
        valid_boxes=total,invalid_boxes=int(tracks['invalid_boxes']),unique_tracks=len(tracks['track_ids']),
        paired_ego_frames=int(np.all(tracks['ego_body_indices']>=0,axis=1).sum()),
        pose_annotation_time_delta_s=[float(sync_delta.min()),float(sync_delta.max())],
        theoretical_windows=max(0,len(scene.boxes)-44),samples=n,rejected=rejected,
        map_quality_ok=int(arrays['map_quality_ok'].sum()) if n else 0,
        current_or_target_degraded=int((~arrays['map_quality_ok']).sum()) if n else 0,
        current_preview_short=int((arrays['road_current_forward_m']<arrays['road_preview_requested_m']).sum()) if n else 0,
        target_point_truncated=int(arrays['target_point_truncated'].sum()) if n else 0,
        max_map_age_s=float(np.max(arrays['annotation_timestamp_s']-arrays['map_timestamp_s'])) if n else None,
        training_ready=0,unavailable=['steering_command','steering_feedback','chassis_roll','chassis_roll_rate','chassis_pitch','chassis_pitch_rate','rear_axle_reference','payload','road_mu','control_labels'])

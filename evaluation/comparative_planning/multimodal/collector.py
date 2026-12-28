"""Observed-only TRACE call followed by extraction of the same plan and its context."""
import json

import numpy as np

from ..open_loop import H, DT, local_to_world, prepare_trace
from ..runner import _target_points_world


def world(poses, origins):
    """Convert [ego, mode/partner, time, 3] from the planning ego's frame."""
    flat = poses.reshape(len(origins), -1, 3)
    return local_to_world(flat, origins).reshape(poses.shape).astype(np.float32)


def collect(runtime, sample, seed, verify=False):
    identity, features, origins, dims, env, targets, _, bg, route = sample
    features = features.copy()
    ltr0 = features.pop('koopman_ltr0').reshape(3)

    def infer(enabled):
        inputs = prepare_trace(runtime, features, origins, dims, env, seed)
        return runtime.infer(features, **inputs, collect_candidate_diagnostics=enabled)

    if verify:
        baseline = infer(False)
        assert 'candidate_diagnostics' not in baseline
    result = infer(True)
    if verify:
        for key in ('trajectory_mode_idx', 'pose', 'control', 'states', 'ltr', 'speeds',
                    'jtp_status', 'jtp_iterations', 'pose_candidates', 'trajectory_candidate_valid_mask'):
            np.testing.assert_array_equal(baseline[key], result[key], err_msg=f"{identity}: {key}")

    diag = result['candidate_diagnostics'].copy()
    mode = diag['selected_mode']
    mask = result['trajectory_candidate_valid_mask']
    idx = np.arange(3), mode
    poses = world(result['pose_candidates'], origins)
    states = result['states_candidates'].copy()
    if (mask.shape != (3, 10) or poses.shape != (3, 10, H+1, 3)
            or states.shape[:3] != poses.shape[:3] or result['ltr_candidates'].shape != poses.shape[:3]
            or result['control_candidates'].shape != (3, 10, H, 2)
            or not mask[idx].all() or not result['jtp_projection_returned']):
        raise ValueError(f'Invalid TRACE candidate grid or selection: {identity}')
    np.testing.assert_array_equal(mode, result['trajectory_mode_idx'])
    np.testing.assert_array_equal(result['control_nominal'], result['control_candidates'][idx])
    np.testing.assert_allclose(result['trajectory_dense_time_s'], np.arange(1, H+1)*DT, atol=1e-6)
    np.testing.assert_allclose(result['pose_candidates'][:, :, 0], 0, atol=2e-3)
    # K2 decodes the lifted history at t=0. Preserve that reconstruction separately.
    observed = features['koopman_state_hist_si'][:, -1]
    np.testing.assert_allclose(observed[:, 0], [v.body_vx_mps for v in env.controlled_vehicles], atol=1e-4)
    ltr = result['ltr_candidates'].copy()
    final_states, final_ltr = result['states'].copy(), result['ltr'].copy()
    states[:, :, 0], ltr[:, :, 0] = observed[:, None], ltr0[:, None]
    final_states[:, 0], final_ltr[:, 0] = observed, ltr0
    final = world(result['pose'], origins)
    partners = world(diag.pop('reference_local'), origins)
    rows = result['platoon_diagnostics']
    refs = [r['references'] for r in rows]
    for i, group in enumerate(refs):
        for j, ref in enumerate(group):
            other = ref['vehicle_id']
            if ref['source'] != ('current' if other < i else 'initial'):
                raise ValueError('Unexpected reference source on independent frame')
            if other < i:
                np.testing.assert_allclose(partners[i, j, :, :2], final[other, :, :2], atol=2e-3)
    current = np.array([[*a.position, a.heading] for a in env.background_vehicles]).reshape(-1, 1, 3)
    data = dict(diag, candidate_controls=result['control_candidates'], candidate_poses_world=poses,
                candidate_states=states, candidate_longitudinal_velocity=states[..., 0],
                candidate_ltr=ltr, mode_valid_mask=mask,
                decoded_states0=result['states_candidates'][:, :, 0], decoded_ltr0=result['ltr_candidates'][:, :, 0],
                decoded_final_states0=result['states'][:, 0], decoded_final_ltr0=result['ltr'][:, 0],
                selected_nominal_pose=poses[idx], selected_final_pose=final,
                selected_final_velocity=final_states[..., 0], selected_final_states=final_states,
                selected_final_ltr=final_ltr, selected_final_controls=result['control'],
                jtp_status=result['jtp_diagnostics']['status_by_vehicle'],
                platoon_reference_poses=partners, platoon_diagnostics=json.dumps(rows),
                reference_ids=[[r['vehicle_id'] for r in group] for group in refs],
                reference_sources=[[r['source'] for r in group] for group in refs],
                background_future_poses=np.concatenate((current, bg), axis=1),
                vehicle_dimensions=dims, origins=origins,
                navigation_target=_target_points_world(features, origins[:, :2], origins[:, 2]),
                target_lane=np.asarray(targets, dtype=str),
                current_lane=np.asarray([v.lane_index for v in env.controlled_vehicles], dtype=str),
                road_geometry=json.dumps(env.road.network.to_config()),
                progress_reference=json.dumps(route.tolist()),
                payload_kg=features['koopman_payload_kg'].reshape(3),
                road_mu=features['koopman_road_mu'].reshape(3),
                state_history=features['koopman_state_hist_si'],
                control_history=features['koopman_control_hist_si'])
    data['anchor_poses_world'] = world(data.pop('anchor_poses'), origins)
    for key in ('candidate_controls', 'candidate_poses_world', 'candidate_states', 'candidate_ltr',
                'anchor_poses_world', 'selected_final_pose', 'selected_final_states', 'selected_final_ltr',
                'selected_final_controls', 'background_future_poses', 'platoon_reference_poses'):
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Nonfinite {key}: {identity}')
    return {k: np.asarray(v) for k, v in data.items()}

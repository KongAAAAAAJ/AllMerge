"""Standalone scene reader. Requires Python 3 and NumPy, no simulator or project imports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def check_files(folder):
    record = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    for name, checksum in record['files'].items():
        if digest(folder/name) != checksum:
            raise ValueError(f'Checksum mismatch: {folder/name}')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_scene(folder):
    """Return metadata, prediction arrays, replay poses [41,11,3], and complete recorded episode."""
    folder = Path(folder)
    check_files(folder)
    scene = json.loads((folder/'scene.json').read_text(encoding='utf8'))
    with np.load(folder/'planning_data.npz', allow_pickle=False) as raw:
        data = dict(raw)
    with np.load(folder/'actor_truth.npz', allow_pickle=False) as raw:
        expert = dict(raw)
    k = scene['frame_index']
    truth = expert['states'][k:k+41]
    if truth.shape != (41, 11, 9) or data['candidate_poses_world'].shape != (3, 10, 41, 3):
        raise ValueError('Incomplete prediction or recording')
    np.testing.assert_allclose(data['time_s'], np.arange(41)/10, atol=1e-8)
    np.testing.assert_allclose(expert['time_s'][k:k+41]-expert['time_s'][k], data['time_s'], atol=1e-8)
    np.testing.assert_allclose(data['vehicle_dimensions'], expert['dimensions'])
    np.testing.assert_allclose(data['selected_final_pose'][:, 0], truth[0, :3, :3], atol=.002, rtol=0)
    np.testing.assert_allclose(data['background_future_poses'], truth[:, 3:, :3].transpose(1, 0, 2))
    np.testing.assert_allclose(data['selected_nominal_pose'],
                               data['candidate_poses_world'][np.arange(3), data['selected_mode']])
    with np.load(folder/'expert_episode.npz', allow_pickle=False) as raw:
        rows = np.flatnonzero(raw['frame_index'] == k)
        ids = raw['ego_index'][rows]
        np.testing.assert_array_equal(np.sort(ids), np.arange(3))
        np.testing.assert_allclose(raw['koopman_pose0_si'][rows], data['origins'][ids], atol=.002, rtol=0)
    replay = read_csv(folder/'replay_trajectories.csv')
    if len(replay) != 451:
        raise ValueError('Expected 41 steps and 11 actors')
    xyz = np.empty((41, 11, 3))
    for index, r in enumerate(replay):
        t, j = divmod(index, 11)
        if (int(r['actor_index']) != j or int(r['step']) != t or float(r['time_s']) != t/10
                or r['actor_id'] != scene['vehicles'][j]['actor_id']
                or r['source'] != ('trace_final' if j < 3 else 'recorded_background')):
            raise ValueError(f'Replay row {index} is out of sync')
        xyz[t, j] = [float(r[key]) for key in ('x_m', 'y_m', 'yaw_rad')]
    np.testing.assert_allclose(xyz[:, :3], data['selected_final_pose'].transpose(1, 0, 2))
    np.testing.assert_allclose(xyz[:, 3:], truth[:, 3:, :3])
    labels = read_csv(folder/'candidate_metrics.csv')
    if len(labels) != 30:
        raise ValueError('Expected 30 candidate labels')
    for index, r in enumerate(labels):
        i, m = divmod(index, 10)
        ok = all(r[f] == 'True' for f in ('valid', 'offline_safe', 'stable', 'control_ok', 'navigation_ok_v2'))
        if ((int(r['vehicle_index']), int(r['mode_index'])) != (i, m)
                or ok != (r['task_feasible'] == 'True') or ok != data['task_feasible'][i, m]):
            raise ValueError(f'Inconsistent candidate label {i}/{m}')
    if data['task_feasible'][scene['vehicle_index']].sum() != scene['task_modes']:
        raise ValueError('Displayed count differs from saved labels')
    return scene, data, xyz, expert


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().folder
    if (root/'scene.json').exists():
        folders = [root]
    else:
        check_files(root)
        folders = [root/r['folder'] for r in read_csv(root/'final_cases.csv')]
    for directory in folders:
        info, plans, replay, recorded = load_scene(directory)
        print(f"{directory.name}: {info['task_modes']}/10, replay {replay.shape}, "
              f"recorded {recorded['states'].shape}")

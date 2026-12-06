"""Anchor-independent raw episode loading and reproducible episode splits."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from data_pipeline.expert_collection.trajectories import TRAJECTORY_SOURCES, expert_local_poses


DEFAULT_DATASET_ROOT = Path("outputs/expert_dataset/expert_trucksim_dual_100k")
RAW_DATASET_SCHEMA = "trace_expert_raw_k2_v3"

def raw_episode_paths(root: Path, split: str):
    """Read the current dual-track TruckSim raw dataset and deterministic episode split."""
    if split not in ("all", "train", "val", "test"):
        raise ValueError("Raw split must be all, train, val, or test")
    manifest_path = root / 'reports/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not manifest.get('complete') or manifest.get('schema_version') != RAW_DATASET_SCHEMA:
        raise ValueError(f'Expected a completed {RAW_DATASET_SCHEMA} dataset at {root}')
    if not np.isclose(float(manifest['trajectory']['dt_s']), 0.1):
        raise ValueError('Raw A0 controls require a 0.1 s observation grid')
    records = manifest['episode_files']
    paths = sorted((root / 'episodes').glob('episode_*.npz'))
    if len(paths) != len(records) or {p.name for p in paths} != {r['name'] for r in records}:
        raise ValueError('Raw episode inventory differs from manifest')
    if len({r['episode_index'] for r in records}) != len(records):
        raise ValueError('Duplicate raw episode IDs')
    # Match expert_dataset.split_shards: one final shard per episode, same sort,
    # RandomState shuffle, reserved splits and largest-remainder allocation.
    by_name = {r['name']: r for r in records}
    paths.sort(key=lambda p: f"shard_{int(by_name[p.name]['episode_index']):06d}.npz")
    ratios = np.asarray(manifest['split_ratios'], dtype=float)
    if ratios.shape != (3,) or not np.isfinite(ratios).all() or (ratios < 0).any() or ratios.sum() <= 0:
        raise ValueError('Invalid raw split ratios')
    ratios /= ratios.sum()
    active = [i for i, ratio in enumerate(ratios) if ratio > 0]
    counts = np.zeros(3, dtype=int)
    if len(paths) >= len(active):
        counts[active] = 1
        exact = (len(paths) - len(active)) * ratios
        extras = np.floor(exact).astype(int)
        counts += extras
        order = sorted(active, key=lambda i: exact[i] - extras[i], reverse=True)
        for i in order[:len(paths) - int(counts.sum())]:
            counts[i] += 1
    else:
        counts[active[:len(paths)]] = 1
    indices = np.arange(len(paths))
    np.random.RandomState(int(manifest['split_seed'])).shuffle(indices)
    if split == 'all':
        selected = paths
    else:
        offset = {"train": 0, "val": int(counts[0]), "test": int(counts[0] + counts[1])}[split]
        count = int(counts[("train", "val", "test").index(split)])
        selected = [paths[i] for i in indices[offset:offset+count]]
    if not selected:
        raise ValueError(f'Raw dataset has no {split} episodes')
    return selected, by_name, {
        'dataset_schema_version': manifest['schema_version'],
        'declared_platoon_size': manifest.get('platoon_size'),
        'source_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'split': split, 'split_seed': int(manifest['split_seed']), 'split_ratios': ratios.tolist(),
        'selected_episode_files': [p.name for p in selected],
        **({'training_episode_files': [p.name for p in selected]} if split == 'train' else {}),
        'split_counts': dict(zip(('train', 'val', 'test'), counts.astype(int).tolist())),
        'split_policy': 'episode-level; matches one-episode-per-shard split_shards',
    }



class RawExpertDataset(Dataset):
    """Observed scenes and expert targets; never synthesizes A1 features or labels."""
    FEATURE_KEYS = ('ego_state', 'agent_states', 'agent_valid_mask', 'map_polylines',
                    'map_valid_mask', 'target_point', 'target_lane_polyline')
    ROAD_KEYS = ('road_lane_geometry', 'road_lane_point_mask', 'road_lane_mask',
                 'road_current_lane_slot', 'road_target_lane_slot',
                 'road_lane_connections', 'road_lane_meta')
    CONTEXT_KEYS = ('koopman_state_hist_si', 'koopman_control_hist_si', 'koopman_pose0_si',
                    'koopman_payload_kg', 'koopman_road_mu')

    def __init__(self, root=DEFAULT_DATASET_ROOT, split='test', max_samples=None, include_platoon_reference=False, trajectory_source='polynomial'):
        self.root = Path(root)
        self.split = split
        self.data_source = 'trucksim'
        self.shard_paths, records, self.split_manifest = raw_episode_paths(self.root, split)
        self.dataset_schema_version = self.split_manifest['dataset_schema_version']
        if trajectory_source not in TRAJECTORY_SOURCES:
            raise ValueError(f'Unknown trajectory_source: {trajectory_source}')
        self.trajectory_source = trajectory_source
        self.include_platoon_reference = bool(include_platoon_reference)
        self.platoon_size = None
        self.controlled_ego_indices = None
        self._index = []
        self._frame_rows = []
        self._cached_index = None
        self._cached = None
        for file_index, path in enumerate(self.shard_paths):
            with np.load(path, allow_pickle=False) as data:
                required = (*self.FEATURE_KEYS, *self.ROAD_KEYS, *self.CONTEXT_KEYS, 'polynomial_future_xy',
                            'trucksim_future_poses', 'episode_index', 'frame_index', 'ego_index')
                missing = [key for key in required if key not in data.files]
                if missing:
                    raise ValueError(f'{path.name}: missing raw fields {missing}')
                count = len(data['ego_state'])
                if count != int(records[path.name]['samples']):
                    raise ValueError(f'{path.name}: sample count differs from raw manifest')
                if not np.all(data['episode_index'] == records[path.name]['episode_index']):
                    raise ValueError(f'{path.name}: episode ID differs from raw manifest')
                ego_ids = tuple(int(value) for value in np.unique(data['ego_index']))
                expected_ego_ids = tuple(range(len(ego_ids)))
                if ego_ids != expected_ego_ids:
                    raise ValueError(f'{path.name}: controlled ego IDs must be contiguous from zero, got {ego_ids}')
                if self.platoon_size is None:
                    self.platoon_size = len(ego_ids)
                    self.controlled_ego_indices = expected_ego_ids
                elif ego_ids != self.controlled_ego_indices:
                    raise ValueError(f'{path.name}: platoon size differs across episode shards')
                for key, shape in (('polynomial_future_xy', (count,40,2)),
                                   ('trucksim_future_poses', (count,40,3)),
                                   ('koopman_state_hist_si', (count,5,5)),
                                   ('koopman_control_hist_si', (count,4,2))):
                    if data[key].shape != shape:
                        raise ValueError(f'{path.name}: {key} must have shape {shape}')
                frame_rows = {}
                if self.include_platoon_reference:
                    for row, (frame, ego) in enumerate(zip(data['frame_index'], data['ego_index'])):
                        frame = int(frame)
                        ego = int(ego)
                        if ego not in self.controlled_ego_indices:
                            raise ValueError(f'{path.name}: unexpected controlled ego_index={ego}')
                        group = frame_rows.setdefault(frame, {})
                        if ego in group:
                            raise ValueError(f'{path.name}: duplicate ego={ego} at frame={frame}')
                        group[ego] = row
                    expected = set(self.controlled_ego_indices)
                    incomplete = {frame: sorted(set(rows)) for frame, rows in frame_rows.items()
                                  if set(rows) != expected}
                    if incomplete:
                        raise ValueError(f'{path.name}: incomplete synchronized platoon frames: '
                                         f'{dict(list(incomplete.items())[:5])}')
            self._frame_rows.append(frame_rows)
            remaining = count if max_samples is None else max(0, min(count, max_samples-len(self._index)))
            self._index.extend((file_index, row) for row in range(remaining))
            if max_samples is not None and len(self._index) >= max_samples:
                break
        declared_platoon_size = self.split_manifest.get('declared_platoon_size')
        if declared_platoon_size is not None and self.platoon_size != int(declared_platoon_size):
            raise ValueError(
                f'Raw manifest platoon_size={declared_platoon_size} differs from episode shards={self.platoon_size}'
            )

    def __len__(self):
        return len(self._index)

    def __getstate__(self):
        # Windows workers should load their own episode, not receive a copy of
        # the parent's potentially large decompressed scene/road cache.
        state = self.__dict__.copy()
        state['_cached_index'] = None
        state['_cached'] = None
        return state

    def _future_poses(self, row):
        if self.trajectory_source == 'polynomial':
            return expert_local_poses(self._cached['polynomial_future_xy'][row]).astype(np.float32)
        return np.concatenate((np.zeros((1, 3), np.float32),
                               self._cached['trucksim_future_poses'][row]), axis=0)

    @staticmethod
    def _partner_poses_in_ego_frame(ego_pose, partner_pose, partner_future):
        from data_pipeline.expert_collection.trajectories import world_poses_to_local
        c, s = np.cos(partner_pose[2]), np.sin(partner_pose[2])
        world = np.array(partner_future, dtype=np.float64, copy=True)
        world[:, :2] = world[:, :2] @ np.array([[c, s], [-s, c]]) + partner_pose[:2]
        world[:, 2] += partner_pose[2]
        return world_poses_to_local(world, ego_pose)

    def __getitem__(self, index):
        file_index, row = self._index[index]
        if self._cached_index != file_index:
            with np.load(self.shard_paths[file_index], allow_pickle=False) as data:
                names = (*self.FEATURE_KEYS, *self.ROAD_KEYS, *self.CONTEXT_KEYS, 'polynomial_future_xy',
                         'trucksim_future_poses', 'episode_index', 'frame_index', 'ego_index',
                         'seed', 'dense_dt', 'trajectory_horizon_s')
                self._cached = {key: np.array(data[key], copy=True) for key in names if key in data.files}
            self._cached_index = file_index
        data = self._cached
        tensor = lambda key: torch.as_tensor(np.array(data[key][row], copy=True))
        features = {key: (tensor(key).bool() if key.endswith('_mask') else tensor(key).float())
                    for key in self.FEATURE_KEYS}
        for key in self.ROAD_KEYS:
            if key in data:
                value = tensor(key)
                features[key] = (value.bool() if key.endswith('_mask') or key == 'road_lane_connections'
                                 else value.long() if key.endswith('_slot') else value.float())
        poses = torch.from_numpy(self._future_poses(row))
        targets = {'trajectory': poses[5::5, :2].clone(),
                   'trajectory_dense': poses[1:, :2].clone(),
                   'trajectory_poses': poses,
                   **{key: tensor(key).float() for key in self.CONTEXT_KEYS}}
        if self.include_platoon_reference:
            frame = int(data['frame_index'][row])
            ego_index = int(data['ego_index'][row])
            ego_pose = np.asarray(data['koopman_pose0_si'][row], dtype=np.float32)
            partner_indices = [value for value in self.controlled_ego_indices if value != ego_index]
            partner_rows = [self._frame_rows[file_index][frame][value] for value in partner_indices]
            if partner_rows:
                partner_poses = np.stack([
                    self._partner_poses_in_ego_frame(
                        ego_pose,
                        data['koopman_pose0_si'][partner_row],
                        self._future_poses(partner_row),
                    )
                    for partner_row in partner_rows
                ], axis=0)
            else:
                partner_poses = np.empty((0, self._future_poses(row).shape[0], 3), dtype=np.float32)
            targets['platoon_reference_poses'] = torch.as_tensor(
                partner_poses, dtype=torch.float32
            )
        for key in ('dense_dt', 'trajectory_horizon_s'):
            if key in data:
                targets[key] = tensor(key).float()
        metadata = {key: int(data[key][row]) for key in ('episode_index', 'frame_index', 'ego_index', 'seed') if key in data}
        metadata.update(data_source=self.data_source, dataset_split=self.split,
                        dataset_schema_version=self.dataset_schema_version,
                        shard_path=str(self.shard_paths[file_index]), shard_sample_index=row)
        return features, targets, metadata

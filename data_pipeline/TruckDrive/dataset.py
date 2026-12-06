"""Independent scene-shard dataset. P1 is diagnostic-only until P2/P3."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .preprocess import SCHEMA


class TruckDriveExpertDataset(Dataset):
    FEATURE_KEYS=('ego_state','agent_states','agent_valid_mask','map_polylines','map_valid_mask','target_point','target_lane_polyline')
    ROAD_KEYS=('road_lane_geometry','road_lane_point_mask','road_lane_mask','road_current_lane_slot','road_target_lane_slot','road_lane_connections','road_lane_meta')
    TARGET_KEYS=('trajectory','trajectory_dense','trajectory_poses','ego_pose_history','ego_motion_history',
        'ego_body_poses_hist','ego_body_poses_future','ego_body_dimensions','ego_body_dimensions_history','ego_body_dimensions_future',
        'ego_articulation_hist','ego_articulation_future','agent_future_poses','agent_future_valid_mask','agent_future_dimensions',
        'platoon_reference_poses','dense_dt','trajectory_horizon_s','ego_state_observed_mask','ego_state_estimated_mask',
        'agent_track_slots','road_lane_degraded','road_lane_directed_connections','road_lane_lateral_roles')
    META_KEYS=('frame_index','sync_key','ego_index','map_sync_key','pose_timestamp_s','annotation_timestamp_s','map_timestamp_s',
               'map_quality_ok','training_ready','target_point_truncated','target_intent_source','road_current_forward_m','road_target_forward_m','road_preview_requested_m')

    def __init__(self,root,split='smoke',max_samples=None):
        self.root=Path(root); self.split=split; self.data_source='truckdrive'
        self.manifest=json.loads((self.root/'reports/manifest.json').read_text(encoding='utf-8'))
        if self.manifest['schema_version']!=SCHEMA or not self.manifest['complete']: raise ValueError('expected completed TruckDrive Cab-center data (schema v2)')
        self.dataset_schema_version=self.manifest['schema_version']
        self.platoon_size=1; self.training_ready=False; self.shard_paths=[]; self._index=[]; self._cached=None; self._cached_index=None
        names=({r['scene_id'] for r in self.manifest['scene_files']} if split=='all'
               else set(self.manifest['splits'][split]))
        records=[r for r in self.manifest['scene_files'] if r['scene_id'] in names]
        for r in records:
            path=self.root/'scenes'/r['name']; count=int(r['samples']); index=len(self.shard_paths); self.shard_paths.append(path)
            remaining=count if max_samples is None else min(count,max_samples-len(self._index)); self._index.extend((index,i) for i in range(remaining))
            if max_samples is not None and len(self._index)>=max_samples: break
        if not self._index: raise ValueError(f'no samples in split {split}')

    def __len__(self): return len(self._index)

    def __getstate__(self):
        return {**self.__dict__,'_cached':None,'_cached_index':None}

    def __getitem__(self,index):
        file_i,row=self._index[index]
        if self._cached_index!=file_i:
            with np.load(self.shard_paths[file_i],allow_pickle=False) as data:
                self._cached={k:data[k] for k in (*self.FEATURE_KEYS,*self.ROAD_KEYS,*self.TARGET_KEYS,*self.META_KEYS)}
            self._cached_index=file_i
        data=self._cached
        def tensor(k):
            a=torch.as_tensor(np.array(data[k][row],copy=True))
            return a.bool() if a.dtype==torch.bool else a.long() if not a.is_floating_point() else a.float()
        features={k:tensor(k) for k in (*self.FEATURE_KEYS,*self.ROAD_KEYS)}
        targets={k:tensor(k) for k in self.TARGET_KEYS}
        # Current articulated geometry is a present-time observation used by
        # the shared safety-geometry interface. Future body annotations remain
        # targets and are never exposed to prediction-time safety evaluation.
        features['ego_body_poses_initial'] = targets['ego_body_poses_hist'][-1]
        features['ego_body_dimensions'] = targets['ego_body_dimensions']
        features['ego_articulation_angle'] = targets['ego_articulation_hist'][-1]
        meta={k:data[k][row].item() for k in self.META_KEYS}
        meta.update(data_source=self.data_source,dataset_split=self.split,
                    dataset_schema_version=self.dataset_schema_version,
                    scene_id=self.shard_paths[file_i].stem,shard_path=str(self.shard_paths[file_i]),shard_sample_index=row)
        return features,targets,meta

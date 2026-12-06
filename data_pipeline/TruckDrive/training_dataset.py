"""Training adapter for Cab-center P1/P2 V2; no changes to expert labels or losses."""
from pathlib import Path
import json
import numpy as np
import torch
from .dataset import TruckDriveExpertDataset


class TruckDriveTrainingDataset(TruckDriveExpertDataset):
    CONTEXT_KEYS = ('koopman_state_hist_si', 'koopman_control_hist_si', 'koopman_pose0_si',
                    'koopman_payload_kg', 'koopman_road_mu')

    def __init__(self, root, control_root, split, max_samples=None, *, history_attitude, allow_smoke_split=False):
        super().__init__(root, split=split)
        if self.manifest['reference_point'] != 'cab_bbox_center':
            raise ValueError('TruckDrive requires Cab-center P1 V2')
        if self.manifest['smoke'] and not allow_smoke_split:
            raise ValueError('Single-scene data is diagnostic only; use the explicit smoke config')
        if history_attitude != 'nominal_zero':
            raise ValueError('TruckDrive attitude is unobserved; explicitly choose nominal_zero for initial-state approximation')
        self.control_root = Path(control_root)
        self.control_manifest = json.loads((self.control_root/'manifest.json').read_text(encoding='utf-8'))
        cm = self.control_manifest
        if (cm['schema_version'],cm['reference_point']) != ('trace_truckdrive_control_v2','cab_bbox_center'):
            raise ValueError('TruckDrive control sidecar must be Cab-center V2')
        if cm['splits'] != self.manifest['splits'] or cm['scene_files'] != self.manifest['scene_files']:
            raise ValueError('P1/P2 scene manifests differ')
        vehicle = cm['config']['vehicle']
        self.payload = float(vehicle['nominal_payload_kg']); self.mu = float(vehicle['nominal_road_mu'])
        self.wheelbase = float(vehicle['wheelbase_m'])
        self.rear_offset = float(vehicle['cab_center_to_rear_axle_m'])
        self._controls = None; self._control_file = None; self._joins = []
        # Join by scene and sync key, not incidental row order. Drop incomplete histories before limiting samples.
        for path in self.shard_paths:
            with np.load(path,allow_pickle=False) as p1, np.load(self.control_root/'scenes'/path.name,allow_pickle=False) as p2:
                a,b=p1['sync_key'],p2['sync_key']; lookup={int(k):i for i,k in enumerate(b)}
                if len(set(map(int,a)))!=len(a) or len(lookup)!=len(b) or set(map(int,a))!=set(lookup):
                    raise ValueError(f'{path.name}: P1/P2 sync keys differ or are duplicated')
                order=np.array([lookup[int(k)] for k in a]); h=p2['reconstructed_control_hist'][order]
                if h.shape!=(len(a),4,2) or p2['control_history_valid_mask'].shape!=(len(a),4):
                    raise ValueError(f'{path.name}: invalid historical control shape')
                for key in ('pose0_world','ego_pose_history','trajectory_poses','frame_index'):
                    np.testing.assert_allclose(p1[key],p2[key][order],rtol=0,atol=2e-5,err_msg=f'{path.name}: {key} differs')
                if str(p2['reference_point'])!='cab_bbox_center' or str(p2['schema_version'])!='trace_truckdrive_control_v2':
                    raise ValueError(f'{path.name}: sidecar schema mismatch')
                for key,val in [('nominal_payload_kg',self.payload),('nominal_road_mu',self.mu),('wheelbase_m',self.wheelbase),('cab_center_to_rear_axle_m',self.rear_offset)]:
                    if not np.isclose(float(p2[key]),val): raise ValueError(f'{path.name}: {key} differs from manifest')
                valid=p2['control_history_valid_mask'][order].all(axis=1)&np.isfinite(h).all(axis=(1,2))
                valid &= np.isfinite(p1['ego_motion_history'][:,:,[0,1,4]]).all(axis=(1,2))
                self._joins.append((order,valid))
        self._index=[(f,r) for f,r in self._index if self._joins[f][1][r]]
        if max_samples is not None: self._index=self._index[:int(max_samples)]
        if not self._index: raise ValueError(f'No TruckDrive windows with complete history in {split}')

    def __getstate__(self):
        return {**super().__getstate__(), '_controls':None,'_control_file':None}

    def __getitem__(self,index):
        features,targets,meta=super().__getitem__(index)
        file_i,row=self._index[index]
        if self._control_file!=file_i:
            with np.load(self.control_root/'scenes'/self.shard_paths[file_i].name,allow_pickle=False) as z:
                self._controls=z['reconstructed_control_hist']
            self._control_file=file_i
        controls=torch.from_numpy(self._controls[self._joins[file_i][0][row]].astype(np.float32,copy=True))
        motion=targets['ego_motion_history']
        state=torch.zeros((5,5),dtype=torch.float32)
        state[:,:3]=motion[:,[0,1,4]] # Cab center, each historical body frame
        ego=features['ego_state'].clone()
        ego[5:7]=controls[-1,1] # both are proxies; not observed actuator channels
        ego[10:14]=0. # nominal roll/pitch and rates; not measured
        features['ego_state']=ego
        targets.update(koopman_state_hist_si=state,koopman_control_hist_si=controls,
                       koopman_pose0_si=torch.zeros(3),koopman_payload_kg=torch.tensor(self.payload),
                       koopman_road_mu=torch.tensor(self.mu))
        # Preserve source validity masks; do not label nominal values as observations.
        meta.update(data_source='truckdrive',dataset_split=self.split,
                    dataset_schema_version=self.dataset_schema_version,
                    reference_point='cab_bbox_center',history_attitude='nominal_zero',
                    steering_source='reconstructed_previous_interval')
        if not all(torch.isfinite(x).all() for x in features.values()):
            raise ValueError(f'{meta["scene_id"]}: nonfinite model feature')
        return features,targets,meta

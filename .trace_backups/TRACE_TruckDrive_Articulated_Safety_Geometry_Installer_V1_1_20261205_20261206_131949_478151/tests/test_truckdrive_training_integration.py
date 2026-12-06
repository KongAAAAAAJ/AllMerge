"""Source-selection, history adapter, and checkpoint identity regression tests."""
import json
import numpy as np
import pytest
import torch
from data_pipeline.dataset_factory import build_expert_dataset
from data_pipeline.truckdrive.training_dataset import TruckDriveTrainingDataset
from tests.test_trace_fuel_aware_evaluation import _dataset, _k2_checkpoint
from highway_env.planner.diffusion.common.execution import VehicleExecution
from highway_env.planner.diffusion.config.experiment import load_mode_yaml
from highway_env.planner.adaptive_anchors import AdaptiveCandidateBuilder


def _truckdrive_fixture(tmp):
    root, side = tmp/'p1', tmp/'p2'
    for path in (root/'reports',root/'scenes',side/'scenes'): path.mkdir(parents=True)
    cls=TruckDriveTrainingDataset; n=2
    a={k:np.zeros(n,dtype=np.float32) for k in (*cls.FEATURE_KEYS,*cls.ROAD_KEYS,*cls.TARGET_KEYS,*cls.META_KEYS)}
    a.update(ego_state=np.zeros((n,14),np.float32),ego_motion_history=np.zeros((n,5,9),np.float32),
             ego_pose_history=np.zeros((n,5,3),np.float32),trajectory_poses=np.zeros((n,41,3),np.float32),
             trajectory_dense=np.zeros((n,40,2),np.float32),platoon_reference_poses=np.zeros((n,0,41,3),np.float32),
             pose0_world=np.array([[5.,1.,0.],[6.,1.,0.]]),sync_key=np.array([7,9]),frame_index=np.array([10,12]),
             ego_state_observed_mask=np.zeros((n,14),bool),ego_state_estimated_mask=np.zeros((n,14),bool))
    a['ego_state'][:,[5,6,10,11,12,13]]=np.nan; a['ego_motion_history'][:,:,5:]=np.nan; a['ego_motion_history'][:,:,0]=20
    np.savez(root/'scenes/scene_1.npz',**a)
    records=[dict(scene_id='scene_1',name='scene_1.npz',samples=2)]
    manifest=dict(schema_version='trace_truckdrive_v2',reference_point='cab_bbox_center',complete=True,smoke=True,splits={'smoke':['scene_1']},scene_files=records)
    (root/'reports/manifest.json').write_text(json.dumps(manifest))
    vehicle=dict(nominal_payload_kg=0.,nominal_road_mu=.8,wheelbase_m=6.35,cab_center_to_rear_axle_m=-4.336)
    cm=dict(manifest,schema_version='trace_truckdrive_control_v2',config={'vehicle':vehicle});(side/'manifest.json').write_text(json.dumps(cm))
    order=[1,0]; b={k:a[k][order] for k in ('sync_key','frame_index','pose0_world','ego_pose_history','trajectory_poses')};b.update(vehicle,reference_point=np.array('cab_bbox_center'),schema_version=np.array('trace_truckdrive_control_v2'),reconstructed_control_hist=np.tile([[[.2,.03]]],(n,4,1)),control_history_valid_mask=np.array([[False]*4,[True]*4]));np.savez(side/'scenes/scene_1.npz',**b)
    return root,side


def test_dataset_factory_join_and_nominal_history(tmp_path):
    root,side=_truckdrive_fixture(tmp_path)
    options=dict(control_root=side,history_attitude='nominal_zero',allow_smoke_split=True)
    ds=build_expert_dataset(root,'smoke',data_source='truckdrive',trajectory_source='observed_cab',truckdrive_options=options)
    assert len(ds)==1
    f,t,m=ds[0]; assert m['sync_key']==7 and m['history_attitude']=='nominal_zero'
    assert t['koopman_state_hist_si'].shape==(5,5) and t['koopman_control_hist_si'].shape==(4,2)
    assert t['platoon_reference_poses'].shape==(0,41,3) and torch.isfinite(f['ego_state']).all()
    torch.testing.assert_close(t['koopman_state_hist_si'][:,0],torch.full((5,),20.))
    torch.testing.assert_close(t['koopman_control_hist_si'][:,1],torch.full((4,),.03))
    assert not t['ego_state_observed_mask'].any()
    assert 'reconstructed_expert_controls' not in t
    with pytest.raises(ValueError,match='diagnostic only'):
        build_expert_dataset(root,'smoke',data_source='truckdrive',trajectory_source='observed_cab',truckdrive_options={**options,'allow_smoke_split':False})
    raw=tmp_path/'raw';_dataset(raw)
    assert build_expert_dataset(raw,'test').platoon_size==1


def test_k2_identity_and_unchanged_loss_config(tmp_path):
    p=tmp_path/'k2.pt';_k2_checkpoint(p)
    cfg=dict(model='koopman_k2',checkpoint=str(p),vehicle_id='truckdrive',reference_point='cab_bbox_center')
    with pytest.raises(ValueError,match='vehicle_id'): VehicleExecution(cfg)
    checkpoint=torch.load(p,weights_only=True);checkpoint.update(vehicle_id='truckdrive',reference_point='cab_bbox_center');torch.save(checkpoint,p)
    m=VehicleExecution(cfg);assert not any(x.requires_grad for x in m.koopman.parameters())
    a=load_mode_yaml('configs/train/diffusion.yaml')['losses']; b=load_mode_yaml('configs/train/diffusion_truckdrive.yaml')['losses']
    assert set(a)==set(b) and a['training_scheme']==b['training_scheme']=='anchor_consistent'
    assert all(a[k]==b[k] for k in a if k not in ('safety','fuel'))


def test_anchor_reference_offset():
    c=np.zeros((1,40,2),np.float32); c[:,:,1]=.02
    a=AdaptiveCandidateBuilder({'base':{'wheelbase_m':6.35}}); b=AdaptiveCandidateBuilder({'base':{'wheelbase_m':6.35,'reference_offset_m':4.336}})
    _,rear=a._rollout_many(c,20.,return_dense=True);_,cab=b._rollout_many(c,20.,return_dense=True)
    yaw=np.arange(1,41)*.1*20*np.tan(.02)/6.35
    expected=4.336*np.column_stack((np.cos(yaw)-1,np.sin(yaw)))
    np.testing.assert_allclose(cab[0]-rear[0],expected,atol=1e-5)

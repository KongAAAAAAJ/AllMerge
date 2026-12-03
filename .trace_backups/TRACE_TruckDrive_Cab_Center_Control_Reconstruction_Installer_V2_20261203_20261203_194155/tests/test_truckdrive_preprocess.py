"""Focused P1 tests; no TruckSim DLL or full training."""
import json
from pathlib import Path
import numpy as np
import pytest
from torch.utils.data import DataLoader
from data_pipeline.truckdrive.geometry import local_point,local_vector,project
from data_pipeline.truckdrive.preprocess import load_config,preprocess,split_scenes
from data_pipeline.truckdrive.dataset import TruckDriveExpertDataset


def write_scene(root):
    path=root/'scene_1_1';
    for name in ('poses','calibrations','annotations/bounding_boxes','annotations/lane_lines'): (path/name).mkdir(parents=True)
    n=50; pose=np.array([[i,i*.1,2*i,0,0,0,0,0,1] for i in range(n)],float)
    np.savetxt(path/'poses/gt_trajectory.txt',pose,header='SYNC\nFIELDS',comments='')
    def tf(a,b): return dict(header={'frame_id':a},child_frame_id=b,transform={'translation':dict(x=0.,y=0.,z=0.),'rotation':dict(x=0.,y=0.,z=0.,w=1.)})
    (path/'calibrations/calib_tf_tree_full.json').write_text(json.dumps({'vehicle_cab':tf('vehicle','cab'),'cab_velodyne':tf('cab','velodyne')}))
    for i in range(n):
        x=2.*i; mat=np.eye(4); mat[0,3]=x
        def box(j,cls,pos,parent='-1',length=5.):
            return {'id':f'Vehicle:{j}','Tracking_ID':j,'class-id':cls,'Parent_id':parent,'hardLabel_3d':'True','interpolated':False,'x_global':pos,'y_global':0.,'yaw_global':0.,'vel_x':20.,'vel_y':0.,'acc_x':0.,'acc_y':0.,'length':length,'width':2.,'velodyne2global':mat.tolist()}
        objects=[box(1,'Vehicle-EgoVehicle-Cab',x,length=6.7),box(2,'Vehicle-EgoVehicle-Trailer',x-10,'1',16),box(3,'Vehicle-Passenger',x+30)]
        if i==6: objects.pop() # missing observation must remain masked, never filled with a zero vehicle
        objects.append({'Tracking_ID':-9999})
        name=f'{i:04d}_{int(round(i*1e8))}.json'
        (path/'annotations/bounding_boxes'/name).write_text(json.dumps(objects))
        if i%10==0:
            def line(j,y): return dict(obj_class='lane_line',obj_id=j,points=[[-30-x,y,0],[300-x,y,0]],lane_line_type='single_white_solid',degraded=False)
            lane=dict(obj_class='lane_segment',obj_id=10,points=[[-30-x,0,0],[300-x,0,0]],left_line=11,right_line=12,prev_lanes='',next_lanes='',left_lanes='',right_lanes='',current_lane=True,has_stop_line=False)
            (path/'annotations/lane_lines'/name).write_text(json.dumps([lane,line(11,2),line(12,-2)]))
    return path


def test_local_coordinates_and_projection():
    np.testing.assert_allclose(local_point([10,22],[10,20,np.pi/2]),[2,0],atol=1e-12)
    np.testing.assert_allclose(local_vector([0,2],np.pi/2),[2,0],atol=1e-12)
    _,s,off,yaw=project(np.array([[0.,0.],[10.,0.]]),[4.,2.]); np.testing.assert_allclose([s[0],off[0],yaw[0]],[4,2,0])


def test_scene_level_split():
    cfg={'train_ratio':.8,'val_ratio':.1,'test_ratio':.1,'seed':0}; ids=[f'scene_{i}_1' for i in range(30)]
    a=split_scenes(ids,cfg); b=split_scenes(ids[::-1],cfg); assert a==b
    assert set.union(*map(set,a.values()))==set(ids) and sum(map(len,a.values()))==len(ids)
    assert all(a[k] for k in a)


def test_actual_preprocessing_contract_on_synthetic_scene(tmp_path):
    write_scene(tmp_path/'raw'); cfg=load_config('configs/data/truckdrive.yaml'); out=tmp_path/'output'
    manifest=preprocess(cfg,tmp_path/'raw',out,['1_1'],smoke=True)
    assert manifest['splits']=={'smoke':['scene_1_1']} and not manifest['training_ready']
    # History at t=0 lacks derivatives, so the first two theoretical windows are excluded.
    ds=TruckDriveExpertDataset(out); assert len(ds)==4 and ds.platoon_size==1
    f,t,m=next(iter(DataLoader(ds,batch_size=2)))
    assert f['ego_state'].shape==(2,14) and f['road_lane_geometry'].shape==(2,16,256,9)
    assert f['agent_states'].shape==(2,16,11) and t['platoon_reference_poses'].shape==(2,0,41,3)
    assert t['trajectory_poses'].shape==(2,41,3) and t['trajectory'].shape==(2,8,2)
    np.testing.assert_allclose(t['trajectory_poses'][:,-1,0].numpy(),80.)
    np.testing.assert_allclose(f['target_point'][:,0].numpy(),80.)
    assert np.isnan(f['ego_state'][:,[5,6,10,11,12,13]].numpy()).all()
    assert not t['ego_state_estimated_mask'][:,[5,6,10,11,12,13]].any()
    assert not f['agent_valid_mask'][0].any() # frame 6 omitted its one background vehicle
    assert f['agent_valid_mask'][1,0] and np.allclose(f['agent_states'][1,0,2:6].numpy(),0.,atol=1e-5)
    assert (m['map_timestamp_s']<=m['annotation_timestamp_s']).all()
    assert not m['training_ready'].any()
    np.testing.assert_allclose(t['ego_articulation_future'].numpy(),0.)
    with np.load(out/'scenes/scene_1_1.npz',allow_pickle=False) as z:
        assert z['track_valid'].shape==(50,3) and not z['track_valid'][6,2]
        assert z['raw_lane_snapshots_json'].ndim==0
    with pytest.raises(ValueError,match='at least 3 scenes'): preprocess(cfg,tmp_path/'raw',tmp_path/'other',smoke=False)

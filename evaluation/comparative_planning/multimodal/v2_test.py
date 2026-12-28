"""V2 offline contracts."""
import numpy as np
from highway_env.road.road import RoadNetwork
from highway_env.road.lane import StraightLane

from .v2 import lane_test
from .v2_report import choose
from .metrics import diversity


def test_successor_and_wrong_branch():
    road = RoadNetwork()
    for i in range(4):
        road.add_lane('b','c',StraightLane([0,4*i],[100,4*i]))
    road.add_lane('c','e',StraightLane([100,12],[200,12]))
    road.add_lane('c','d',StraightLane([100,8],[200,8]))
    paths = np.zeros((3,41,3))
    paths[...,0] = np.arange(41)+65
    paths[:,0,1] = 8
    paths[:,1:,1] = 12
    paths[1,-5:,1] = 8
    paths[2,-5,1] = 8
    ok,entry,status,_ = lane_test(road,paths,np.array(['b','c','2']),np.array(['b','c','3']),
                                  'merge_out',dict(terminal_steps=5,use_lane_successors=True))
    assert ok.tolist()==[True,False,False]
    assert status[1]=='wrong_branch' and entry[0]==.1


def test_task_pair_threshold():
    xy=np.zeros((3,40,2))
    vx=np.zeros((3,40))
    vx[1]=.5
    vx[2]=10
    cfg=dict(distinct_trajectory_m=.5,distinct_velocity_mps=.5)
    for valid,expected in (([1,1,0],True),([1,0,0],False),([0,0,0],False)):
        mask=np.array(valid,bool)
        assert diversity(xy,vx,mask,mask,cfg)['distinct_safe_pair']==expected


def test_coverage_and_episode_exclusion():
    rows=[dict(vehicle_index=j,episode_index=ep,sample_index=i,change_required=True,
               final_platoon_safe=True,final_task_feasible=True,final_entry_s=.5,common_reference=True,
               task_modes=3,dar=True,task_lateral_m=score,task_entry_spread_s=.2,task_ratio=.3)
          for i,(j,ep,score) in enumerate([(0,1,1.),(1,2,.95),(2,2,.94),(0,3,.93)])]
    _,main,extra=choose({'straight':rows},dict(selection=dict(follower_quality_ratio=.95),
                                               extra_cases_per_scenario=3))
    assert main[0]['vehicle_index']==1
    assert [p[0] and p[0]['episode_index'] for p in extra]==[1,3,None]

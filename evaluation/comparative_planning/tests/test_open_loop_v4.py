"""Independent open-loop metric and Frenet predictor contract tests."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
from evaluation.comparative_planning.open_loop import evaluate_plan, local_to_world, predict
from evaluation.comparative_planning.metrics import attach_expert_deviation, load_expert_deviation_distribution, summarize_comparison
from evaluation.comparative_planning.tests.test_metrics import _rows, METHODS, SCENARIOS, CASES

# Load the actual pure torch predictor without importing native environment modules.
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('frenet_prediction_v4',ROOT/'highway_env/planner/diffusion/common/background_prediction.py')
frenet=importlib.util.module_from_spec(spec);spec.loader.exec_module(frenet)


def test_all_future_steps_and_center_vs_footprint():
    origins=np.array([[130.,0.,0.],[115.,0.,0.],[100.,0.,0.]])
    poses=np.repeat(origins[:,None,:],40,axis=1)
    poses[...,0]+=np.arange(1,41)*2.4
    reference=poses.copy()
    poses[0,:,1]=1.8  # center inside road; rectangle crosses the edge
    bg=np.zeros((1,40,3));bg[...,0]=1000.
    bg[0,5:10]=poses[0,5:10]  # exact collision only in five predicted nodes
    inside=lambda x: np.abs(np.asarray(x).reshape(-1,2)[:,1])<=2.
    metric,frames=evaluate_plan(poses,reference,bg,np.tile([8.,2.6],(4,1)),origins,inside,np.array([[0.,0.],[1000.,0.]]))
    assert len(frames)==40 and frames[-1]['future_step']==40
    assert metric['cfr_pct']==12.5 and metric['background_cfr_pct']==12.5 and metric['intertruck_cfr_pct']==0.
    assert metric['rdfr_pct']==0. and metric['footprint_rdfr_pct']==100.
    assert metric['ade_m']==pytest.approx(.6) and metric['fde_m']==pytest.approx(.6)
    assert metric['mean_longitudinal_progress_speed_mps']==pytest.approx(24.)
    assert frames[5]['collision']==1 and frames[-1]['collision']==0
    assert frames[0]['rms_lateral_jerk_mps3'] is None


def test_internal_collision_without_background_overlap():
    origins=np.array([[130.,0.,0.],[115.,0.,0.],[100.,0.,0.]])
    poses=np.repeat(origins[:,None,:],40,axis=1);poses[...,0]+=np.arange(1,41)*2.4
    poses[1,20]=poses[0,20]
    inside=lambda x: np.ones(len(np.asarray(x).reshape(-1,2)),bool)
    metric,frames=evaluate_plan(poses,poses,np.empty((0,40,3)),np.tile([8.,2.6],(3,1)),origins,inside,np.array([[0.,0.],[1000.,0.]]))
    assert metric['intertruck_cfr_pct']==2.5 and metric['background_cfr_pct']==0.
    assert frames[20]['internal_collision']==1


def _road(lines,links=None):
    # lines: list of (x,y,heading) tensors on the local reference grid
    p=max(len(x[0]) for x in lines);l=len(lines)
    g=torch.zeros(1,l,p,9);mask=torch.zeros(1,l,p,dtype=torch.bool);meta=torch.zeros(1,l,7)
    for i,(x,y,h) in enumerate(lines):
        n=len(x);g[0,i,:n,0]=x;g[0,i,:n,1]=y;g[0,i,:n,6]=h;g[0,i,:n,7]=4.
        s=torch.cat((torch.zeros(1),torch.hypot(x[1:]-x[:-1],y[1:]-y[:-1]).cumsum(0)))
        g[0,i,:n,8]=s;mask[0,i,:n]=True;meta[0,i,1]=meta[0,i,4]=s[-1]
    return dict(road_lane_geometry=g,road_lane_point_mask=mask,road_lane_mask=torch.ones(1,l,dtype=torch.bool),
        road_lane_connections=torch.zeros(1,l,l,dtype=torch.bool) if links is None else torch.tensor(links,dtype=torch.bool)[None],
        road_lane_meta=meta)


def _actors(position,velocity,yaw=0.):
    a=torch.zeros(1,len(position),11);a[0,:,:2]=torch.tensor(position);a[0,:,2:4]=torch.tensor(velocity)
    a[0,:,6]=math.sin(yaw);a[0,:,7]=math.cos(yaw);a[...,8:10]=2.
    return a


def test_frenet_curved_lane_and_exact_observed_pose():
    r=260.;s=torch.linspace(0,140,141);theta=s/r
    road=_road([(r*theta.sin(),r*(1-theta.cos()),theta)])
    agents=_actors([[0.,0.]],[[24.,0.]])
    poses,dims,valid=frenet.background_frenet_poses(agents,torch.ones(1,1,dtype=torch.bool),torch.zeros(1,14),40,.1,road_features=road)
    expected=torch.tensor([r*math.sin(96/r),r*(1-math.cos(96/r))])
    assert torch.linalg.vector_norm(poses[0,0,-1,:2]-expected)<.05
    assert poses[0,0,-1,2]==pytest.approx(96/r,abs=.005)
    torch.testing.assert_close(poses[0,0,0],torch.zeros(3))
    assert valid.item() and dims.shape==(1,1,2)


def test_frenet_successor_and_rear_preview_extrapolation():
    x=torch.arange(0.,21.);s=torch.arange(20.,61.)
    road=_road([(x,torch.zeros_like(x),torch.zeros_like(x)),(s,torch.zeros_like(s),torch.zeros_like(s))],[[0,1],[0,0]])
    a=_actors([[15.,0.],[-10.,1.]],[[10.,0.],[10.,0.]])
    poses,_,valid=frenet.background_frenet_poses(a,torch.ones(1,2,dtype=torch.bool),torch.zeros(1,14),40,.1,road_features=road)
    torch.testing.assert_close(poses[0,0,-1,:2],torch.tensor([55.,0.]),atol=1e-4,rtol=0)
    torch.testing.assert_close(poses[0,1,-1,:2],torch.tensor([30.,1.]),atol=1e-4,rtol=0)
    assert valid.all()


def test_frenet_does_not_select_adjacent_lane_or_drop_controlled_mask():
    x=torch.arange(0.,21.);s=torch.arange(0.,61.)
    road=_road([(x,torch.zeros_like(x),torch.zeros_like(x)),(s,torch.ones_like(s)*4,torch.zeros_like(s))],[[0,1],[1,0]])
    a=_actors([[15.,0.],[0.,4.]],[[10.,0.],[10.,0.]])
    a[0,1,10]=1.
    poses,_,valid=frenet.background_frenet_poses(a,torch.ones(1,2,dtype=torch.bool),torch.zeros(1,14),40,.1,road_features=road)
    torch.testing.assert_close(poses[0,0,-1,:2],torch.tensor([55.,0.]),atol=1e-4,rtol=0)
    assert valid.tolist()==[[True,False]]


def test_closed_only_never_substitutes_planning_columns():
    summary=summarize_comparison(_rows(),methods=METHODS,scenarios=SCENARIOS,primary_case=CASES[1],payload_cases=CASES)
    old=summary['overall'][METHODS[0]].copy()
    attach_expert_deviation(summary,load_expert_deviation_distribution({},METHODS))
    new=summary['overall'][METHODS[0]]
    for key in ('ade_m','cfr_pct','rdfr_pct','mean_speed_mps','travel_distance_m','mean_total_latency_ms'):
        assert new[key] is None
    assert 'p95_latency_ms' not in new
    assert new['total_fuel_l']==old['total_fuel_l'] and new['csvfr_pct']==old['csvfr_pct']
    assert new['closed_loop_cfr_pct']==old['cfr_pct']


def test_trace_planner_uses_projected_pose_and_resets_intent():
    class Runtime:
        def __init__(self):
            self.model=SimpleNamespace(anchor_manager=SimpleNamespace(last_latency_ms=1.))
            self._control_delegate=SimpleNamespace(reset=lambda: setattr(self,'reset_called',True))
            self.last_latency_ms=42.
            self.device=SimpleNamespace(type='cpu')
        def infer(self,features,**kwargs):
            assert self.reset_called and kwargs['jtp_inputs']=={'ready':True}
            assert set(features)=={'koopman_control_hist_si'}
            out=np.zeros((3,41,3));out[:,:,0]=np.arange(41)
            return {'pose':out,'trajectory_dense_nominal':np.full((3,40,2),999.),'jtp_latency_ms':0.}
    r=Runtime();orig=np.array([[10.,0.,0.],[0.,10.,math.pi/2],[0.,0.,0.]])
    poses,lat=predict(r,'trace_k2_fuel',{'koopman_control_hist_si':np.zeros((3,4,2))},orig,np.tile([8.,2.6],(3,1)),SimpleNamespace(time=.4),[],0)
    assert lat>=0. and poses[0,-1,0]==50.
    np.testing.assert_allclose(poses[1,-1,:2],[0.,50.],atol=1e-6)
    timed_poses,total,timing=predict(r,'trace_k2_fuel',{'koopman_control_hist_si':np.zeros((3,4,2))},orig,np.tile([8.,2.6],(3,1)),SimpleNamespace(time=.4),[],0,return_timing=True)
    np.testing.assert_allclose(timed_poses,poses)
    assert timing['planning_latency_without_jtp_ms']==total
    assert timing['jtp_latency_ms']==0.

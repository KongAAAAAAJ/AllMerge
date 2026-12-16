"""Diagnostic mechanics tests, without external simulation dependencies."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from .run_four_scenario_probe import check_plan, rectangle, footprint_points, jsonable, capture, TIME
from .analyze_planning_results import summarize


def test_plan_contract():
    p=dict(xy=np.zeros((40,2)),heading=np.zeros(40),speed_mps=np.ones(40),
           accel_mps2=np.zeros(40),time_s=TIME,path_u=TIME)
    check_plan(p)
    p['time_s']=TIME[::-1]
    try:check_plan(p)
    except ValueError:pass
    else:raise AssertionError('invalid time not rejected')


def test_footprint_and_clearance():
    a=rectangle(np.array([0.,0.]),0,4,2)
    b=rectangle(np.array([5.,0.]),0,4,2)
    assert abs(a.distance(b)-1)<1e-9
    assert a.intersects(rectangle(np.array([3.,0.]),0,4,2))
    assert footprint_points(np.zeros(2),0,4,2).shape==(15,2)


def test_stage_capture_and_json():
    stages=[SimpleNamespace(plan=lambda: {'test':np.array([1.,2.])}) for _ in range(3)]
    runtime=SimpleNamespace(planner=SimpleNamespace(path_planner=stages[0],speed_dp=stages[1],speed_qp=stages[2]))
    captured=capture(runtime)
    for stage in stages:stage.plan()
    assert all(len(v)==1 and v[0][1]>=0 for v in captured.values())
    assert jsonable(np.array([1.,np.inf]))==[1.,None]


def test_summary_does_not_pass_empty_or_failed():
    assert not summarize([],[],[])['stage_a_quality_and_timing_ok']
    assert not summarize([],[{'error':'failure'}],[])['stage_a_quality_and_timing_ok']


# Stage A V2 regression checks.
class StraightTestLane:
    length=200.
    width=4.
    def local_coordinates(self,p): return float(p[0]),float(p[1])
    def position(self,s,l): return np.array([s,l])
    def heading_at(self,s): return 0.
    def width_at(self,s): return self.width


def test_signed_st_corridor_selects_both_passage_sides():
    from ..obstacle import st_corridor
    t=np.array([0.,1.,2.]); d=np.array([0.,10.,20.])
    rear=dict(time_s=t[1:],lower_s=np.array([-3.,1.]),upper_s=np.array([4.,7.]),source='background')
    front=dict(time_s=t[1:],lower_s=np.array([15.,25.]),upper_s=np.array([22.,32.]),source='background')
    lo,hi=st_corridor([rear,front],t,t,d,50.)
    assert np.allclose(lo,[0,4,7]) and np.allclose(hi,[50,15,25])


def test_st_activation_windows_do_not_bridge_lateral_gaps():
    from ..obstacle import ObstacleState,build_st_boundaries
    t=np.arange(3.)
    obs=ObstacleState(np.array([20.,0.]),np.zeros(2),0.,5.,2.,trajectory_time=t,
                      trajectory_xy=np.array([[20.,0.],[20.,10.],[20.,0.]]),trajectory_heading=np.zeros(3))
    p=np.linspace(0.,100.,101)
    bands=build_st_boundaries(lane=StraightTestLane(),path_s=p,path_l=np.zeros_like(p),path_u=p,
                              ego_length=8.,ego_width=2.6,obstacles=[obs],times=t)
    assert len(bands)==2 and [b['time_s'][0] for b in bands]==[0.,2.]


def test_dp_reports_initial_overlap_as_infeasible():
    import pytest
    from ..speed_dp import ApolloDpSpeedPlanner
    from ..obstacle import ObstacleState
    lane=StraightTestLane(); p=np.arange(101.)
    ego=SimpleNamespace(speed=20.,LENGTH=8.,WIDTH=2.6,measured_acceleration=np.zeros(2))
    obs=ObstacleState(np.zeros(2),np.zeros(2),0.,8.,2.6)
    with pytest.raises(RuntimeError,match='DP ST infeasible'):
        ApolloDpSpeedPlanner().plan(env=None,ego=ego,lane=lane,path=dict(path_s=p,path_l=p*0,path_u=p),obstacles=[obs])


def test_pid_replans_speed_and_position_when_lead_brakes():
    from ..planner import ApolloEMPlanner
    t=np.arange(41)*.1; s=20*t
    ego=SimpleNamespace(LENGTH=8.,WIDTH=2.6)
    qp=dict(time_s=t,s_m=s,speed_mps=t*0+20,accel_mps2=t*0)
    p=np.linspace(0.,100.,101); path=dict(path_s=p,path_l=p*0,path_u=p)
    lead=dict(xy=np.column_stack((15+20*t-t*t,t*0)),speed=20-2*t,length=8.,width=2.6)
    sf,v,a,limited,gap=ApolloEMPlanner()._coordinate_speed(ego,StraightTestLane(),path,qp,lead)
    assert limited>0 and gap>=5. and np.all(a[1:]<=1e-8)
    assert np.all(a>=-4.-1e-8) and np.allclose(np.diff(v)/.1,a[1:])
    assert np.allclose(np.diff(sf)/.1,(v[:-1]+v[1:])/2) and sf[-1]<s[-1]


def test_qp_reports_solver_failure_to_planner(monkeypatch):
    import pytest
    from .. import speed_qp
    from ..errors import SpeedPlanningError
    class FailedSolver:
        def setup(self,**kwargs): pass
        def solve(self): return SimpleNamespace(x=None,info=SimpleNamespace(status='primal infeasible'))
    monkeypatch.setattr(speed_qp.osqp,'OSQP',FailedSolver)
    with pytest.raises(SpeedPlanningError,match='QP failed'):
        speed_qp.ApolloSplineQpSpeedPlanner()._solve_osqp(np.eye(2),np.zeros(2),np.eye(2),np.zeros(2),np.ones(2))


def test_dp_and_qp_can_pass_on_front_side_of_rear_st_band():
    from ..obstacle import ObstacleState, st_corridor
    from ..speed_dp import ApolloDpSpeedPlanner
    from ..speed_qp import ApolloSplineQpSpeedPlanner
    lane=StraightTestLane(); p=np.arange(151.)
    ego=SimpleNamespace(speed=20.,LENGTH=8.,WIDTH=2.6,measured_acceleration=np.zeros(2))
    rear=ObstacleState(np.array([-20.,0.]),np.array([24.,0.]),0.,8.,2.6)
    dp=ApolloDpSpeedPlanner().plan(env=None,ego=ego,lane=lane,path=dict(path_s=p,path_l=p*0,path_u=p),obstacles=[rear])
    qp=ApolloSplineQpSpeedPlanner().plan(dp_speed=dp,path_length=p[-1],initial_speed=20.,initial_accel=0.,boundaries=dp['st_boundaries'])
    lo,hi=st_corridor(dp['st_boundaries'],qp['time_s'],dp['time_s'],dp['s_m'],p[-1])
    assert lo[-1]>80. and np.all(qp['s_m']>=lo-.05) and np.all(qp['s_m']<=hi+.05)

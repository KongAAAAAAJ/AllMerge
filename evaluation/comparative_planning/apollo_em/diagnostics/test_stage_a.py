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
    assert not summarize([],['failure'],[])['stage_a_quality_and_timing_ok']

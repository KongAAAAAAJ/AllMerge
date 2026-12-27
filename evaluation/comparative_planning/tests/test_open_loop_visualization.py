import numpy as np
from evaluation.comparative_planning.open_loop_visualization import rank, vehicle_events


def test_safety_precedes_ade_and_fallback_requires_strict_win():
    paths = np.zeros((4,40,2))
    events = np.zeros((4,40,3), bool)
    ade = np.arange(4.)
    fallback = rank(paths, ade, events)
    assert fallback[0] == 0
    assert rank(paths, ade[::-1], events) is None
    events[1,5,:] = True
    one = rank(paths, ade[::-1], events)
    assert one[:2] == (1,1) and one > fallback
    events[2,8,1] = True
    assert rank(paths, ade[::-1], events) > one
    events[0,0,2] = True
    assert rank(paths, ade, events) is None


def test_vehicle_events_are_synchronized_and_method_specific():
    from highway_env.road.road import RoadNetwork
    network = RoadNetwork.straight_road_network(lanes=2, length=200)
    plans = np.zeros((4,3,40,3))
    plans[...,0] = np.array([80,50,20])[:,None]
    future = np.zeros((40,4,3))
    future[:,3,0] = 130
    plans[1,0,4,0] = 130
    plans[2,1,7,0] = 20
    plans[3,2,8,1] = 20
    flags = vehicle_events(plans, future, np.tile([8,2], (4,1)), network)
    assert np.argwhere(flags).tolist() == [
        [1,0,4,0], [2,1,7,1], [2,2,7,1], [3,2,8,2]]

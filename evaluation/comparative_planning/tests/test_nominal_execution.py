import numpy as np
import pytest


@pytest.mark.parametrize('jtp', [False, True])
def test_trace_executes_selected_controls_without_switching_controller(jtp):
    from highway_env.road.road import Road, RoadNetwork
    from highway_env.vehicle.controller import FOLLOWVehicle
    road = Road(network=RoadNetwork.straight_road_network(lanes=3, length=500))
    vehicle = FOLLOWVehicle(road, [50, 4], speed=15)
    road.vehicles = [vehicle]
    vehicle.latest_diffusion_control_sequence = np.tile([.7, .01], (40, 1))
    vehicle.act(lateral_action='IDLE', lane_index=vehicle.lane_index, planner={
        'state': True, 'type': 'Polynomial', 'Diffusion': {
            'jtp_control_execution_enabled': jtp,
            'nominal_control_execution_enabled': not jtp,
        },
    })
    assert vehicle.action['acceleration'] == pytest.approx(.7)
    assert vehicle.action['steering'] == pytest.approx(.01)
    assert vehicle.latest_control_source == (
        'Diffusion-Joint-Trajectory-Projection-Control' if jtp else 'Diffusion-Nominal-Control')

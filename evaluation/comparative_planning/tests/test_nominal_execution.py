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


def test_trace_publishes_final_projected_world_plan_to_shared_tracker():
    from types import SimpleNamespace
    from highway_env.envs.common.action import MultiAgentAction
    from highway_env.vehicle.trajectory_tracking import track_world_trajectory

    vehicle = SimpleNamespace(position=np.array([10., 20.]), heading=np.pi / 2,
        trajectory_steering_control=lambda position, heading: .12,
        speed_control=lambda speed: speed - 10.)
    cfg = {'enabled': True, 'trace_execution_mode': 'pure_pursuit',
           'lookahead_distance_m': 12., 'speed_preview_s': .2}
    env = SimpleNamespace(controlled_vehicles=[vehicle], config={'Planner': {'TrajectoryTracking': cfg}})
    time_s = np.arange(1, 41) * .1
    dense = np.stack([12 * time_s, np.zeros(40)], axis=-1)[None]
    controls = np.tile([.5, .01], (1, 40, 1))
    output = {'trajectory': dense[:, 4::5], 'trajectory_dense': dense,
              'trajectory_dense_velocity': np.tile([12., 0.], (1, 40, 1)),
              'trajectory_dense_time_s': time_s, 'control': controls,
              'control_nominal': controls + .2, 'jtp_status': 'converged_feasible'}
    MultiAgentAction._publish_diffusion_runtime_trajectories(SimpleNamespace(env=env), output, {})
    plan = vehicle.latest_comparative_trajectory_plan
    np.testing.assert_allclose(plan['xy'][0], [10., 21.2], atol=1e-5)
    np.testing.assert_allclose(plan['speed_mps'], 12.)
    np.testing.assert_allclose(plan['accel_mps2'], .5)
    action, path, _ = track_world_trajectory(vehicle, plan, cfg)
    assert path['source'] == 'Diffusion-Pure-Pursuit'
    assert action == pytest.approx({'acceleration': 2., 'steering': .12})
    np.testing.assert_allclose(vehicle.latest_diffusion_control_sequence, controls[0])

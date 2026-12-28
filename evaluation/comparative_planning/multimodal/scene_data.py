"""Portable, time-aligned CSV views of one TRACE prediction and its traffic."""
import json
import math
import numpy as np

from .metrics import network
from .runner import save_json, write_csv

STATE = ('vx_mps', 'vy_mps', 'yaw_rate_rad_s', 'roll_rad', 'roll_rate_rad_s')
TRUTH = ('x_m', 'y_m', 'yaw_rad', 'speed_mps', 'vx_mps', 'vy_mps',
         'acceleration_0', 'acceleration_1', 'yaw_rate_rad_s')


def lane_samples(encoded):
    for (start, end, index), lane in network(encoded).lanes_dict().items():
        # The source lane parameter is not arc length for a sine lane.
        count = max(1, math.ceil(lane.length/.5))
        while True:
            grid = np.linspace(0., lane.length, count+1)
            widths = np.array([lane.width_at(s) for s in grid])
            points = np.array([[lane.position(s, offset*w) for offset in (0., .5, -.5)]
                               for s, w in zip(grid, widths)])
            if np.max(np.linalg.norm(np.diff(points, axis=0), axis=-1)) <= .50000001:
                break
            count *= 2
        for i, (s, width, (center, left, right)) in enumerate(zip(grid, widths, points)):
            yaw = lane.heading_at(s)
            yield dict(from_node=start, to_node=end, lane_index=index, point=i, s_m=s,
                       center_x_m=center[0], center_y_m=center[1], left_x_m=left[0], left_y_m=left[1],
                       right_x_m=right[0], right_y_m=right[1], yaw_rad=yaw, yaw_deg=math.degrees(yaw),
                       width_m=width, line_type_0=lane.line_types[0], line_type_1=lane.line_types[1])


def actor(i):
    return f'truck_{i+1}' if i < 3 else f'traffic_{i-2:02d}'


def pose(i, t, xyz, source):
    x, y, yaw = map(float, xyz)
    return dict(actor_id=actor(i), actor_index=i, source=source, step=t, time_s=t/10,
                x_m=x, y_m=y, yaw_rad=yaw, yaw_deg=math.degrees(yaw))


def truck_track(data, i, mode=None):
    if mode is None:
        poses = data['selected_final_pose'][i]
        states, controls, ltr = (data['selected_final_'+key][i] for key in ('states', 'controls', 'ltr'))
        source = 'trace_final'
    else:
        poses = data['candidate_poses_world'][i, mode]
        states, controls, ltr = (data['candidate_'+key][i, mode] for key in ('states', 'controls', 'ltr'))
        source = 'trace_nominal'
    for t, xyz in enumerate(poses):
        r = pose(i, t, xyz, source)
        r.update(zip(STATE, map(float, states[t])))
        r.update(ltr=float(ltr[t]), selected_mode=int(data['selected_mode'][i]),
                 acceleration_mps2=float(controls[t, 0]) if t < 40 else None,
                 steering_rad=float(controls[t, 1]) if t < 40 else None)
        if mode is not None:
            r.update(mode_index=mode, valid=bool(data['mode_valid_mask'][i, mode]),
                     task_feasible=bool(data['task_feasible'][i, mode]))
        yield r


def write_tables(folder, data, truth, focus):
    save_json(folder/'road_network.json', json.loads(str(data['road_geometry'])))
    write_csv(folder/'lane_geometry.csv', lane_samples(str(data['road_geometry'])))
    write_csv(folder/'reference_path.csv', (dict(point=i, x_m=x, y_m=y)
                                           for i, (x, y) in enumerate(data['reference_xy'])))
    vehicles, background = [], []
    for i, (length, width) in enumerate(data['vehicle_dimensions']):
        r = pose(i, 0, truth[0, i, :3], 'observed')
        r.update(zip(TRUTH[3:], truth[0, i, 3:]))
        r.update(role='platoon' if i < 3 else 'traffic', focus=i == focus, length_m=length, width_m=width,
                 payload_kg=data['payload_kg'][i] if i < 3 else None, road_mu=data['road_mu'][i] if i < 3 else None)
        vehicles.append(r)
        if i >= 3:
            for t, state in enumerate(truth[:, i]):
                r = pose(i, t, state[:3], 'recorded_background')
                r.update(zip(TRUTH[3:], state[3:]))
                background.append(r)
    write_csv(folder/'vehicles.csv', vehicles)
    write_csv(folder/'background_trajectories.csv', background)
    write_csv(folder/'candidate_trajectories.csv',
              (row for i in range(3) for mode in range(10) for row in truck_track(data, i, mode)))
    selected = [row for i in range(3) for row in truck_track(data, i)]
    write_csv(folder/'selected_trajectories.csv', selected)
    replay = []
    for r in sorted(selected+background, key=lambda s: (s['step'], s['actor_index'])):
        common = {k: r[k] for k in ('step', 'time_s', 'actor_id', 'actor_index', 'source', 'x_m', 'y_m',
                                     'yaw_rad', 'yaw_deg', 'vx_mps', 'vy_mps', 'yaw_rate_rad_s')}
        common['speed_mps'] = r.get('speed_mps', math.hypot(r['vx_mps'], r['vy_mps']))
        replay.append(common)
    write_csv(folder/'replay_trajectories.csv', replay)
    return vehicles

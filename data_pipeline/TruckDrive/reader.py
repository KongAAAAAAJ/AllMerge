"""Read the released TruckDrive layout; synchronize using pose sync keys."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Frame:
    sync: int
    time: float
    pose_index: int
    objects: list


@dataclass
class Scene:
    name: str
    sync: np.ndarray
    times: np.ndarray
    xyz: np.ndarray
    rpy: np.ndarray
    boxes: list
    lanes: list
    calibration: dict


def transform_tree(path):
    raw = json.loads(path.read_text(encoding='utf-8'))
    transforms = {}
    for value in raw.values():
        tf = value['transform']
        mat = np.eye(4)
        mat[:3, :3] = Rotation.from_quat([tf['rotation'][k] for k in 'xyzw']).as_matrix()
        mat[:3, 3] = [tf['translation'][k] for k in 'xyz']
        transforms[(value['header']['frame_id'], value['child_frame_id'])] = mat
    # Read the actual extrinsic chain. Annotation velodyne2global is authoritative
    # for map alignment; the static chain does not identify the rear axle.
    transforms[('vehicle', 'velodyne')] = transforms[('vehicle', 'cab')] @ transforms[('cab', 'velodyne')]
    return transforms


def read_scene(path):
    path = Path(path)
    poses = np.loadtxt(path/'poses/gt_trajectory.txt', skiprows=2, ndmin=2)
    sync = poses[:, 0].astype(np.int64)
    times = poses[:, 1]
    if poses.shape[1] != 9 or len(set(sync)) != len(sync) or not np.all(np.diff(times)>0):
        raise ValueError(f'{path.name}: invalid pose timeline')
    by_sync = {int(v): i for i,v in enumerate(sync)}
    def frames(folder):
        out = []
        for file in (path/'annotations'/folder).glob('*.json'):
            key, stamp = map(int, file.stem.split('_'))
            out.append(Frame(key, stamp*1e-9, by_sync[key], json.loads(file.read_text(encoding='utf-8'))))
        out.sort(key=lambda f:f.pose_index)
        if not out or len({f.sync for f in out}) != len(out):
            raise ValueError(f'{path.name}: missing or duplicate {folder} frames')
        return out
    return Scene(path.name, sync, times, poses[:,2:5],
                 Rotation.from_quat(poses[:,5:9]).as_euler('xyz'), frames('bounding_boxes'),
                 frames('lane_lines'), transform_tree(path/'calibrations/calib_tf_tree_full.json'))

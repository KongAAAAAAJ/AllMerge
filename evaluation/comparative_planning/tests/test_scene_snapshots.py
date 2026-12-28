import numpy as np
import pytest

from evaluation.comparative_planning.video import make_platoon_viewer, EGO_COLOR
from evaluation.comparative_planning.tests.test_video import scene


def test_native_video_history_and_future(scene, monkeypatch):
    from evaluation.comparative_planning import video
    monkeypatch.setattr(video, 'check_video_dependencies', lambda: pytest.fail('Viewer must not load encoder'))
    scene.time = 0.0
    viewer = scene.viewer = make_platoon_viewer(scene)
    assert viewer.future().shape == (0, 2)
    plan = np.zeros((3, 40, 2))
    plan[0, :, 0] = np.linspace(101, 180, 40)
    plan[0, :, 1] = 4
    plan[1:] = 10000  # Other vehicles' future plans must never enter the view.
    scene.latest_comparative_trajectory_world = plan
    viewer.plan_time = 0
    for step in range(1, 11):
        scene.time = step / 10
        for vehicle in scene.road.vehicles:
            vehicle.position[0] += 1
        viewer.record_state()
    np.testing.assert_array_equal(viewer.future(), plan[0, 10:])
    frame = scene.render()
    scene.enable_auto_render = False
    assert tuple(frame[0, 0]) == (255, 255, 255)
    assert len(viewer.history) == 11
    assert all(isinstance(pose[0], np.ndarray) for poses in viewer.history for pose in poses)
    assert viewer.sim_surface.scaling > 1
    # The far end of the actual plan is paler than its near end.
    near, far = viewer.future()[2], viewer.future()[-3]
    x1, y1 = viewer.sim_surface.pos2pix(*near)
    x2, y2 = viewer.sim_surface.pos2pix(*far)
    assert np.linalg.norm(frame[y2, x2].astype(float) - 255) < np.linalg.norm(frame[y1, x1].astype(float) - 255)
    assert viewer.color(scene.controlled_vehicles[0]) == EGO_COLOR

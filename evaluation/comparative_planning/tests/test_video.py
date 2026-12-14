from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from evaluation.comparative_planning.video import EpisodeVideo, vehicle_corners


@pytest.fixture
def scene(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    from highway_env.envs.common.abstract import AbstractEnv
    from highway_env.road.road import Road, RoadNetwork
    from highway_env.vehicle.kinematics import Vehicle
    network = RoadNetwork.straight_road_network(lanes=3, length=500)
    road = Road(network=network)
    vehicles = [Vehicle(road, [100 - 35 * i, 4], heading=0, speed=10) for i in range(3)]
    road.vehicles = list(vehicles)
    config = AbstractEnv.default_config()
    config.update(offscreen_rendering=True, screen_width=1280, screen_height=720,
                  real_time_rendering=False)
    env = SimpleNamespace(config=config, road=road, controlled_vehicles=vehicles,
                          vehicle=vehicles[0], viewer=None, render_mode='rgb_array',
                          observation_type=None, enable_auto_render=False)
    env.render = lambda: AbstractEnv.render(env)
    yield env
    if env.viewer is not None:
        env.viewer.close()


@pytest.mark.parametrize('steps', [2, 4, 12, 50])
def test_encoded_video_includes_initial_and_terminal_frames(scene, tmp_path, steps):
    import imageio.v2 as imageio
    recorder = EpisodeVideo(scene, tmp_path / 'seed_000.mp4')
    recorder.capture()
    for _ in range(steps):
        for vehicle in scene.controlled_vehicles:
            vehicle.position[0] += 1
        recorder.capture()
        assert not scene.enable_auto_render
    metadata = recorder.finish()
    recorder.abort()  # Successful output survives cleanup.
    assert metadata['video_frame_count'] == steps + 1
    assert not recorder.temporary_path.exists()
    with imageio.get_reader(metadata['video_path']) as reader:
        assert reader.count_frames() == steps + 1
        assert reader.get_meta_data()['fps'] == 10
        frame = reader.get_data(0)
        assert frame.shape == (720, 1280, 3)
        assert frame.max() > 150 and frame.min() < 80
        assert np.count_nonzero(np.ptp(frame.astype(int), axis=2) > 30) > 100


@pytest.mark.parametrize('heading', [0, np.pi / 3, np.pi / 2])
def test_camera_contains_full_vehicle_footprints(scene, tmp_path, heading):
    for index, vehicle in enumerate(scene.controlled_vehicles):
        vehicle.heading = heading
        vehicle.position = np.array([200 * index, 160 * index], dtype=float)
    recorder = EpisodeVideo(scene, tmp_path / 'camera.mp4')
    try:
        recorder.capture()
        surface = scene.viewer.sim_surface
        for vehicle in scene.controlled_vehicles:
            for corner in vehicle_corners(vehicle):
                x, y = surface.pos2pix(*corner)
                assert 0 < x < 1280 and 0 < y < 720
    finally:
        recorder.abort()
    assert not recorder.path.exists()
    assert not recorder.temporary_path.exists()


def test_encoder_failure_cleans_partial_video(scene, tmp_path):
    recorder = EpisodeVideo(scene, tmp_path / 'failure.mp4')
    recorder.capture()
    original_close = recorder.writer.close
    def failing_close():
        original_close()
        raise RuntimeError('encoder failed')
    recorder.writer.close = failing_close
    with pytest.raises(RuntimeError, match='encoder failed'):
        recorder.finish()
    assert not recorder.path.exists()
    assert not recorder.temporary_path.exists()


def test_render_failure_disables_automatic_render_and_cleans(scene, tmp_path):
    recorder = EpisodeVideo(scene, tmp_path / 'failure.mp4')
    recorder.capture()
    def failed_render():
        scene.enable_auto_render = True
        raise RuntimeError('render failed')
    scene.render = failed_render
    try:
        with pytest.raises(RuntimeError, match='render failed'):
            recorder.capture()
        assert not scene.enable_auto_render
    finally:
        recorder.abort()
    assert not recorder.path.exists()
    assert not recorder.temporary_path.exists()


@pytest.mark.parametrize('curved', [False, True])
def test_rendering_preserves_kinematic_rollout(scene, tmp_path, curved):
    from highway_env.vehicle.kinematics import Vehicle
    if curved:
        from highway_env.road.lane import CircularLane
        from highway_env.road.road import RoadNetwork
        network = RoadNetwork()
        lane = CircularLane([0, 0], 100, 0, np.pi, clockwise=True)
        network.add_lane('a', 'b', lane)
        scene.road.network = network
        for index, vehicle in enumerate(scene.controlled_vehicles):
            vehicle.position = lane.position(20 + 30 * index, 0)
            vehicle.heading = lane.heading_at(20 + 30 * index)
    baseline = [Vehicle(scene.road, v.position.copy(), heading=v.heading, speed=v.speed)
                for v in scene.controlled_vehicles]
    recorder = EpisodeVideo(scene, tmp_path / 'rollout.mp4')
    try:
        recorder.capture()
        for step in range(12):
            for recorded, plain in zip(scene.controlled_vehicles, baseline):
                for vehicle in (recorded, plain):
                    vehicle.act({'steering': 0.02 if curved else 0, 'acceleration': 0.1})
                    vehicle.step(0.1)
            recorder.capture()
            for recorded, plain in zip(scene.controlled_vehicles, baseline):
                np.testing.assert_array_equal(recorded.position, plain.position)
                assert recorded.heading == plain.heading
                assert recorded.speed == plain.speed
        recorder.finish()
    finally:
        recorder.abort()


def test_cli_rejects_aggregate_recording_before_loading_models(monkeypatch):
    from evaluation.comparative_planning import runner
    load = Mock()
    monkeypatch.setattr(runner, 'load_evaluation_config', load)
    with pytest.raises(SystemExit) as exc:
        runner.main(['--aggregate-only', '--save-video'])
    assert exc.value.code == 2
    load.assert_not_called()


@pytest.mark.parametrize('enabled', [False, True])
def test_worker_receives_flag_and_optional_dependencies(monkeypatch, enabled):
    from evaluation.comparative_planning import runner, video
    check, worker = Mock(), Mock()
    monkeypatch.setattr(video, 'check_video_dependencies', check)
    monkeypatch.setattr(runner, '_episode_worker', worker)
    monkeypatch.setattr(runner.os, 'chdir', lambda path: None)
    runner.main(['--_worker'] + (['--save-video'] if enabled else []))
    assert worker.call_args.kwargs['save_video'] is enabled
    assert check.call_count == int(enabled)


def test_worker_scene_capture_does_not_require_video_dependencies(monkeypatch):
    from evaluation.comparative_planning import runner, video
    worker = Mock()
    monkeypatch.setattr(video, 'check_video_dependencies', lambda: pytest.fail('PNG must not load encoder'))
    monkeypatch.setattr(runner, '_episode_worker', worker)
    monkeypatch.setattr(runner.os, 'chdir', lambda path: None)
    runner.main(['--_worker', '--_save-scene'])
    assert worker.call_args.kwargs['save_scene'] is True
    assert worker.call_args.kwargs['save_video'] is False

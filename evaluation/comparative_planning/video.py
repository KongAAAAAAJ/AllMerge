"""Optional native highway video capture, outside planner timing."""
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, FPS = 1280, 720, 10


def check_video_dependencies():
    """Resolve the encoder before starting expensive simulator workers."""
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg
        imageio_ffmpeg.get_ffmpeg_version()
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError('Video recording requires pip install -e ".[video]" and a working FFmpeg encoder') from exc
    return imageio


def vehicle_corners(vehicle):
    half = np.array([float(vehicle.LENGTH), float(vehicle.WIDTH)]) / 2
    corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * half
    c, s = np.cos(vehicle.heading), np.sin(vehicle.heading)
    return corners @ np.array([[c, s], [-s, c]]) + vehicle.position


def make_platoon_viewer(env):
    from highway_env.envs.common.graphics import EnvViewer

    class PlatoonViewer(EnvViewer):
        def window_position(self):
            corners = np.concatenate([vehicle_corners(v) for v in self.env.controlled_vehicles])
            low, high = corners.min(axis=0), corners.max(axis=0)
            extent = high - low + 40.0
            self.sim_surface.scaling = min(5.5, WIDTH / extent[0], HEIGHT / extent[1])
            self.sim_surface.centering_position = [0.5, 0.5]
            return (low + high) / 2

    viewer = PlatoonViewer(env)
    # SDL's dummy driver can draw offscreen surfaces; the default viewer disables it.
    viewer.enabled = True
    return viewer


class EpisodeVideo:
    def __init__(self, env, path):
        self.env = env
        self.path = Path(path)
        self.temporary_path = self.path.with_suffix('.partial.mp4')
        self.frame_count = 0
        self.writer = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        imageio = check_video_dependencies()
        try:
            env.viewer = make_platoon_viewer(env)
            self.writer = imageio.get_writer(
                str(self.temporary_path), format='FFMPEG', mode='I', fps=FPS,
                codec='libx264', pixelformat='yuv420p', macro_block_size=16,
            )
        except Exception:
            self.abort()
            raise

    def capture(self):
        try:
            frame = self.env.render()
            if frame is None or frame.shape != (HEIGHT, WIDTH, 3):
                raise RuntimeError(f'Invalid video frame shape: {getattr(frame, "shape", None)}')
            self.writer.append_data(frame)
            self.frame_count += 1
        finally:
            # AbstractEnv.render enables automatic step-internal rendering.
            self.env.enable_auto_render = False

    def finish(self):
        writer, self.writer = self.writer, None
        try:
            writer.close()
            if not self.frame_count or not self.temporary_path.is_file() or not self.temporary_path.stat().st_size:
                raise RuntimeError('Video encoder produced no video')
            import imageio_ffmpeg
            encoded_frames, _ = imageio_ffmpeg.count_frames_and_secs(str(self.temporary_path))
            if encoded_frames != self.frame_count:
                raise RuntimeError(f'Video encoder wrote {encoded_frames} of {self.frame_count} frames')
            self.temporary_path.replace(self.path)
        except Exception:
            self.abort()
            raise
        return {'video_path': str(self.path.resolve()), 'video_fps': FPS,
                'video_frame_count': self.frame_count}

    def abort(self):
        try:
            if self.writer is not None:
                writer, self.writer = self.writer, None
                writer.close()
        finally:
            self.temporary_path.unlink(missing_ok=True)


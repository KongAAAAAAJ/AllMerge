"""Optional native highway video capture, outside planner timing."""
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, FPS = 1280, 720, 10
EGO_COLOR, PLATOON_COLOR, BACKGROUND_COLOR = (0, 114, 178), (213, 94, 0), (145, 145, 145)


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
    import pygame
    from highway_env.envs.common.graphics import EnvViewer
    from highway_env.road.graphics import RoadGraphics
    from highway_env.vehicle.graphics import VehicleGraphics

    class PlatoonViewer(EnvViewer):
        def __init__(self, env):
            super().__init__(env)
            self.history = []
            self.plan_time = None
            self.sim_surface.GREY = (255, 255, 255)
            self.sim_surface.WHITE = (155, 155, 155)
            self.record_state()

        def record_state(self):
            self.history.append([
                (v.position.copy(), v.heading, v.LENGTH, v.WIDTH, self.color(v),
                 any(v is controlled for controlled in self.env.controlled_vehicles))
                for v in self.env.road.vehicles
            ])

        def color(self, vehicle):
            if vehicle.crashed:
                return (200, 45, 45)
            if vehicle is self.env.controlled_vehicles[0]:
                return EGO_COLOR
            if any(vehicle is v for v in self.env.controlled_vehicles):
                return PLATOON_COLOR
            return BACKGROUND_COLOR

        def future(self):
            if self.plan_time is None:
                return np.empty((0, 2))
            elapsed = int(round((self.env.time - self.plan_time) * FPS))
            return self.env.latest_comparative_trajectory_world[0, elapsed:]

        def window_position(self):
            corners = [vehicle_corners(v) for v in self.env.controlled_vehicles]
            corners += [np.asarray([pose[0] for pose in step if pose[5]])
                        for step in self.history]
            corners.append(self.future())
            corners = np.concatenate(corners)
            low, high = corners.min(axis=0), corners.max(axis=0)
            extent = high - low + 20.0
            self.sim_surface.scaling = min(5.5, WIDTH / extent[0], HEIGHT / extent[1])
            self.sim_surface.centering_position = [0.5, 0.5]
            return (low + high) / 2

        def display(self):
            surface = self.sim_surface
            surface.move_display_window_to(self.window_position())
            RoadGraphics.display(self.env.road, surface)
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            for index in range(0, len(self.history) - 1, 2):
                alpha = int(15 + 55 * index / len(self.history))
                for position, heading, length, width, color, _ in self.history[index]:
                    c, s = np.cos(heading), np.sin(heading)
                    shape = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * [length / 2, width / 2]
                    points = shape @ np.array([[c, s], [-s, c]]) + position
                    pygame.draw.polygon(overlay, (*color, alpha), [surface.pos2pix(*p) for p in points])
            surface.blit(overlay, (0, 0))
            overlay.fill((0, 0, 0, 0))
            future = self.future()
            for index in range(len(future) - 1):
                fraction = index / max(len(future) - 2, 1)
                color = tuple(int(c + (255 - c) * 0.55 * fraction) for c in EGO_COLOR)
                alpha = int(255 * (0.65 - 0.55 * fraction))
                pygame.draw.line(overlay, (*color, alpha), surface.pos2pix(*future[index]),
                                 surface.pos2pix(*future[index + 1]), 6)
            surface.blit(overlay, (0, 0))
            RoadGraphics.display_road_objects(self.env.road, surface, offscreen=True)
            font = pygame.font.SysFont('Arial', 34)
            for vehicle in self.env.road.vehicles:
                original_color = getattr(vehicle, 'color', None)
                vehicle.color = self.color(vehicle)
                try:
                    VehicleGraphics.display(vehicle, surface, offscreen=True)
                finally:
                    vehicle.color = original_color
                if vehicle is self.env.controlled_vehicles[0] or vehicle.crashed:
                    x, y = surface.pos2pix(*vehicle.position)
                    label = 'Collision' if vehicle.crashed else 'Ego'
                    surface.blit(font.render(label, True, self.color(vehicle)), (x + 8, y - 28))
            pixels = surface.pix(20)
            _, bottom = self.crop_bounds()
            pygame.draw.line(surface, (60, 60, 60), (30, bottom - 12), (30 + pixels, bottom - 12), 3)
            surface.blit(font.render('20 m', True, (60, 60, 60)), (30, bottom - 40))

        def crop_bounds(self):
            points = [vehicle_corners(v) for v in self.env.controlled_vehicles]
            points += [np.array([pose[0] for pose in step if pose[5]]) for step in self.history]
            points.append(self.future())
            ys = [self.sim_surface.pos2pix(*p)[1] for p in np.concatenate(points)]
            return max(0, min(ys) - 70), min(HEIGHT, max(ys) + 90)

        def scene_image(self, frame):
            top, bottom = self.crop_bounds()
            return frame[top:bottom]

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
            if env.viewer is None:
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


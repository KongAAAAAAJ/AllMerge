import unittest

import numpy as np

from evaluation.comparative_planning.runner import _footprint_on_drivable_road, _target_points_world


class StraightLane:
    length = 100.0

    def width_at(self, longitudinal):
        return 4.0

    def local_coordinates(self, point):
        return float(point[0]), float(point[1])


class RoadNetwork:
    def lanes_dict(self):
        return {("a", "b", 0): StraightLane()}


class Road:
    network = RoadNetwork()


class Environment:
    road = Road()


class Vehicle:
    position = np.asarray([50.0, 0.0])
    heading = 0.0


class ComparativeGeometryTests(unittest.TestCase):
    def test_target_point_is_transformed_from_ego_to_world(self):
        origins = np.asarray([[10.0, 20.0], [0.0, 0.0]])
        headings = np.asarray([np.pi / 2.0, 0.0])
        features = {"target_point": np.asarray([[5.0, 0.0], [0.0, 3.0]])}
        world = _target_points_world(features, origins, headings)
        np.testing.assert_allclose(world, [[10.0, 25.0], [0.0, 3.0]], atol=1e-7)

    def test_road_departure_uses_jtp_truck_footprint_circles(self):
        config = {"geometry": {"footprint": {
            "circle_offsets_m": [-3.0, -1.5, 0.0, 1.5, 3.0],
            "circle_radius_m": 1.45,
        }}}
        vehicle = Vehicle()
        self.assertTrue(_footprint_on_drivable_road(Environment(), vehicle, config))
        vehicle.position = np.asarray([50.0, 0.7])
        self.assertFalse(_footprint_on_drivable_road(Environment(), vehicle, config))


if __name__ == "__main__":
    unittest.main()

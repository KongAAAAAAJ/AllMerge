import unittest

import numpy as np

from evaluation.comparative_planning.runner import _footprint_on_drivable_road, _target_points_world, _seeded_one_shot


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
    LENGTH = 8.0
    WIDTH = 2.6


class ComparativeGeometryTests(unittest.TestCase):
    def test_target_point_is_transformed_from_ego_to_world(self):
        origins = np.asarray([[10.0, 20.0], [0.0, 0.0]])
        headings = np.asarray([np.pi / 2.0, 0.0])
        features = {"target_point": np.asarray([[5.0, 0.0], [0.0, 3.0]])}
        world = _target_points_world(features, origins, headings)
        np.testing.assert_allclose(world, [[10.0, 25.0], [0.0, 3.0]], atol=1e-7)

    def test_road_departure_uses_configured_rectangular_footprint(self):
        vehicle = Vehicle()
        self.assertTrue(_footprint_on_drivable_road(Environment(), vehicle))
        vehicle.position = np.asarray([50.0, 0.69])
        self.assertTrue(_footprint_on_drivable_road(Environment(), vehicle))
        vehicle.position = np.asarray([50.0, 0.71])
        self.assertFalse(_footprint_on_drivable_road(Environment(), vehicle))
        vehicle.position = np.asarray([3.9, 0.0])
        self.assertFalse(_footprint_on_drivable_road(Environment(), vehicle))

    def test_compare_sets_truck_dimensions_and_collision_diagonal_before_attachment(self):
        class Scene:
            def _create_controlled_platoon(self):
                self.controlled_vehicles = [Vehicle() for _ in range(3)]
                for vehicle in self.controlled_vehicles:
                    vehicle.LENGTH, vehicle.WIDTH, vehicle.diagonal = 5.0, 2.0, np.hypot(5.0, 2.0)
        env = _seeded_one_shot(Scene, 0)()
        env._create_controlled_platoon()
        for vehicle in env.controlled_vehicles:
            self.assertEqual((vehicle.LENGTH, vehicle.WIDTH, vehicle.WHEELBASE), (8.0, 2.6, 5.5))
            self.assertAlmostEqual(vehicle.diagonal, np.hypot(8.0, 2.6))


if __name__ == "__main__":
    unittest.main()

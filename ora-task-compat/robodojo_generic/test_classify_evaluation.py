"""Host-only checks for conservative geometry, including ambiguous and partial placements."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from classify_evaluation import Basket, BASKETS, Surface, inspect, inspect_item


def ring(width, depth, z):
    return np.asarray([[-width, -depth, z], [width, -depth, z],
                       [width, depth, z], [-width, depth, z]], dtype=float)


def belt(a, b):
    triangles = []
    for i in range(4):
        j = (i + 1) % 4
        triangles.extend([[a[i], a[j], b[j]], [a[i], b[j], b[i]]])
    return triangles


def box(width, depth, low, high):
    a, b = ring(width, depth, low), ring(width, depth, high)
    return np.array(belt(a, b) + [[a[0], a[1], a[2]], [a[0], a[2], a[3]],
                                  [b[0], b[1], b[2]], [b[0], b[2], b[3]]])


def placement(x, y, z):
    return Rotation.identity(), np.array([x, y, z], dtype=float)


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bottom, rim = ring(50, 30, 0), ring(50, 30, 20)
        inner_floor, inner_rim = ring(45, 25, 2), ring(45, 25, 20)
        tri = belt(bottom, rim) + belt(rim, inner_rim) + belt(inner_rim, inner_floor)
        tri += [[inner_floor[0], inner_floor[1], inner_floor[2]],
                [inner_floor[0], inner_floor[2], inner_floor[3]]]
        cls.basket = Basket(np.array(tri))
        cls.item = Surface(box(5, 2, 0, 5))

    def compare(self, x, y, z):
        return inspect_item(self.item, placement(x, y, z), self.basket, placement(0, 0, 0))

    def test_supported_item_and_air_gap(self):
        self.assertEqual(self.compare(0, 0, 2)['status'], 'consistent')
        self.assertEqual(self.compare(0, 0, 8)['status'], 'uncertain')
        self.assertEqual(self.compare(0, 0, 23)['reason'], 'wholly_above_rim')

    def test_lip_level_and_partial_external_overlap_are_ambiguous(self):
        self.assertEqual(self.compare(0, 0, 20.01)['status'], 'uncertain')
        self.assertEqual(self.compare(50, 0, 2)['status'], 'uncertain')
        self.assertEqual(self.compare(58, 0, 2)['reason'], 'wholly_outside_horizontal_outline')

    def test_tall_object_can_protrude_vertically(self):
        tall = Surface(box(5, 2, 0, 38))
        row = inspect_item(tall, placement(0, 0, 2), self.basket, placement(0, 0, 0))
        self.assertEqual(row['status'], 'consistent')
        self.assertEqual(row['highest_above_rim_mm'], 20)

    def test_overhanging_handle_above_the_lip(self):
        # Foot on the inner floor, upright body, handle extends 18 mm beyond the
        # outer wall at an elevation above the lip. It never cuts through a wall.
        body = box(8, 5, 0, 25)
        handle = box(34, 1.5, 23, 25) + np.array([34, 0, 0])
        item = Surface(np.concatenate([body, handle]))
        row = inspect_item(item, placement(0, 0, 2), self.basket, placement(0, 0, 0))
        self.assertEqual(row['status'], 'consistent')
        self.assertLess(row['cavity_footprint_fraction'], 1)

    def test_unknown_stacked_or_floating_above_another_item(self):
        status = self.compare(0, 0, 10)
        self.assertEqual(status['status'], 'uncertain')
        self.assertGreater(status['nearest_basket_shell_mm'], 1.5)

    def test_matching_and_mixed_categories(self):
        baskets = dict.fromkeys(BASKETS, self.basket)
        groups = [['cat0_0'], ['cat1_0'], ['cat2_0']]
        items = {group[0]: self.item for group in groups}
        poses = {b: placement(i*180, 0, 0) for i,b in enumerate(BASKETS)}
        for i, group in enumerate(groups):
            poses[group[0]] = placement((2-i)*180, 0, 2)
        report = inspect(baskets, items, groups, poses)
        self.assertEqual(report['category_basket_assignment'], list(reversed(BASKETS)))
        self.assertEqual(report['classification'], 'consistent')
        poses['cat2_0'] = poses['cat1_0']
        self.assertEqual(inspect(baskets, items, groups, poses)['classification'], 'inconsistent')


if __name__ == '__main__':
    unittest.main()

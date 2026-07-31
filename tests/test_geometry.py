import math
import unittest

from puzzle.geometry import (
    polygon_area,
    polygons_overlap,
    rigid_registration,
    solve_unknown_rectangle,
    transform_points,
)


CONFIG = {
    "min_pieces": 1,
    "max_pieces": 4,
    "target_long_min_mm": 90.0,
    "target_long_max_mm": 120.0,
    "target_short_min_mm": 50.0,
    "target_short_max_mm": 90.0,
    "edge_length_tolerance": 0.20,
    "partial_edge_ratio_max": 6.0,
    "perfect_fill_gap": 0.07,
    "perfect_score": 0.45,
    "overlap_shrink": 0.98,
    "branch_limit": 80,
    "max_nodes": 30000,
    "timeout_seconds": 8.0,
    "max_solutions": 16,
    "max_score": 0.7,
    "max_fill_gap": 0.08,
    "texture_weight": 0.4,
}


def move(points, angle, x, y):
    return transform_points(points, angle, x, y)


class GeometryTests(unittest.TestCase):
    def assert_tiles_rectangle(self, pieces):
        poses = [
            (0.7, 12, 8),
            (-1.1, 145, 22),
            (1.8, 48, 105),
            (-2.2, 175, 118),
        ]
        moved = [
            {"points_mm": move(piece, angle, x, y)}
            for piece, (angle, x, y) in zip(pieces, poses)
        ]
        plan = solve_unknown_rectangle(moved, (105.0, 220.0), CONFIG)
        self.assertIsNotNone(plan)
        self.assertEqual(len(plan["pieces"]), len(pieces))
        self.assertLess(plan["fill_gap"], 0.08)
        self.assertAlmostEqual(plan["long_side_mm"], 100.0, delta=1.0)
        self.assertAlmostEqual(plan["short_side_mm"], 60.0, delta=1.0)

    def test_polygon_area(self):
        self.assertAlmostEqual(
            abs(polygon_area([(0, 0), (100, 0), (100, 60), (0, 60)])),
            6000.0,
        )

    def test_rigid_registration_has_no_scale(self):
        source = [(0, 0), (30, 0), (30, 20), (0, 20)]
        target = move(source, math.radians(37), 55, 80)
        result = rigid_registration(source, target)
        self.assertIsNotNone(result)
        self.assertLess(result["error"], 0.01)
        self.assertAlmostEqual(result["angle_degrees"], 37.0, delta=0.2)

    def test_rigid_registration_accepts_opposite_winding(self):
        source = [(0, 0), (28, 0), (35, 9), (11, 24), (0, 15)]
        target = move(list(reversed(source)), math.radians(37), 55, 80)
        result = rigid_registration(source, target)
        self.assertIsNotNone(result)
        self.assertLess(result["error"], 0.01)
        self.assertAlmostEqual(result["angle_degrees"], 37.0, delta=0.2)

    def test_overlap_detection_allows_only_shared_seams(self):
        left = [(0, 0), (50, 0), (50, 60), (0, 60)]
        right = [(50, 0), (100, 0), (100, 60), (50, 60)]
        overlapping = [(40, 0), (90, 0), (90, 60), (40, 60)]
        self.assertFalse(polygons_overlap(left, right, 0.98))
        self.assertTrue(polygons_overlap(left, overlapping, 0.98))
        self.assertTrue(polygons_overlap(left, left, 0.98))

    def test_single_rectangle(self):
        piece = [(0, 0), (100, 0), (100, 60), (0, 60)]
        plan = solve_unknown_rectangle(
            [{"points_mm": move(piece, 0.7, 32, 21)}],
            (105.0, 220.0),
            CONFIG,
        )
        self.assertIsNotNone(plan)
        self.assertEqual(len(plan["steps"]) if "steps" in plan else len(plan["pieces"]), 1)
        self.assertLess(plan["score"], 0.2)

    def test_target_rotation_applies_to_geometry_and_texture(self):
        piece = [(0, 0), (100, 0), (100, 60), (0, 60)]
        rotated_config = dict(CONFIG)
        rotated_config["target_rotation_degrees"] = 90.0

        for use_texture in (False, True):
            with self.subTest(use_texture=use_texture):
                plan = solve_unknown_rectangle(
                    [
                        {
                            "points_mm": move(piece, 0.7, 32, 21),
                            "edge_descriptors": [],
                        }
                    ],
                    (220.0, 105.0),
                    rotated_config,
                    use_texture=use_texture,
                )
                self.assertIsNotNone(plan)
                points = [
                    point
                    for planned_piece in plan["pieces"]
                    for point in planned_piece["target_points_mm"]
                ]
                min_x = min(point[0] for point in points)
                max_x = max(point[0] for point in points)
                min_y = min(point[1] for point in points)
                max_y = max(point[1] for point in points)
                self.assertAlmostEqual(max_x - min_x, 60.0, delta=0.2)
                self.assertAlmostEqual(max_y - min_y, 100.0, delta=0.2)
                self.assertAlmostEqual((min_x + max_x) * 0.5, 220.0, delta=0.1)
                self.assertAlmostEqual((min_y + max_y) * 0.5, 105.0, delta=0.1)

    def test_two_piece_rectangle(self):
        self.assert_tiles_rectangle(
            [
                [(0, 0), (40, 0), (40, 60), (0, 60)],
                [(40, 0), (100, 0), (100, 60), (40, 60)],
            ]
        )

    def test_three_piece_rectangle(self):
        self.assert_tiles_rectangle(
            [
                [(0, 0), (25, 0), (25, 60), (0, 60)],
                [(25, 0), (60, 0), (60, 60), (25, 60)],
                [(60, 0), (100, 0), (100, 60), (60, 60)],
            ]
        )

    def test_four_piece_rectangle(self):
        pieces = [
            [(0, 0), (30, 0), (30, 30), (0, 30)],
            [(30, 0), (100, 0), (100, 30), (30, 30)],
            [(0, 30), (55, 30), (55, 60), (0, 60)],
            [(55, 30), (100, 30), (100, 60), (55, 60)],
        ]
        self.assert_tiles_rectangle(pieces)

    def test_segmented_long_seam_rectangle(self):
        pieces = [
            [(0, 0), (0, 60), (100, 0)],
            [(30, 60), (30, 42), (0, 60)],
            [(30, 60), (70, 60), (70, 18), (30, 42)],
            [(70, 60), (100, 60), (100, 0), (70, 18)],
        ]
        self.assert_tiles_rectangle(pieces)

    def test_invalid_piece_count(self):
        self.assertIsNone(
            solve_unknown_rectangle([], (105.0, 220.0), CONFIG)
        )
        rectangle = [(0, 0), (100, 0), (100, 60), (0, 60)]
        self.assertIsNone(
            solve_unknown_rectangle(
                [{"points_mm": rectangle}] * 5,
                (105.0, 220.0),
                CONFIG,
            )
        )

    def test_out_of_range_single_rectangles_are_rejected(self):
        for rectangle in (
            [(0, 0), (50, 0), (50, 50), (0, 50)],
            [(0, 0), (130, 0), (130, 90), (0, 90)],
        ):
            self.assertIsNone(
                solve_unknown_rectangle(
                    [{"points_mm": rectangle}],
                    (105.0, 220.0),
                    CONFIG,
                )
            )


if __name__ == "__main__":
    unittest.main()

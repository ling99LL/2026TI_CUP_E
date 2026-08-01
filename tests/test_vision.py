import itertools
import pathlib
import unittest

import cv2
import numpy as np
import yaml

from puzzle.geometry import interior_pick_point, polygon_area, polygon_centroid
from puzzle.vision import VisionPipeline


class PaperOrientationTests(unittest.TestCase):
    def make_pipeline(self, orientation):
        pipeline = VisionPipeline.__new__(VisionPipeline)
        pipeline.vision_config = {
            "paper_black_max": 120,
            "paper_min_area_ratio": 0.15,
            "paper_max_area_ratio": 0.96,
            "paper_aspect_tolerance": 0.20,
            "paper_min_rectangularity": 0.80,
            "paper_orientation_min_axis_ratio": 1.08,
            "paper_open_kernel": 3,
            "paper_close_kernel": 5,
            "paper_close_iterations": 1,
            "paper_lock_enabled": True,
            "paper_lock_stable_frames": 3,
            "paper_lock_corner_tolerance_px": 3.0,
            "piece_white_min": 155,
            "piece_paper_inner_margin_px": 5,
            "piece_open_kernel": 3,
            "piece_open_iterations": 1,
            "piece_close_kernel": 0,
            "piece_close_iterations": 0,
            "piece_min_area_ratio": 0.0025,
            "piece_max_area_ratio": 0.20,
            "piece_max_area_ratio_fixed": 0.08,
            "polygon_epsilon_ratio": 0.018,
            "min_vertices": 3,
            "max_vertices": 8,
            "pick_workspace_margin_mm": 0.5,
        }
        pipeline.paper_config = {
            "short_mm": 210.0,
            "long_mm": 297.0,
            "orientation": orientation,
        }
        pipeline.fixed_config = {"expected_pieces": 4}
        pipeline.motion_config = {
            "paper_long_mm": 297.0,
            "home_x": 23.5,
            "home_y": 60.0,
            "x_max": 179.0,
            "y_max": 297.0,
        }
        return pipeline

    @staticmethod
    def make_frame(width, height):
        frame = np.full((540, 960, 3), 235, dtype=np.uint8)
        center_x = frame.shape[1] // 2
        center_y = frame.shape[0] // 2
        x0 = center_x - width // 2
        y0 = center_y - height // 2
        cv2.rectangle(
            frame,
            (x0, y0),
            (x0 + width, y0 + height),
            (20, 20, 20),
            -1,
        )
        return frame

    def test_portrait_configuration_accepts_only_vertical_a4(self):
        pipeline = self.make_pipeline("portrait")
        portrait = self.make_frame(280, 396)
        landscape = self.make_frame(396, 280)
        self.assertIsNotNone(pipeline._detect_paper(portrait))
        self.assertIsNone(pipeline._detect_paper(landscape))

    def test_landscape_configuration_accepts_only_horizontal_a4(self):
        pipeline = self.make_pipeline("landscape")
        portrait = self.make_frame(280, 396)
        landscape = self.make_frame(396, 280)
        self.assertIsNone(pipeline._detect_paper(portrait))
        self.assertIsNotNone(pipeline._detect_paper(landscape))

    def test_landscape_left_source_projects_left_of_target(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.paper_config.update(
            {
                "source_region": "left",
                "split_fraction": 0.5,
                "inner_margin_fraction": 0.025,
            }
        )
        paper = pipeline._detect_paper(self.make_frame(396, 280))
        regions = pipeline._regions(paper)
        source_center_x = sum(point[0] for point in regions["source_px"]) / 4.0
        target_center_x = sum(point[0] for point in regions["goal_px"]) / 4.0
        self.assertEqual(regions["split_axis"], "x")
        self.assertLess(source_center_x, target_center_x)
        self.assertGreater(regions["goal_center_mm"][0], 148.5)

    def test_pick_point_is_constrained_to_machine_workspace(self):
        pipeline = self.make_pipeline("landscape")
        paper = {
            "width_mm": 297.0,
            "height_mm": 210.0,
            "mm_to_pixel": np.eye(3, dtype=np.float32),
        }
        frame_shape = (210, 297, 3)
        contour = np.asarray(
            [[[50, 12]], [[80, 12]], [[80, 30]], [[50, 30]]],
            dtype=np.int32,
        )
        allowed = pipeline._pick_workspace_mask(frame_shape, paper)
        pick, clearance = interior_pick_point(contour, frame_shape, allowed)

        self.assertIsNotNone(pick)
        self.assertGreaterEqual(pick[1], 24)
        self.assertLessEqual(pick[1], 178)
        self.assertLessEqual(pick[0], 236)
        self.assertGreater(clearance, 0.0)
        self.assertGreaterEqual(cv2.pointPolygonTest(contour, pick, False), 0.0)

    def test_fully_unreachable_piece_has_no_pick_point(self):
        pipeline = self.make_pipeline("landscape")
        paper = {
            "width_mm": 297.0,
            "height_mm": 210.0,
            "mm_to_pixel": np.eye(3, dtype=np.float32),
        }
        frame_shape = (210, 297, 3)
        contour = np.asarray(
            [[[50, 5]], [[80, 5]], [[80, 20]], [[50, 20]]],
            dtype=np.int32,
        )
        allowed = pipeline._pick_workspace_mask(frame_shape, paper)
        pick, clearance = interior_pick_point(contour, frame_shape, allowed)

        self.assertIsNone(pick)
        self.assertEqual(clearance, 0.0)

    def test_source_region_can_expand_to_paper_and_split_edges(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.paper_config.update(
            {
                "source_region": "left",
                "split_fraction": 0.5,
                "inner_margin_fraction": 0.025,
                "source_outer_margin_mm": 2.0,
                "source_split_margin_mm": 1.5,
                "goal_split_margin_mm": 1.5,
                "goal_margin_mm": 12.0,
            }
        )
        paper = pipeline._detect_paper(self.make_frame(396, 280))
        regions = pipeline._regions(paper)
        self.assertAlmostEqual(regions["source_mm"][0][0], 2.0)
        self.assertAlmostEqual(regions["source_mm"][1][0], 147.0)
        self.assertAlmostEqual(regions["goal_mm"][0][0], 150.0)
        self.assertAlmostEqual(regions["source_mm"][0][1], 2.0)
        self.assertAlmostEqual(regions["source_mm"][2][1], 208.0)
        self.assertAlmostEqual(regions["goal_center_mm"][0], 219.7875)
        self.assertAlmostEqual(regions["goal_center_mm"][1], 105.0)
        self.assertEqual(
            regions["goal_safe_mm"],
            [
                (162.0, 17.25),
                (277.575, 17.25),
                (277.575, 192.75),
                (162.0, 192.75),
            ],
        )

    def test_project_configuration_defaults_to_left_source(self):
        config_path = pathlib.Path(__file__).resolve().parents[1] / "config.yaml"
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        self.assertEqual(config["paper"]["source_region"], "left")
        self.assertEqual(config["vision"]["paper_color_mode"], "black")
        self.assertEqual(config["vision"]["paper_black_max"], 105)
        self.assertEqual(
            config["vision"]["paper_lock_min_color_coverage"],
            0.62,
        )
        self.assertEqual(config["vision"]["paper_min_color_coverage"], 0.7)
        self.assertEqual(
            config["vision"]["piece_segmentation_mode"],
            "non_paper_color",
        )

    def test_manual_quad_order_is_independent_of_click_order(self):
        pipeline = self.make_pipeline("landscape")
        expected = np.asarray(
            [(282, 130), (678, 130), (678, 410), (282, 410)],
            dtype=np.float32,
        )
        for permutation in itertools.permutations(expected.tolist()):
            ordered = pipeline.order_paper_quad(permutation)
            self.assertIsNotNone(ordered)
            self.assertTrue(np.allclose(ordered, expected))

    def test_manual_quad_requires_live_black_a4(self):
        pipeline = self.make_pipeline("landscape")
        frame = self.make_frame(396, 280)
        quad = np.asarray(
            [(282, 130), (678, 130), (678, 410), (282, 410)],
            dtype=np.float32,
        )
        valid, _, metrics = pipeline.validate_manual_paper_quad(frame, quad)
        self.assertTrue(valid)
        self.assertGreater(metrics["color_coverage"], 0.95)

        white = np.full_like(frame, 235)
        valid, message, _ = pipeline.validate_manual_paper_quad(white, quad)
        self.assertFalse(valid)
        self.assertIn("黑色覆盖率", message)

        outside = quad.copy()
        outside[0][0] = -1.0
        valid, message, _ = pipeline.validate_manual_paper_quad(frame, outside)
        self.assertFalse(valid)
        self.assertIn("超出", message)

    def test_blue_paper_supports_white_and_black_piece_masks(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.vision_config.update(
            {
                "paper_color_mode": "blue",
                "paper_blue_h_min": 80,
                "paper_blue_h_max": 115,
                "paper_blue_s_min": 50,
                "paper_blue_v_min": 60,
                "paper_lock_min_color_coverage": 0.55,
                "paper_min_color_coverage": 0.62,
                "piece_segmentation_mode": "non_paper_color",
                "piece_reject_boundary_components": True,
                "piece_boundary_reject_width_px": 2,
            }
        )
        pipeline.paper_config.update(
            {
                "source_region": "left",
                "split_fraction": 0.5,
                "inner_margin_fraction": 0.025,
            }
        )
        frame = np.full((540, 960, 3), 225, dtype=np.uint8)
        cv2.rectangle(frame, (282, 130), (678, 410), (190, 150, 90), -1)
        blue_cast_white = cv2.cvtColor(
            np.asarray([[[100, 42, 225]]], dtype=np.uint8),
            cv2.COLOR_HSV2BGR,
        )[0][0]
        cv2.rectangle(
            frame,
            (320, 175),
            (370, 225),
            tuple(int(value) for value in blue_cast_white),
            -1,
        )
        cv2.rectangle(frame, (400, 285), (450, 335), (15, 15, 15), -1)

        paper = pipeline._detect_paper(frame)
        self.assertIsNotNone(paper)
        regions = pipeline._regions(paper)
        mask = pipeline._piece_mask(frame, paper, regions)
        self.assertEqual(int(mask[200, 345]), 255)
        self.assertEqual(int(mask[310, 425]), 255)
        self.assertEqual(int(mask[250, 385]), 0)
        detections, _ = pipeline._detect_pieces(
            frame,
            paper,
            regions,
            "fixed",
        )
        self.assertEqual(len(detections), 2)

        valid, _, metrics = pipeline.validate_manual_paper_quad(
            frame,
            paper["quad"],
        )
        self.assertTrue(valid)
        self.assertGreater(metrics["color_coverage"], 0.85)
        no_blue = np.full_like(frame, 225)
        valid, message, _ = pipeline.validate_manual_paper_quad(
            no_blue,
            paper["quad"],
        )
        self.assertFalse(valid)
        self.assertIn("蓝色覆盖率", message)

        for brightness in (0.45, 1.30):
            adjusted = np.clip(
                frame.astype(np.float32) * brightness,
                0,
                255,
            ).astype(np.uint8)
            adjusted_detections, _ = pipeline._detect_pieces(
                adjusted,
                paper,
                regions,
                "fixed",
            )
            self.assertEqual(len(adjusted_detections), 2)
            self.assertGreater(
                pipeline._paper_color_coverage(adjusted, paper["quad"]),
                0.85,
            )

    def test_target_safety_accepts_supported_rotated_rectangles(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.paper_config.update(
            {
                "source_region": "left",
                "split_fraction": 0.5,
                "inner_margin_fraction": 0.025,
                "source_outer_margin_mm": 2.0,
                "source_split_margin_mm": 1.5,
                "goal_split_margin_mm": 1.5,
                "goal_margin_mm": 12.0,
            }
        )
        paper = {
            "width_mm": 297.0,
            "height_mm": 210.0,
            "mm_to_pixel": np.eye(3, dtype=np.float32),
        }
        regions = pipeline._regions(paper)
        center_x, center_y = regions["goal_center_mm"]
        for width, height in ((60.0, 100.0), (90.0, 120.0)):
            points = [
                (center_x - width / 2.0, center_y - height / 2.0),
                (center_x + width / 2.0, center_y - height / 2.0),
                (center_x + width / 2.0, center_y + height / 2.0),
                (center_x - width / 2.0, center_y + height / 2.0),
            ]
            plan = {
                "pieces": [{"piece_id": 1, "target_points_mm": points}],
                "steps": [
                    {
                        "order": 1,
                        "piece_id": 1,
                        "target_mm": [center_x, center_y],
                    }
                ],
            }
            valid, message, bounds = pipeline._validate_target_layout(
                plan,
                paper,
                regions,
            )
            self.assertTrue(valid, message)
            self.assertEqual(bounds, [162.0, 17.25, 277.575, 192.75])

    def test_target_safety_rejects_outline_and_pick_violations(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.paper_config.update(
            {
                "source_region": "left",
                "split_fraction": 0.5,
                "inner_margin_fraction": 0.025,
                "source_outer_margin_mm": 2.0,
                "source_split_margin_mm": 1.5,
                "goal_split_margin_mm": 1.5,
                "goal_margin_mm": 12.0,
            }
        )
        paper = {
            "width_mm": 297.0,
            "height_mm": 210.0,
            "mm_to_pixel": np.eye(3, dtype=np.float32),
        }
        regions = pipeline._regions(paper)
        points = [(180, 70), (230, 70), (230, 140), (180, 140)]
        plan = {
            "pieces": [{"piece_id": 1, "target_points_mm": points}],
            "steps": [{"order": 1, "piece_id": 1, "target_mm": [205, 105]}],
        }
        valid, _, _ = pipeline._validate_target_layout(plan, paper, regions)
        self.assertTrue(valid)

        plan["pieces"][0]["target_points_mm"][0] = (161.99, 70)
        valid, message, _ = pipeline._validate_target_layout(plan, paper, regions)
        self.assertFalse(valid)
        self.assertIn("目标轮廓", message)

        plan["pieces"][0]["target_points_mm"] = [
            (180, 70),
            (230, 70),
            (230, 140),
            (180, 140),
        ]
        plan["steps"][0]["target_mm"] = [170, 105]
        valid, message, _ = pipeline._validate_target_layout(plan, paper, regions)
        self.assertFalse(valid)
        self.assertIn("目标碎片轮廓", message)

        plan["steps"][0]["target_mm"] = [float("nan"), 105]
        valid, message, _ = pipeline._validate_target_layout(plan, paper, regions)
        self.assertFalse(valid)
        self.assertIn("坐标无效", message)

    def test_locked_paper_ignores_attached_external_black_object(self):
        pipeline = self.make_pipeline("landscape")
        frame = self.make_frame(396, 280)
        paper = None
        for _ in range(3):
            paper = pipeline._detect_paper(frame)
        self.assertIsNotNone(paper)
        original_quad = paper["quad"].copy()

        cluttered = frame.copy()
        cv2.rectangle(
            cluttered,
            (678, 258),
            (820, 278),
            (20, 20, 20),
            -1,
        )
        tracked = pipeline._detect_paper(cluttered)
        self.assertIsNotNone(tracked)
        self.assertLess(
            float(np.max(np.abs(tracked["quad"] - original_quad))),
            0.01,
        )

    def test_k230_style_gray_mask_detects_four_white_pieces(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.paper_config.update(
            {
                "source_region": "left",
                "split_fraction": 0.5,
                "inner_margin_fraction": 0.025,
            }
        )
        frame = np.full((540, 960, 3), 225, dtype=np.uint8)
        cv2.rectangle(frame, (180, 60), (780, 480), (45, 60, 70), -1)
        pieces = [
            [(220, 100), (400, 112), (285, 190)],
            [(225, 220), (295, 216), (270, 258), (235, 262)],
            [(210, 300), (418, 275), (430, 338), (235, 355)],
            [(250, 382), (432, 390), (400, 438), (305, 445)],
        ]
        for points in pieces:
            cv2.fillPoly(
                frame,
                [np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))],
                (245, 245, 245),
            )

        paper = pipeline._detect_paper(frame)
        self.assertIsNotNone(paper)
        regions = pipeline._regions(paper)
        detections, mask = pipeline._detect_pieces(
            frame,
            paper,
            regions,
            "fixed",
        )
        self.assertEqual(len(detections), 4)
        self.assertGreater(cv2.countNonZero(mask), 0)
        self.assertEqual(
            sorted(detection["vertices"] for detection in detections),
            [3, 4, 4, 4],
        )

    def test_unknown_geometry_ignores_ambiguous_box_angle(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.vision_config.update(
            {
                "stable_frames": 1,
                "stable_center_mm": 1.0,
                "stable_area_ratio": 0.065,
                "stable_pick_mm": 3.0,
                "stable_angle_degrees": 2.0,
            }
        )
        pipeline.previous_detections = [
            {
                "center_mm": (50.0 + index * 20.0, 60.0),
                "area_mm2": 1000.0,
                "pick_mm": (50.0 + index * 20.0, 60.0),
                "angle_degrees": 0.0,
                "vertices": 5,
            }
            for index in range(4)
        ]
        pipeline.stable_counter = 0
        detections = [
            {
                "center_mm": (50.2 + index * 20.0, 60.1),
                "area_mm2": 1010.0,
                "pick_mm": (50.0 + index * 20.0, 60.0),
                "angle_degrees": 21.0 if index == 0 else 0.0,
                "vertices": 5,
            }
            for index in range(4)
        ]
        self.assertTrue(
            pipeline._update_stability(detections, "geometry")
        )

        pipeline.previous_detections[0]["angle_degrees"] = 0.0
        pipeline.stable_counter = 0
        self.assertFalse(
            pipeline._update_stability(detections, "fixed")
        )

    def test_stable_frames_are_fused_before_planning(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.paper_config.update(
            {
                "source_region": "left",
                "split_fraction": 0.5,
                "inner_margin_fraction": 0.025,
            }
        )
        pipeline.verification_config = {}
        pipeline.detect_fps = 0.0
        frame = self.make_frame(396, 280)
        cv2.fillPoly(
            frame,
            [
                np.asarray(
                    [(330, 190), (450, 210), (365, 275)],
                    dtype=np.int32,
                ).reshape((-1, 1, 2))
            ],
            (245, 245, 245),
        )
        paper = pipeline._detect_paper(frame)
        regions = pipeline._regions(paper)
        detections, _ = pipeline._detect_pieces(
            frame,
            paper,
            regions,
            "geometry",
        )
        self.assertEqual(len(detections), 1)
        samples = [
            {
                "frame": frame.copy(),
                "paper": paper,
                "regions": regions,
                "detections": detections,
            }
            for _ in range(10)
        ]
        fused = pipeline.fuse_stable_results(
            samples,
            "geometry",
        )
        self.assertIsNotNone(fused)
        self.assertEqual(fused["fusion_frames"], 10)
        self.assertEqual(len(fused["detections"]), 1)

    def test_target_mask_verification_accepts_match_and_rejects_blank(self):
        pipeline = self.make_pipeline("landscape")
        pipeline.verification_config = {
            "mask_tolerance_px": 2,
            "roi_margin_px": 8,
            "min_coverage": 0.88,
            "min_precision": 0.80,
            "max_centroid_error_mm": 4.0,
        }
        paper = {
            "pixel_to_mm": np.eye(3, dtype=np.float32),
        }
        plan = {
            "steps": [
                {
                    "order": 1,
                    "target_points_px": [
                        [30, 25],
                        [80, 25],
                        [80, 65],
                        [30, 65],
                    ],
                }
            ]
        }
        expected = pipeline._expected_target_mask(
            (100, 120),
            plan,
            1,
        )
        matched = pipeline.verify_target_masks(
            [expected.copy() for _ in range(5)],
            paper,
            plan,
            1,
        )
        self.assertTrue(matched["passed"])
        self.assertGreater(matched["coverage"], 0.99)

        blank = pipeline.verify_target_masks(
            [np.zeros_like(expected) for _ in range(5)],
            paper,
            plan,
            1,
        )
        self.assertFalse(blank["passed"])


class FixedTargetGapTests(unittest.TestCase):
    @staticmethod
    def make_pipeline(gap_mm):
        config_path = pathlib.Path(__file__).resolve().parents[1] / "config.yaml"
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        pipeline = VisionPipeline.__new__(VisionPipeline)
        pipeline.fixed_config = dict(config["fixed_task"])
        pipeline.fixed_config["target_rotation_degrees"] = 0.0
        pipeline.fixed_config["target_piece_gap_mm"] = gap_mm
        pipeline.fixed_config["target_center_offset_u_mm"] = 0.0
        pipeline.fixed_config["target_center_offset_v_mm"] = 0.0
        return pipeline

    @staticmethod
    def make_detections(pipeline):
        detections = []
        for index, template in enumerate(pipeline.fixed_config["templates"]):
            points = [
                (
                    float(point[0]) + 180.0 + index * 7.0,
                    float(point[1]) + 120.0 + index * 5.0,
                )
                for point in template["vertices"]
            ]
            detections.append(
                {
                    "points_mm": points,
                    "center_mm": polygon_centroid(points),
                    "area_mm2": abs(polygon_area(points)),
                }
            )
        return detections

    def make_plan(self, gap_mm):
        pipeline = self.make_pipeline(gap_mm)
        plan = pipeline._fixed_plan(
            self.make_detections(pipeline),
            {"goal_center_mm": (220.0, 105.0)},
        )
        return pipeline, plan

    def test_one_mm_gap_preserves_shapes_and_opens_all_five_seams(self):
        _, closed = self.make_plan(0.0)
        _, opened = self.make_plan(1.0)
        self.assertIsNotNone(closed)
        self.assertIsNotNone(opened)
        self.assertEqual(opened["piece_gap_mm"], 1.0)

        closed_by_id = {piece["piece_id"]: piece for piece in closed["pieces"]}
        opened_by_id = {piece["piece_id"]: piece for piece in opened["pieces"]}
        shifts = {}
        for piece_id in (1, 2, 3, 4):
            closed_piece = closed_by_id[piece_id]
            opened_piece = opened_by_id[piece_id]
            self.assertAlmostEqual(
                abs(polygon_area(closed_piece["target_points_mm"])),
                abs(polygon_area(opened_piece["target_points_mm"])),
                places=6,
            )
            shifts[piece_id] = (
                opened_piece["target_center_mm"][0]
                - closed_piece["target_center_mm"][0],
                opened_piece["target_center_mm"][1]
                - closed_piece["target_center_mm"][1],
            )

        seam_constraints = [
            (1, 2, (8.0, 36.0)),
            (2, 3, (-12.0, 76.0)),
            (1, 4, (0.6, -0.8)),
            (2, 4, (0.6, -0.8)),
            (3, 4, (0.6, -0.8)),
        ]
        for first, second, normal in seam_constraints:
            length = (normal[0] ** 2 + normal[1] ** 2) ** 0.5
            unit = (normal[0] / length, normal[1] / length)
            relative = (
                shifts[second][0] - shifts[first][0],
                shifts[second][1] - shifts[first][1],
            )
            clearance = relative[0] * unit[0] + relative[1] * unit[1]
            self.assertAlmostEqual(clearance, 1.0, places=5)

        all_points = [
            point
            for piece in opened["pieces"]
            for point in piece["target_points_mm"]
        ]
        self.assertAlmostEqual(
            (min(point[0] for point in all_points) + max(point[0] for point in all_points))
            * 0.5,
            220.0,
            places=5,
        )
        self.assertAlmostEqual(
            (min(point[1] for point in all_points) + max(point[1] for point in all_points))
            * 0.5,
            105.0,
            places=5,
        )

    def test_invalid_fixed_gap_is_rejected(self):
        _, plan = self.make_plan(-1.0)
        self.assertIsNone(plan)


if __name__ == "__main__":
    unittest.main()

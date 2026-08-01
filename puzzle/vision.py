"""Classical-vision pipeline for the three competition task modes."""

import collections
import math
import os
import time

import cv2
import numpy as np

from .geometry import (
    best_unique_assignment,
    interior_pick_point,
    normalize_angle_degrees,
    polygon_area,
    polygon_centroid,
    rigid_registration,
    solve_unknown_rectangle,
    transform_points,
)


MODE_LABELS = {
    "fixed": "FIXED 4",
    "geometry": "GEOMETRY",
    "texture": "TEXTURE",
}


def _contour_points(contour):
    return [
        (float(point[0][0]), float(point[0][1]))
        for point in contour
    ]


def _points_contour(points, dtype=np.float32):
    return np.asarray(points, dtype=dtype).reshape((-1, 1, 2))


def _order_quad(points):
    try:
        array = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if array.shape != (4, 2) or not np.all(np.isfinite(array)):
        return None
    hull = cv2.convexHull(array.reshape((-1, 1, 2)), returnPoints=True)
    if hull is None or hull.reshape((-1, 2)).shape[0] != 4:
        return None
    hull = hull.reshape((-1, 2))
    center = np.mean(hull, axis=0)
    angles = np.arctan2(hull[:, 1] - center[1], hull[:, 0] - center[0])
    ordered = hull[np.argsort(angles)]
    start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -start, axis=0).astype(np.float32)
    signed_area = 0.5 * float(
        np.sum(
            ordered[:, 0] * np.roll(ordered[:, 1], -1)
            - ordered[:, 1] * np.roll(ordered[:, 0], -1)
        )
    )
    if signed_area < 0.0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


def _json_point(point, digits=1):
    return [round(float(point[0]), digits), round(float(point[1]), digits)]


class VisionPipeline:
    def __init__(self, config):
        self.config = config
        self.vision_config = config["vision"]
        self.paper_config = config["paper"]
        self.fixed_config = config["fixed_task"]
        self.geometry_config = config["geometry_task"]
        self.motion_config = config.get("motion", {})
        self.verification_config = config.get("verification", {})
        self.background = None
        self.background_path = self.vision_config.get("background_path")
        self.previous_detections = None
        self.stable_counter = 0
        self.last_detection_time = 0.0
        self.detect_fps = 0.0
        self.last_plan = None
        self.last_plan_mode = None
        self.last_paper = None
        self.paper_quad_samples = collections.deque(
            maxlen=max(
                1,
                int(self.vision_config.get("paper_lock_stable_frames", 5)),
            )
        )
        self.paper_locked_quad = None
        self.manual_paper_quad = None
        self.manual_paper_valid = False
        self.manual_paper_invalid_frames = 0
        self.manual_paper_color_coverage = None
        self.paper_invalid_frames = 0
        self.last_plan_error = ""
        self._load_background()

    def _load_background(self):
        path = self.background_path
        if path and os.path.isfile(path):
            background = cv2.imread(path, cv2.IMREAD_COLOR)
            if background is not None:
                self.background = background

    def capture_background(self, frame):
        if frame is None:
            return False, "camera frame unavailable"
        processed = self._prepare_frame(frame)
        path = self.background_path
        if not path:
            return False, "background path not configured"
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        temporary = path + ".tmp.jpg"
        if not cv2.imwrite(temporary, processed):
            return False, "background image write failed"
        os.replace(temporary, path)
        self.background = processed
        return True, path

    def reset_stability(self):
        self.previous_detections = None
        self.stable_counter = 0

    def _prepare_frame(self, frame):
        target_width = int(self.vision_config.get("detect_width", 960))
        if target_width <= 0 or frame.shape[1] == target_width:
            return frame.copy()
        scale = target_width / float(frame.shape[1])
        target_height = max(int(round(frame.shape[0] * scale)), 1)
        return cv2.resize(
            frame,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

    def _paper_from_quad(self, quad):
        quad = np.asarray(quad, dtype=np.float32).reshape((4, 2))
        short_mm = float(self.paper_config["short_mm"])
        long_mm = float(self.paper_config["long_mm"])
        orientation = str(
            self.paper_config.get("orientation", "portrait")
        ).lower()
        if orientation == "landscape":
            width_mm = long_mm
            height_mm = short_mm
        else:
            width_mm = short_mm
            height_mm = long_mm
        millimeter_quad = np.asarray(
            [
                [0.0, 0.0],
                [width_mm, 0.0],
                [width_mm, height_mm],
                [0.0, height_mm],
            ],
            dtype=np.float32,
        )
        pixel_to_mm = cv2.getPerspectiveTransform(quad, millimeter_quad)
        mm_to_pixel = cv2.getPerspectiveTransform(millimeter_quad, quad)
        contour = quad.astype(np.int32).reshape((-1, 1, 2))
        return {
            "area_px": abs(float(cv2.contourArea(quad))),
            "quad": quad,
            "contour": contour,
            "pixel_to_mm": pixel_to_mm,
            "mm_to_pixel": mm_to_pixel,
            "width_mm": width_mm,
            "height_mm": height_mm,
        }

    def _pick_workspace_mask(self, frame_shape, paper):
        """Return pixels whose converted board coordinates are reachable."""
        motion = getattr(self, "motion_config", {}) or {}
        paper_long = float(
            motion.get(
                "paper_long_mm",
                self.paper_config.get("long_mm", 297.0),
            )
        )
        home_x = float(motion.get("home_x", 0.0))
        home_y = float(motion.get("home_y", 0.0))
        x_max = float(motion.get("x_max", paper["height_mm"]))
        y_max = float(motion.get("y_max", paper_long))
        margin = max(
            0.0,
            float(self.vision_config.get("pick_workspace_margin_mm", 0.5)),
        )

        # vision_to_board_mm maps (U, V) to
        # (X, Y) = (V, paper_long - U).
        u_min = max(0.0, paper_long - y_max) + margin
        u_max = min(float(paper["width_mm"]), paper_long - home_y) - margin
        v_min = max(0.0, home_x) + margin
        v_max = min(float(paper["height_mm"]), x_max) - margin
        allowed = np.zeros(tuple(frame_shape[:2]), dtype=np.uint8)
        if u_min >= u_max or v_min >= v_max:
            return allowed
        polygon_mm = [
            (u_min, v_min),
            (u_max, v_min),
            (u_max, v_max),
            (u_min, v_max),
        ]
        polygon_px = np.rint(
            self._project(polygon_mm, paper["mm_to_pixel"])
        ).astype(np.int32)
        cv2.fillConvexPoly(allowed, polygon_px, 255)
        return allowed

    def _paper_color_mask(self, frame):
        """Segment the configured A4 surface color."""
        color_mode = str(
            self.vision_config.get("paper_color_mode", "black")
        ).lower()
        if color_mode == "blue":
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower = np.asarray(
                [
                    int(self.vision_config.get("paper_blue_h_min", 80)),
                    int(self.vision_config.get("paper_blue_s_min", 35)),
                    int(self.vision_config.get("paper_blue_v_min", 60)),
                ],
                dtype=np.uint8,
            )
            upper = np.asarray(
                [
                    int(self.vision_config.get("paper_blue_h_max", 115)),
                    255,
                    255,
                ],
                dtype=np.uint8,
            )
            return cv2.inRange(hsv, lower, upper)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        threshold = int(self.vision_config.get("paper_black_max", 105))
        _, color_mask = cv2.threshold(
            gray,
            threshold,
            255,
            cv2.THRESH_BINARY_INV,
        )
        return color_mask

    def _paper_color_coverage(self, frame, quad):
        color_mask = self._paper_color_mask(frame)
        mask = np.zeros(color_mask.shape, dtype=np.uint8)
        cv2.fillPoly(
            mask,
            [np.asarray(quad, dtype=np.int32).reshape((-1, 1, 2))],
            255,
        )
        margin = max(
            0,
            int(self.vision_config.get("paper_validation_margin_px", 9)),
        )
        if margin:
            kernel_size = margin * 2 + 1
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (kernel_size, kernel_size),
            )
            mask = cv2.erode(mask, kernel, iterations=1)
        mask_area = cv2.countNonZero(mask)
        if mask_area <= 0:
            return 0.0
        return float(
            cv2.countNonZero(cv2.bitwise_and(color_mask, mask))
        ) / float(mask_area)

    def _paper_dark_coverage(self, frame, quad):
        """Backward-compatible alias for older tests and configurations."""
        return self._paper_color_coverage(frame, quad)

    @staticmethod
    def order_paper_quad(points):
        """Return paper corners as top-left, top-right, bottom-right, bottom-left."""
        return _order_quad(points)

    def normalize_manual_paper_quad(self, quad, frame_width, frame_height):
        """Order and geometrically validate manual corners in detection pixels."""
        ordered = _order_quad(quad)
        if ordered is None:
            return None, "纸框角点必须是 4 个不同的有限坐标", None

        width = int(frame_width)
        height = int(frame_height)
        if width <= 0 or height <= 0:
            return None, "当前画面尺寸无效", None
        if (
            np.any(ordered[:, 0] < 0.0)
            or np.any(ordered[:, 0] > float(width - 1))
            or np.any(ordered[:, 1] < 0.0)
            or np.any(ordered[:, 1] > float(height - 1))
        ):
            return None, "纸框角点超出当前画面", None
        contour = ordered.reshape((-1, 1, 2))
        if not cv2.isContourConvex(contour):
            return None, "纸框角点未构成凸四边形", None

        frame_area = float(width * height)
        area = abs(float(cv2.contourArea(contour)))
        area_ratio = area / max(frame_area, 1.0)
        minimum_area_ratio = float(
            self.vision_config.get("paper_min_area_ratio", 0.30)
        )
        maximum_area_ratio = float(
            self.vision_config.get("paper_max_area_ratio", 0.80)
        )
        if not minimum_area_ratio <= area_ratio <= maximum_area_ratio:
            return None, "纸框面积不符合 A4 工作区范围", None

        edges = [
            float(np.linalg.norm(ordered[(index + 1) % 4] - ordered[index]))
            for index in range(4)
        ]
        if min(edges) < 20.0:
            return None, "纸框边长过小", None
        horizontal_axis = 0.5 * (edges[0] + edges[2])
        vertical_axis = 0.5 * (edges[1] + edges[3])
        observed_aspect = max(horizontal_axis, vertical_axis) / max(
            min(horizontal_axis, vertical_axis),
            1.0,
        )
        expected_aspect = float(self.paper_config["long_mm"]) / float(
            self.paper_config["short_mm"]
        )
        aspect_tolerance = float(
            self.vision_config.get("paper_aspect_tolerance", 0.18)
        )
        if abs(observed_aspect - expected_aspect) > aspect_tolerance:
            return None, "纸框长宽比不符合 A4", None

        orientation = str(
            self.paper_config.get("orientation", "portrait")
        ).lower()
        minimum_axis_ratio = float(
            self.vision_config.get("paper_orientation_min_axis_ratio", 1.12)
        )
        if (
            orientation == "landscape"
            and horizontal_axis < vertical_axis * minimum_axis_ratio
        ) or (
            orientation == "portrait"
            and vertical_axis < horizontal_axis * minimum_axis_ratio
        ):
            return None, "纸框方向与当前 A4 配置不一致", None

        paper = self._paper_from_quad(ordered)
        if (
            not np.all(np.isfinite(paper["pixel_to_mm"]))
            or not np.all(np.isfinite(paper["mm_to_pixel"]))
            or abs(float(np.linalg.det(paper["pixel_to_mm"]))) < 1.0e-12
            or abs(float(np.linalg.det(paper["mm_to_pixel"]))) < 1.0e-12
        ):
            return None, "纸框透视变换无效", None
        return ordered, "纸框几何校验通过", {
            "area_ratio": area_ratio,
            "observed_aspect": observed_aspect,
        }

    def validate_manual_paper_quad(self, frame, quad):
        """Validate a manually selected A4 quadrilateral against the live frame."""
        if frame is None:
            return False, "摄像头画面不可用", None
        frame = self._prepare_frame(frame)
        height, width = frame.shape[:2]
        ordered, message, metrics = self.normalize_manual_paper_quad(
            quad,
            width,
            height,
        )
        if ordered is None:
            return False, message, metrics

        color_coverage = self._paper_color_coverage(frame, ordered)
        minimum_color_coverage = float(
            self.vision_config.get(
                "paper_lock_min_color_coverage",
                self.vision_config.get("paper_lock_min_dark_coverage", 0.62),
            )
        )
        if color_coverage < minimum_color_coverage:
            color_name = (
                "蓝色"
                if str(self.vision_config.get("paper_color_mode", "black")).lower()
                == "blue"
                else "黑色"
            )
            return False, "所选区域{}覆盖率不足".format(color_name), {
                "area_ratio": metrics["area_ratio"],
                "color_coverage": color_coverage,
            }
        return True, "纸框校验通过", {
            "area_ratio": metrics["area_ratio"],
            "observed_aspect": metrics["observed_aspect"],
            "color_coverage": color_coverage,
        }

    def _detect_paper(self, frame):
        locked_quad = getattr(self, "paper_locked_quad", None)
        if locked_quad is not None:
            coverage = self._paper_color_coverage(frame, locked_quad)
            minimum_coverage = float(
                self.vision_config.get(
                    "paper_lock_min_color_coverage",
                    self.vision_config.get(
                        "paper_lock_min_dark_coverage",
                        0.62,
                    ),
                )
            )
            if coverage >= minimum_coverage:
                self.paper_invalid_frames = 0
                return self._paper_from_quad(locked_quad)
            self.paper_invalid_frames = (
                getattr(self, "paper_invalid_frames", 0) + 1
            )
            invalid_limit = max(
                1,
                int(
                    self.vision_config.get(
                        "paper_unlock_invalid_frames",
                        5,
                    )
                ),
            )
            if self.paper_invalid_frames < invalid_limit:
                return self._paper_from_quad(locked_quad)
            self.paper_locked_quad = None
            self.paper_invalid_frames = 0
            samples = getattr(self, "paper_quad_samples", None)
            if samples is not None:
                samples.clear()

        paper_color_mask = self._paper_color_mask(frame)

        open_size = max(
            0,
            int(self.vision_config.get("paper_open_kernel", 3)),
        )
        if open_size > 1:
            if open_size % 2 == 0:
                open_size += 1
            open_kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (open_size, open_size),
            )
            paper_color_mask = cv2.morphologyEx(
                paper_color_mask,
                cv2.MORPH_OPEN,
                open_kernel,
                iterations=1,
            )

        close_size = max(
            0,
            int(self.vision_config.get("paper_close_kernel", 5)),
        )
        close_iterations = max(
            0,
            int(self.vision_config.get("paper_close_iterations", 1)),
        )
        if close_size > 1 and close_iterations:
            if close_size % 2 == 0:
                close_size += 1
            close_kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (close_size, close_size),
            )
            paper_color_mask = cv2.morphologyEx(
                paper_color_mask,
                cv2.MORPH_CLOSE,
                close_kernel,
                iterations=close_iterations,
            )

        contours, _ = cv2.findContours(
            paper_color_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        frame_area = float(frame.shape[0] * frame.shape[1])
        minimum_area = frame_area * float(
            self.vision_config.get("paper_min_area_ratio", 0.30)
        )
        maximum_area = frame_area * float(
            self.vision_config.get("paper_max_area_ratio", 0.80)
        )
        expected_aspect = float(self.paper_config["long_mm"]) / float(
            self.paper_config["short_mm"]
        )
        aspect_tolerance = float(
            self.vision_config.get("paper_aspect_tolerance", 0.18)
        )
        minimum_rectangularity = float(
            self.vision_config.get("paper_min_rectangularity", 0.82)
        )
        minimum_color_coverage = float(
            self.vision_config.get(
                "paper_min_color_coverage",
                self.vision_config.get("paper_min_dark_coverage", 0.70),
            )
        )
        maximum_center_offset = float(
            self.vision_config.get("paper_center_max_offset_ratio", 0.32)
        )
        target_area_ratio = float(
            self.vision_config.get("paper_target_area_ratio", 0.50)
        )
        candidates = []

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < minimum_area or area > maximum_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)
            if len(approx) != 4:
                approx = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            rectangle = cv2.minAreaRect(approx)
            width = float(rectangle[1][0])
            height = float(rectangle[1][1])
            short = min(width, height)
            long = max(width, height)
            if short < 20.0:
                continue
            aspect = long / short
            aspect_error = abs(aspect - expected_aspect)
            if aspect_error > aspect_tolerance:
                continue
            rectangularity = area / max(width * height, 1.0)
            if rectangularity < minimum_rectangularity:
                continue
            ordered = _order_quad(_contour_points(approx))
            if ordered is None:
                continue
            horizontal_axis = 0.5 * (
                math.hypot(
                    float(ordered[1][0] - ordered[0][0]),
                    float(ordered[1][1] - ordered[0][1]),
                )
                + math.hypot(
                    float(ordered[2][0] - ordered[3][0]),
                    float(ordered[2][1] - ordered[3][1]),
                )
            )
            vertical_axis = 0.5 * (
                math.hypot(
                    float(ordered[3][0] - ordered[0][0]),
                    float(ordered[3][1] - ordered[0][1]),
                )
                + math.hypot(
                    float(ordered[2][0] - ordered[1][0]),
                    float(ordered[2][1] - ordered[1][1]),
                )
            )
            orientation = str(
                self.paper_config.get("orientation", "portrait")
            ).lower()
            minimum_axis_ratio = float(
                self.vision_config.get(
                    "paper_orientation_min_axis_ratio",
                    1.12,
                )
            )
            if (
                orientation == "portrait"
                and vertical_axis < horizontal_axis * minimum_axis_ratio
            ):
                continue
            if (
                orientation == "landscape"
                and horizontal_axis < vertical_axis * minimum_axis_ratio
            ):
                continue

            center = np.mean(ordered, axis=0)
            frame_center = np.asarray(
                [frame.shape[1] * 0.5, frame.shape[0] * 0.5],
                dtype=np.float32,
            )
            center_offset = float(
                np.linalg.norm(center - frame_center)
            ) / max(math.hypot(frame.shape[1], frame.shape[0]), 1.0)
            if center_offset > maximum_center_offset:
                continue

            color_coverage = self._paper_color_coverage(frame, ordered)
            if color_coverage < minimum_color_coverage:
                continue
            area_ratio = area / frame_area
            area_error = abs(area_ratio - target_area_ratio)
            area_quality = max(
                0.0,
                1.0 - area_error / max(target_area_ratio, 0.01),
            )
            aspect_quality = max(
                0.0,
                1.0 - aspect_error / max(aspect_tolerance, 0.01),
            )
            center_quality = max(
                0.0,
                1.0 - center_offset / max(maximum_center_offset, 0.01),
            )
            score = (
                rectangularity * 0.38
                + color_coverage * 0.24
                + aspect_quality * 0.18
                + area_quality * 0.12
                + center_quality * 0.08
            )
            candidates.append((score, ordered))

        if not candidates:
            samples = getattr(self, "paper_quad_samples", None)
            if samples is not None:
                samples.clear()
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        candidate_quad = candidates[0][1]
        samples = getattr(self, "paper_quad_samples", None)
        if samples is None:
            sample_count = max(
                1,
                int(self.vision_config.get("paper_lock_stable_frames", 5)),
            )
            samples = collections.deque(maxlen=sample_count)
            self.paper_quad_samples = samples
        if samples:
            corner_delta = np.linalg.norm(
                candidate_quad - samples[-1],
                axis=1,
            )
            tolerance = float(
                self.vision_config.get(
                    "paper_lock_corner_tolerance_px",
                    4.0,
                )
            )
            if float(np.max(corner_delta)) > tolerance:
                samples.clear()
        samples.append(candidate_quad.copy())
        tracked_quad = np.median(
            np.stack(list(samples), axis=0),
            axis=0,
        ).astype(np.float32)

        lock_frames = max(
            1,
            int(self.vision_config.get("paper_lock_stable_frames", 5)),
        )
        if (
            self.vision_config.get("paper_lock_enabled", True)
            and len(samples) >= lock_frames
        ):
            self.paper_locked_quad = tracked_quad.copy()
        return self._paper_from_quad(tracked_quad)

    @staticmethod
    def _project(points, transform):
        array = np.asarray(points, dtype=np.float32).reshape((1, -1, 2))
        projected = cv2.perspectiveTransform(array, transform)[0]
        return [(float(point[0]), float(point[1])) for point in projected]

    def _regions(self, paper):
        width_mm = float(paper["width_mm"])
        height_mm = float(paper["height_mm"])
        source_region = str(
            self.paper_config.get("source_region", "upper")
        ).lower()
        split_fraction = float(
            self.paper_config.get("split_fraction", 0.5)
        )
        margin_fraction = float(
            self.paper_config.get("inner_margin_fraction", 0.025)
        )
        margin_x = width_mm * margin_fraction
        margin_y = height_mm * margin_fraction
        source_outer_margin_x = max(
            0.0,
            float(
                self.paper_config.get(
                    "source_outer_margin_x_mm",
                    self.paper_config.get(
                        "source_outer_margin_mm",
                        margin_x,
                    ),
                )
            ),
        )
        source_outer_margin_y = max(
            0.0,
            float(
                self.paper_config.get(
                    "source_outer_margin_y_mm",
                    self.paper_config.get(
                        "source_outer_margin_mm",
                        margin_y,
                    ),
                )
            ),
        )
        if source_region in ("left", "right"):
            split = width_mm * split_fraction
            source_split_margin = max(
                0.0,
                float(
                    self.paper_config.get(
                        "source_split_margin_mm",
                        margin_x,
                    )
                ),
            )
            goal_split_margin = max(
                0.0,
                float(
                    self.paper_config.get(
                        "goal_split_margin_mm",
                        margin_x,
                    )
                ),
            )
            source_vertical_margin = max(
                0.0,
                float(
                    self.paper_config.get(
                        "source_vertical_margin_mm",
                        source_outer_margin_y,
                    )
                ),
            )
            if source_region == "left":
                source_mm = [
                    (source_outer_margin_x, source_vertical_margin),
                    (split - source_split_margin, source_vertical_margin),
                    (
                        split - source_split_margin,
                        height_mm - source_vertical_margin,
                    ),
                    (
                        source_outer_margin_x,
                        height_mm - source_vertical_margin,
                    ),
                ]
                goal_mm = [
                    (split + goal_split_margin, margin_y),
                    (width_mm - margin_x, margin_y),
                    (width_mm - margin_x, height_mm - margin_y),
                    (split + goal_split_margin, height_mm - margin_y),
                ]
            else:
                source_mm = [
                    (split + source_split_margin, source_vertical_margin),
                    (
                        width_mm - source_outer_margin_x,
                        source_vertical_margin,
                    ),
                    (
                        width_mm - source_outer_margin_x,
                        height_mm - source_vertical_margin,
                    ),
                    (
                        split + source_split_margin,
                        height_mm - source_vertical_margin,
                    ),
                ]
                goal_mm = [
                    (margin_x, margin_y),
                    (split - goal_split_margin, margin_y),
                    (split - goal_split_margin, height_mm - margin_y),
                    (margin_x, height_mm - margin_y),
                ]
            split_axis = "x"
        else:
            split = height_mm * split_fraction
            source_split_margin = max(
                0.0,
                float(
                    self.paper_config.get(
                        "source_split_margin_mm",
                        margin_y,
                    )
                ),
            )
            goal_split_margin = max(
                0.0,
                float(
                    self.paper_config.get(
                        "goal_split_margin_mm",
                        margin_y,
                    )
                ),
            )
            source_horizontal_margin = max(
                0.0,
                float(
                    self.paper_config.get(
                        "source_horizontal_margin_mm",
                        source_outer_margin_x,
                    )
                ),
            )
            if source_region == "upper":
                source_mm = [
                    (source_horizontal_margin, source_outer_margin_y),
                    (
                        width_mm - source_horizontal_margin,
                        source_outer_margin_y,
                    ),
                    (
                        width_mm - source_horizontal_margin,
                        split - source_split_margin,
                    ),
                    (source_horizontal_margin, split - source_split_margin),
                ]
                goal_mm = [
                    (margin_x, split + goal_split_margin),
                    (width_mm - margin_x, split + goal_split_margin),
                    (width_mm - margin_x, height_mm - margin_y),
                    (margin_x, height_mm - margin_y),
                ]
            else:
                source_mm = [
                    (source_horizontal_margin, split + source_split_margin),
                    (
                        width_mm - source_horizontal_margin,
                        split + source_split_margin,
                    ),
                    (
                        width_mm - source_horizontal_margin,
                        height_mm - source_outer_margin_y,
                    ),
                    (
                        source_horizontal_margin,
                        height_mm - source_outer_margin_y,
                    ),
                ]
                goal_mm = [
                    (margin_x, margin_y),
                    (width_mm - margin_x, margin_y),
                    (width_mm - margin_x, split - goal_split_margin),
                    (margin_x, split - goal_split_margin),
                ]
            split_axis = "y"
        goal_center_mm = polygon_centroid(goal_mm)
        goal_margin = max(
            0.0,
            float(self.paper_config.get("goal_margin_mm", 0.0)),
        )
        goal_array = np.asarray(goal_mm, dtype=np.float64)
        safe_min_x = max(float(np.min(goal_array[:, 0])) + goal_margin, 0.0)
        safe_max_x = min(
            float(np.max(goal_array[:, 0])) - goal_margin,
            width_mm,
        )
        safe_min_y = max(float(np.min(goal_array[:, 1])) + goal_margin, 0.0)
        safe_max_y = min(
            float(np.max(goal_array[:, 1])) - goal_margin,
            height_mm,
        )
        goal_safe_mm = []
        if safe_min_x < safe_max_x and safe_min_y < safe_max_y:
            goal_safe_mm = [
                (safe_min_x, safe_min_y),
                (safe_max_x, safe_min_y),
                (safe_max_x, safe_max_y),
                (safe_min_x, safe_max_y),
            ]
        source_px = self._project(source_mm, paper["mm_to_pixel"])
        goal_px = self._project(goal_mm, paper["mm_to_pixel"])
        goal_safe_px = (
            self._project(goal_safe_mm, paper["mm_to_pixel"])
            if goal_safe_mm
            else []
        )
        return {
            "source_mm": source_mm,
            "goal_mm": goal_mm,
            "source_px": source_px,
            "goal_px": goal_px,
            "goal_safe_mm": goal_safe_mm,
            "goal_safe_px": goal_safe_px,
            "goal_center_mm": goal_center_mm,
            "split_mm": split,
            "split_axis": split_axis,
        }

    def _piece_mask(
        self,
        frame,
        paper,
        regions,
        region_key="source_px",
    ):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        segmentation_mode = str(
            self.vision_config.get("piece_segmentation_mode", "white")
        ).lower()
        if segmentation_mode == "non_paper_color":
            foreground = cv2.bitwise_not(self._paper_color_mask(frame))
        else:
            white_min = int(self.vision_config.get("piece_white_min", 155))
            _, foreground = cv2.threshold(
                gray,
                white_min,
                255,
                cv2.THRESH_BINARY,
            )

        region_mask = np.zeros(gray.shape, dtype=np.uint8)
        region_contour = _points_contour(
            regions[region_key],
            dtype=np.int32,
        )
        cv2.fillPoly(region_mask, [region_contour], 255)
        paper_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(
            paper_mask,
            [paper["quad"].astype(np.int32).reshape((-1, 1, 2))],
            255,
        )
        inner_margin = max(
            0,
            int(self.vision_config.get("piece_paper_inner_margin_px", 5)),
        )
        if inner_margin:
            inner_kernel_size = inner_margin * 2 + 1
            inner_kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (inner_kernel_size, inner_kernel_size),
            )
            paper_mask = cv2.erode(
                paper_mask,
                inner_kernel,
                iterations=1,
            )
        allowed_mask = cv2.bitwise_and(region_mask, paper_mask)
        foreground = cv2.bitwise_and(foreground, allowed_mask)
        open_size = max(
            0,
            int(self.vision_config.get("piece_open_kernel", 3)),
        )
        open_iterations = max(
            0,
            int(self.vision_config.get("piece_open_iterations", 1)),
        )
        if open_size > 1 and open_iterations:
            if open_size % 2 == 0:
                open_size += 1
            open_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (open_size, open_size),
            )
            foreground = cv2.morphologyEx(
                foreground,
                cv2.MORPH_OPEN,
                open_kernel,
                iterations=open_iterations,
            )

        close_size = max(
            0,
            int(self.vision_config.get("piece_close_kernel", 0)),
        )
        close_iterations = max(
            0,
            int(self.vision_config.get("piece_close_iterations", 0)),
        )
        if close_size > 1 and close_iterations:
            if close_size % 2 == 0:
                close_size += 1
            close_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (close_size, close_size),
            )
            foreground = cv2.morphologyEx(
                foreground,
                cv2.MORPH_CLOSE,
                close_kernel,
                iterations=close_iterations,
            )
        foreground = cv2.bitwise_and(foreground, allowed_mask)
        if (
            segmentation_mode == "non_paper_color"
            and self.vision_config.get("piece_reject_boundary_components", True)
        ):
            boundary_width = max(
                1,
                int(
                    self.vision_config.get(
                        "piece_boundary_reject_width_px",
                        2,
                    )
                ),
            )
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (boundary_width * 2 + 1, boundary_width * 2 + 1),
            )
            inner_allowed = cv2.erode(allowed_mask, kernel, iterations=1)
            boundary = cv2.subtract(allowed_mask, inner_allowed)
            component_count, labels, _, _ = cv2.connectedComponentsWithStats(
                foreground,
                connectivity=8,
            )
            if component_count > 1:
                cleaned = np.zeros_like(foreground)
                boundary_labels = set(
                    int(label)
                    for label in np.unique(labels[boundary > 0])
                    if int(label) > 0
                )
                for label in range(1, component_count):
                    if label not in boundary_labels:
                        cleaned[labels == label] = 255
                foreground = cleaned
        return foreground

    def target_piece_mask(self, frame, paper, regions):
        return self._piece_mask(
            frame,
            paper,
            regions,
            region_key="goal_px",
        )

    @staticmethod
    def _expected_target_mask(frame_shape, plan, completed_order):
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        for step in plan.get("steps", []):
            if int(step["order"]) > int(completed_order):
                continue
            contour = _points_contour(
                step["target_points_px"],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [contour], 255)
        return mask

    def verify_target_masks(
        self,
        masks,
        paper,
        plan,
        completed_order,
    ):
        valid_masks = [
            np.asarray(mask, dtype=np.uint8)
            for mask in masks
            if mask is not None
        ]
        if not valid_masks:
            return {
                "passed": False,
                "reason": "no target verification frames",
                "frames": 0,
            }
        reference_shape = valid_masks[0].shape
        valid_masks = [
            mask for mask in valid_masks if mask.shape == reference_shape
        ]
        if not valid_masks:
            return {
                "passed": False,
                "reason": "target verification frame sizes differ",
                "frames": 0,
            }

        votes = np.sum(
            np.stack(
                [(mask > 0).astype(np.uint8) for mask in valid_masks],
                axis=0,
            ),
            axis=0,
        )
        required_votes = len(valid_masks) // 2 + 1
        observed = np.where(votes >= required_votes, 255, 0).astype(
            np.uint8
        )
        expected = self._expected_target_mask(
            observed.shape,
            plan,
            completed_order,
        )
        expected_pixels = int(cv2.countNonZero(expected))
        if expected_pixels <= 0:
            return {
                "passed": False,
                "reason": "expected target mask is empty",
                "frames": len(valid_masks),
                "_observed_mask": observed,
                "_expected_mask": expected,
            }

        tolerance = max(
            0,
            int(self.verification_config.get("mask_tolerance_px", 4)),
        )
        tolerance_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (tolerance * 2 + 1, tolerance * 2 + 1),
        )
        expected_dilated = cv2.dilate(expected, tolerance_kernel)
        observed_dilated = cv2.dilate(observed, tolerance_kernel)

        margin = max(
            tolerance,
            int(self.verification_config.get("roi_margin_px", 12)),
        )
        roi_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (margin * 2 + 1, margin * 2 + 1),
        )
        roi = cv2.dilate(expected, roi_kernel)
        observed_roi = cv2.bitwise_and(observed, roi)
        observed_pixels = int(cv2.countNonZero(observed_roi))
        covered = cv2.bitwise_and(expected, observed_dilated)
        supported = cv2.bitwise_and(observed_roi, expected_dilated)
        coverage = cv2.countNonZero(covered) / max(expected_pixels, 1)
        precision = cv2.countNonZero(supported) / max(observed_pixels, 1)

        expected_moments = cv2.moments(expected, binaryImage=True)
        observed_moments = cv2.moments(observed_roi, binaryImage=True)
        centroid_error_mm = float("inf")
        if (
            expected_moments["m00"] > 0.0
            and observed_moments["m00"] > 0.0
        ):
            expected_center_px = (
                expected_moments["m10"] / expected_moments["m00"],
                expected_moments["m01"] / expected_moments["m00"],
            )
            observed_center_px = (
                observed_moments["m10"] / observed_moments["m00"],
                observed_moments["m01"] / observed_moments["m00"],
            )
            expected_center_mm = self._project(
                [expected_center_px],
                paper["pixel_to_mm"],
            )[0]
            observed_center_mm = self._project(
                [observed_center_px],
                paper["pixel_to_mm"],
            )[0]
            centroid_error_mm = math.hypot(
                expected_center_mm[0] - observed_center_mm[0],
                expected_center_mm[1] - observed_center_mm[1],
            )

        minimum_coverage = float(
            self.verification_config.get("min_coverage", 0.88)
        )
        minimum_precision = float(
            self.verification_config.get("min_precision", 0.80)
        )
        maximum_centroid_error = float(
            self.verification_config.get("max_centroid_error_mm", 4.0)
        )
        passed = (
            coverage >= minimum_coverage
            and precision >= minimum_precision
            and centroid_error_mm <= maximum_centroid_error
        )
        return {
            "passed": bool(passed),
            "reason": "target placement verified"
            if passed
            else "target placement exceeds tolerance",
            "frames": len(valid_masks),
            "completed_order": int(completed_order),
            "coverage": float(coverage),
            "precision": float(precision),
            "centroid_error_mm": float(centroid_error_mm),
            "_observed_mask": observed_roi,
            "_expected_mask": expected,
        }

    @staticmethod
    def _edge_descriptors(frame, lab, gradient, points, center):
        descriptors = []
        height, width = frame.shape[:2]

        for index, start in enumerate(points):
            end = points[(index + 1) % len(points)]
            delta_x = end[0] - start[0]
            delta_y = end[1] - start[1]
            length = max(math.hypot(delta_x, delta_y), 1.0)
            normal_a = (-delta_y / length, delta_x / length)
            midpoint = ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5)
            toward_center = (center[0] - midpoint[0], center[1] - midpoint[1])
            if (
                normal_a[0] * toward_center[0]
                + normal_a[1] * toward_center[1]
            ) < 0.0:
                normal_a = (-normal_a[0], -normal_a[1])

            edge_features = []
            for sample_index in range(24):
                fraction = (sample_index + 0.5) / 24.0
                base_x = start[0] + delta_x * fraction
                base_y = start[1] + delta_y * fraction
                samples = []
                gradients = []
                pixels = []
                for offset in (3.0, 5.5, 8.0):
                    x = int(round(base_x + normal_a[0] * offset))
                    y = int(round(base_y + normal_a[1] * offset))
                    x = max(0, min(width - 1, x))
                    y = max(0, min(height - 1, y))
                    samples.append(lab[y, x].astype(np.float32) / 255.0)
                    gradients.append(min(float(gradient[y, x]) / 255.0, 1.0))
                    pixels.append(frame[y, x])
                mean_lab = np.mean(np.asarray(samples), axis=0)
                mean_gradient = float(np.mean(gradients))
                mean_bgr = np.mean(np.asarray(pixels, dtype=np.float32), axis=0)
                red_ink = max(
                    (mean_bgr[2] - max(mean_bgr[1], mean_bgr[0])) / 160.0,
                    0.0,
                )
                dark_ink = max((105.0 - float(np.mean(mean_bgr))) / 105.0, 0.0)
                edge_features.append(
                    [
                        float(mean_lab[0]),
                        float(mean_lab[1]),
                        float(mean_lab[2]),
                        min(mean_gradient, 1.0),
                        min(red_ink + dark_ink, 1.0),
                    ]
                )
            descriptors.append(edge_features)
        return descriptors

    def _detect_pieces(self, frame, paper, regions, mode):
        mask = self._piece_mask(frame, paper, regions)
        pick_workspace_mask = self._pick_workspace_mask(frame.shape, paper)
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        minimum_area = paper["area_px"] * float(
            self.vision_config.get("piece_min_area_ratio", 0.002)
        )
        maximum_ratio = float(
            self.vision_config.get("piece_max_area_ratio", 0.20)
        )
        if mode == "fixed":
            maximum_ratio = float(
                self.vision_config.get(
                    "piece_max_area_ratio_fixed",
                    0.08,
                )
            )
        maximum_area = paper["area_px"] * maximum_ratio
        minimum_vertices = int(self.vision_config.get("min_vertices", 3))
        maximum_vertices = int(self.vision_config.get("max_vertices", 7))
        epsilon_ratio = float(
            self.vision_config.get("polygon_epsilon_ratio", 0.018)
        )
        detections = []
        lab = None
        gradient = None
        if mode == "texture":
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            gradient = cv2.magnitude(gradient_x, gradient_y)

        for contour in contours:
            area_px = float(cv2.contourArea(contour))
            if area_px < minimum_area or area_px > maximum_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter < 30.0:
                continue
            approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
            if len(approx) < minimum_vertices or len(approx) > maximum_vertices:
                approx = cv2.approxPolyDP(contour, 0.030 * perimeter, True)
            if len(approx) < minimum_vertices or len(approx) > maximum_vertices:
                continue
            x, y, width, height = cv2.boundingRect(approx)
            if width < 14 or height < 14:
                continue

            points_px = _contour_points(approx)
            points_mm = self._project(points_px, paper["pixel_to_mm"])
            area_mm2 = abs(polygon_area(points_mm))
            center_px = polygon_centroid(points_px)
            center_mm = polygon_centroid(points_mm)
            pick_px, pick_clearance_px = interior_pick_point(
                approx,
                frame.shape,
                pick_workspace_mask,
            )
            if pick_px is None:
                continue
            pick_mm = self._project([pick_px], paper["pixel_to_mm"])[0]
            rectangle = cv2.minAreaRect(approx)
            angle = float(rectangle[2])
            if rectangle[1][0] < rectangle[1][1]:
                angle += 90.0
            descriptors = (
                self._edge_descriptors(
                    frame,
                    lab,
                    gradient,
                    points_px,
                    center_px,
                )
                if mode == "texture"
                else []
            )
            detections.append(
                {
                    "contour": contour,
                    "approx": approx,
                    "points_px": points_px,
                    "points_mm": points_mm,
                    "center_px": center_px,
                    "center_mm": center_mm,
                    "pick_px": pick_px,
                    "pick_mm": pick_mm,
                    "pick_clearance_px": pick_clearance_px,
                    "area_px": area_px,
                    "area_mm2": area_mm2,
                    "vertices": len(approx),
                    "angle_degrees": normalize_angle_degrees(angle),
                    "edge_descriptors": descriptors,
                }
            )

        detections.sort(key=lambda item: (item["center_mm"][1], item["center_mm"][0]))
        for index, detection in enumerate(detections):
            detection["id"] = index + 1
        return detections, mask

    def _update_stability(self, detections, mode):
        previous = self.previous_detections
        stable = previous is not None and len(previous) == len(detections)
        if mode == "fixed" and len(detections) != int(
            self.fixed_config.get("expected_pieces", 4)
        ):
            stable = False
        if stable and detections:
            used = set()
            for detection in detections:
                best_index = None
                best_distance = None
                for index, old in enumerate(previous):
                    if index in used:
                        continue
                    distance = math.hypot(
                        detection["center_mm"][0] - old["center_mm"][0],
                        detection["center_mm"][1] - old["center_mm"][1],
                    )
                    if best_distance is None or distance < best_distance:
                        best_distance = distance
                        best_index = index
                if best_index is None:
                    stable = False
                    break
                used.add(best_index)
                old = previous[best_index]
                area_change = abs(
                    detection["area_mm2"] - old["area_mm2"]
                ) / max(old["area_mm2"], 1.0)
                pick_distance = math.hypot(
                    detection["pick_mm"][0] - old["pick_mm"][0],
                    detection["pick_mm"][1] - old["pick_mm"][1],
                )
                angle_change = abs(
                    normalize_angle_degrees(
                        detection["angle_degrees"]
                        - old["angle_degrees"]
                    )
                )
                if (
                    best_distance
                    > float(self.vision_config.get("stable_center_mm", 1.0))
                    or area_change
                    > float(self.vision_config.get("stable_area_ratio", 0.04))
                    or pick_distance
                    > float(self.vision_config.get("stable_pick_mm", 1.5))
                    or (
                        mode == "fixed"
                        and angle_change
                        > float(
                            self.vision_config.get(
                                "stable_angle_degrees",
                                2.0,
                            )
                        )
                    )
                    or int(detection["vertices"]) != int(old["vertices"])
                ):
                    stable = False
                    break
        elif not detections:
            stable = False

        if stable:
            self.stable_counter += 1
        else:
            self.stable_counter = 0
        self.previous_detections = [
            {
                "center_mm": tuple(detection["center_mm"]),
                "area_mm2": float(detection["area_mm2"]),
                "pick_mm": tuple(detection["pick_mm"]),
                "angle_degrees": float(detection["angle_degrees"]),
                "vertices": int(detection["vertices"]),
            }
            for detection in detections
        ]
        required = int(self.vision_config.get("stable_frames", 10))
        return self.stable_counter >= required

    def _fixed_plan(self, detections, regions):
        if len(detections) != int(self.fixed_config.get("expected_pieces", 4)):
            return None
        templates = []
        target_center_offset_u = float(
            self.fixed_config.get("target_center_offset_u_mm", 0.0)
        )
        target_center_offset_v = float(
            self.fixed_config.get("target_center_offset_v_mm", 0.0)
        )
        if not math.isfinite(target_center_offset_u) or not math.isfinite(
            target_center_offset_v
        ):
            return None
        target_center = (
            regions["goal_center_mm"][0] + target_center_offset_u,
            regions["goal_center_mm"][1] + target_center_offset_v,
        )
        width = float(self.fixed_config.get("target_width_mm", 100.0))
        height = float(self.fixed_config.get("target_height_mm", 60.0))
        gap_mm = float(self.fixed_config.get("target_piece_gap_mm", 0.0))
        if not math.isfinite(gap_mm) or gap_mm < 0.0 or gap_mm > 3.0:
            return None
        gap_offsets = self.fixed_config.get("gap_offsets_per_mm", {})
        offset_x = target_center[0] - width * 0.5
        offset_y = target_center[1] - height * 0.5
        rotation = math.radians(
            float(self.fixed_config.get("target_rotation_degrees", 0.0))
        )
        for template_config in self.fixed_config.get("templates", []):
            piece_id = int(template_config["id"])
            unit_offset = gap_offsets.get(
                str(piece_id),
                gap_offsets.get(piece_id),
            )
            if unit_offset is None:
                unit_offset = (0.0, 0.0)
            if not isinstance(unit_offset, (list, tuple)) or len(unit_offset) != 2:
                return None
            try:
                gap_offset_x = gap_mm * float(unit_offset[0])
                gap_offset_y = gap_mm * float(unit_offset[1])
            except (TypeError, ValueError):
                return None
            if not math.isfinite(gap_offset_x) or not math.isfinite(gap_offset_y):
                return None
            base = [
                (
                    float(point[0]) + offset_x + gap_offset_x,
                    float(point[1]) + offset_y + gap_offset_y,
                )
                for point in template_config["vertices"]
            ]
            if abs(rotation) > 1.0e-6:
                centered = [
                    (point[0] - target_center[0], point[1] - target_center[1])
                    for point in base
                ]
                rotated = transform_points(centered, rotation)
                base = [
                    (
                        point[0] + target_center[0],
                        point[1] + target_center[1],
                    )
                    for point in rotated
                ]
            templates.append(
                {
                    "id": piece_id,
                    "order": int(template_config["order"]),
                    "points_mm": base,
                }
            )

        score_matrix = []
        for detection in detections:
            row = []
            detection_contour = _points_contour(
                detection["points_mm"],
                dtype=np.float32,
            )
            for template in templates:
                template_contour = _points_contour(
                    template["points_mm"],
                    dtype=np.float32,
                )
                score = cv2.matchShapes(
                    detection_contour,
                    template_contour,
                    cv2.CONTOURS_MATCH_I1,
                    0.0,
                )
                row.append(float(score))
            score_matrix.append(row)
        assignment = best_unique_assignment(score_matrix)
        if any(index is None for index in assignment):
            return None

        pieces = []
        scores = []
        for detection_index, template_index in enumerate(assignment):
            detection = detections[detection_index]
            template = templates[template_index]
            shape_score = score_matrix[detection_index][template_index]
            if shape_score > float(self.fixed_config.get("shape_score_max", 1.25)):
                return None
            registration = rigid_registration(
                detection["points_mm"],
                template["points_mm"],
            )
            if registration is None:
                return None
            template_area = abs(polygon_area(template["points_mm"]))
            area_ratio_error = abs(
                float(detection["area_mm2"]) - template_area
            ) / max(template_area, 1.0)
            if area_ratio_error > float(
                self.fixed_config.get("area_ratio_tolerance", 0.35)
            ):
                return None
            if registration["error"] > float(
                self.fixed_config.get("rigid_error_max", 0.45)
            ):
                return None
            combined_score = (
                shape_score
                + 0.50 * registration["error"]
                + 0.35 * area_ratio_error
            )
            scores.append(combined_score)
            pieces.append(
                {
                    "piece_index": detection_index,
                    "piece_id": template["id"],
                    "order": template["order"],
                    "source_points_mm": detection["points_mm"],
                    "target_points_mm": template["points_mm"],
                    "source_center_mm": detection["center_mm"],
                    "target_center_mm": polygon_centroid(
                        template["points_mm"]
                    ),
                    "rotation_degrees": registration["angle_degrees"],
                    "shape_score": shape_score,
                    "rigid_error": registration["error"],
                    "area_ratio_error": area_ratio_error,
                }
            )
        pieces.sort(key=lambda item: item["order"])
        score = sum(scores) / max(len(scores), 1)
        return {
            "pieces": pieces,
            "score": score,
            "geometry_score": score,
            "texture_score": 0.0,
            "fill_gap": 0.0,
            "long_side_mm": width,
            "short_side_mm": height,
            "candidate_count": 1,
            "nodes": 1,
            "elapsed_ms": 0,
            "piece_gap_mm": gap_mm,
            "confidence": max(0.0, min(1.0, 1.0 - score)),
        }

    def _validate_target_layout(self, plan, paper, regions):
        """Reject plans whose placed geometry leaves the safe TARGET region."""
        try:
            goal = np.asarray(
                regions["goal_safe_mm"],
                dtype=np.float64,
            ).reshape((-1, 2))
        except (KeyError, TypeError, ValueError):
            return False, "TARGET 安全边界坐标无效", None
        if goal.shape[0] < 3 or not np.all(np.isfinite(goal)):
            return False, "TARGET 安全边界被配置的留边完全占用", None
        safe_min_x = max(float(np.min(goal[:, 0])), 0.0)
        safe_max_x = min(float(np.max(goal[:, 0])), float(paper["width_mm"]))
        safe_min_y = max(float(np.min(goal[:, 1])), 0.0)
        safe_max_y = min(float(np.max(goal[:, 1])), float(paper["height_mm"]))
        safe_bounds = [safe_min_x, safe_min_y, safe_max_x, safe_max_y]
        safe_contour = goal.astype(np.float32).reshape((-1, 1, 2))

        tolerance = 1.0e-3
        target_contours = {}
        for item in plan.get("pieces", []):
            try:
                points = np.asarray(
                    item["target_points_mm"],
                    dtype=np.float64,
                ).reshape((-1, 2))
            except (KeyError, TypeError, ValueError):
                return False, "目标碎片轮廓坐标无效", safe_bounds
            if points.shape[0] < 3 or not np.all(np.isfinite(points)):
                return False, "目标碎片轮廓坐标无效", safe_bounds
            outside = any(
                cv2.pointPolygonTest(
                    safe_contour,
                    (float(point[0]), float(point[1])),
                    True,
                ) < -tolerance
                for point in points
            )
            if outside:
                return (
                    False,
                    "P{} 的目标轮廓超出 TARGET 安全边界".format(
                        item.get("piece_id", "?"),
                    ),
                    safe_bounds,
                )
            target_contours[item.get("piece_id")] = points.astype(
                np.float32
            ).reshape((-1, 1, 2))

        for step in plan.get("steps", []):
            try:
                target_x = float(step["target_mm"][0])
                target_y = float(step["target_mm"][1])
            except (KeyError, TypeError, ValueError, IndexError):
                return False, "目标抓取点坐标无效", safe_bounds
            if not math.isfinite(target_x) or not math.isfinite(target_y):
                return False, "目标抓取点坐标无效", safe_bounds
            target_point = (target_x, target_y)
            if cv2.pointPolygonTest(
                safe_contour,
                target_point,
                True,
            ) < -tolerance:
                return (
                    False,
                    "第 {} 步目标抓取点超出 TARGET 安全边界".format(
                        step.get("order", "?"),
                    ),
                    safe_bounds,
                )
            target_contour = target_contours.get(step.get("piece_id"))
            if target_contour is None or cv2.pointPolygonTest(
                target_contour,
                target_point,
                True,
            ) < -tolerance:
                return (
                    False,
                    "第 {} 步目标抓取点不在目标碎片轮廓内".format(
                        step.get("order", "?"),
                    ),
                    safe_bounds,
                )
        return True, "", safe_bounds

    def plan(self, mode, detections, paper, regions):
        start = time.monotonic()
        self.last_plan_error = ""
        if mode == "fixed":
            plan = self._fixed_plan(detections, regions)
        else:
            pieces = [
                {
                    "points_mm": detection["points_mm"],
                    "edge_descriptors": detection["edge_descriptors"],
                }
                for detection in detections
            ]
            plan = solve_unknown_rectangle(
                pieces,
                regions["goal_center_mm"],
                self.geometry_config,
                use_texture=(mode == "texture"),
            )
        if plan is None:
            self.last_plan_error = "未找到满足矩形约束的方案"
            return None
        plan["elapsed_ms"] = max(
            int(plan.get("elapsed_ms", 0)),
            int(round((time.monotonic() - start) * 1000.0)),
        )
        plan["mode"] = mode
        plan["steps"] = self._make_steps(plan, detections, paper)
        valid, reason, safe_bounds = self._validate_target_layout(
            plan,
            paper,
            regions,
        )
        if not valid:
            self.last_plan_error = reason
            self.last_plan = None
            self.last_plan_mode = None
            return None
        plan["target_safe_bounds_mm"] = [
            round(float(value), 2) for value in safe_bounds
        ]
        self.last_plan = plan
        self.last_plan_mode = mode
        return plan

    def _make_steps(self, plan, detections, paper):
        steps = []
        for item in plan["pieces"]:
            detection = detections[item["piece_index"]]
            source_center = item["source_center_mm"]
            target_center = item["target_center_mm"]
            pick_offset = (
                detection["pick_mm"][0] - source_center[0],
                detection["pick_mm"][1] - source_center[1],
            )
            rotation = math.radians(item["rotation_degrees"])
            rotated_pick_offset = transform_points([pick_offset], rotation)[0]
            target_pick_mm = (
                target_center[0] + rotated_pick_offset[0],
                target_center[1] + rotated_pick_offset[1],
            )
            target_pick_px = self._project(
                [target_pick_mm],
                paper["mm_to_pixel"],
            )[0]
            target_points_px = self._project(
                item["target_points_mm"],
                paper["mm_to_pixel"],
            )
            distance = math.hypot(
                target_pick_mm[0] - detection["pick_mm"][0],
                target_pick_mm[1] - detection["pick_mm"][1],
            )
            steps.append(
                {
                    "order": int(item["order"]),
                    "piece_id": int(item["piece_id"]),
                    "source_mm": _json_point(detection["pick_mm"]),
                    "target_mm": _json_point(target_pick_mm),
                    "source_px": _json_point(detection["pick_px"], 0),
                    "target_px": _json_point(target_pick_px, 0),
                    "target_points_px": [
                        _json_point(point, 0) for point in target_points_px
                    ],
                    "rotation_degrees": round(
                        float(item["rotation_degrees"]),
                        1,
                    ),
                    "distance_mm": round(float(distance), 1),
                    "shape_score": round(
                        float(item.get("shape_score", 0.0)),
                        3,
                    ),
                }
            )
        steps.sort(key=lambda item: item["order"])
        return steps

    def fuse_stable_results(self, samples, mode, state="PLAN"):
        """Build one planning snapshot from a temporal median frame."""
        started = time.monotonic()
        usable = [
            sample
            for sample in samples
            if sample
            and sample.get("frame") is not None
            and sample.get("paper") is not None
            and sample.get("regions") is not None
        ]
        if not usable:
            return None
        reference_shape = usable[-1]["frame"].shape
        usable = [
            sample
            for sample in usable
            if sample["frame"].shape == reference_shape
        ]
        if not usable:
            return None

        expected_count = len(usable[-1].get("detections", []))
        if expected_count <= 0 or any(
            len(sample.get("detections", [])) != expected_count
            for sample in usable
        ):
            return None

        median_frame = np.median(
            np.stack([sample["frame"] for sample in usable], axis=0),
            axis=0,
        ).astype(np.uint8)
        median_quad = np.median(
            np.stack(
                [
                    np.asarray(sample["paper"]["quad"], dtype=np.float32)
                    for sample in usable
                ],
                axis=0,
            ),
            axis=0,
        ).astype(np.float32)
        paper = self._paper_from_quad(median_quad)
        regions = self._regions(paper)
        detections, mask = self._detect_pieces(
            median_frame,
            paper,
            regions,
            mode,
        )
        if len(detections) != expected_count:
            return None

        annotated = self._draw_overlay(
            median_frame,
            mode,
            state,
            paper,
            regions,
            detections,
            None,
        )
        return {
            "frame": median_frame,
            "annotated": annotated,
            "mask": mask,
            "paper": paper,
            "regions": regions,
            "detections": detections,
            "stable": True,
            "stable_count": len(usable),
            "fusion_frames": len(usable),
            "detect_fps": round(float(self.detect_fps), 1),
            "processing_ms": int(
                round((time.monotonic() - started) * 1000.0)
            ),
        }

    def process(self, frame, mode, state, active_plan=None):
        started = time.monotonic()
        frame = self._prepare_frame(frame)
        manual = self.manual_paper_quad
        if manual is not None and len(manual) == 4:
            manual = np.asarray(manual, dtype=np.float32)
            coverage = self._paper_color_coverage(frame, manual)
            self.manual_paper_color_coverage = float(coverage)
            minimum_coverage = float(
                self.vision_config.get(
                    "paper_lock_min_color_coverage",
                    self.vision_config.get(
                        "paper_lock_min_dark_coverage",
                        0.62,
                    ),
                )
            )
            invalid_limit = max(
                1,
                int(
                    self.vision_config.get(
                        "paper_unlock_invalid_frames",
                        5,
                    )
                ),
            )
            if coverage >= minimum_coverage:
                self.manual_paper_valid = True
                self.manual_paper_invalid_frames = 0
                paper = self._paper_from_quad(manual)
            else:
                self.manual_paper_invalid_frames += 1
                if (
                    self.manual_paper_valid
                    and self.manual_paper_invalid_frames < invalid_limit
                ):
                    paper = self._paper_from_quad(manual)
                else:
                    self.manual_paper_valid = False
                    paper = None
        else:
            self.manual_paper_valid = False
            self.manual_paper_invalid_frames = 0
            self.manual_paper_color_coverage = None
            paper = None
        regions = None
        detections = []
        mask = None
        stable = False
        if paper is not None:
            regions = self._regions(paper)
            detections, mask = self._detect_pieces(
                frame,
                paper,
                regions,
                mode,
            )
            stable = self._update_stability(detections, mode)
        else:
            self.reset_stability()

        now = time.monotonic()
        elapsed = now - self.last_detection_time if self.last_detection_time else 0.0
        if elapsed > 0.0:
            instantaneous = 1.0 / elapsed
            self.detect_fps = (
                instantaneous
                if self.detect_fps <= 0.0
                else self.detect_fps * 0.82 + instantaneous * 0.18
            )
        self.last_detection_time = now
        self.last_paper = paper
        plan = active_plan or (
            self.last_plan if self.last_plan_mode == mode else None
        )
        annotated = self._draw_overlay(
            frame,
            mode,
            state,
            paper,
            regions,
            detections,
            plan,
        )
        processing_ms = int(round((time.monotonic() - started) * 1000.0))
        return {
            "frame": frame,
            "annotated": annotated,
            "mask": mask,
            "paper": paper,
            "regions": regions,
            "detections": detections,
            "stable": stable,
            "stable_count": int(self.stable_counter),
            "detect_fps": round(float(self.detect_fps), 1),
            "processing_ms": processing_ms,
        }

    @staticmethod
    def _draw_dashed_polygon(frame, points, color, thickness=2):
        integer_points = [
            (int(round(point[0])), int(round(point[1]))) for point in points
        ]
        for index, start in enumerate(integer_points):
            end = integer_points[(index + 1) % len(integer_points)]
            length = max(int(math.hypot(end[0] - start[0], end[1] - start[1])), 1)
            for position in range(0, length, 12):
                begin_fraction = position / float(length)
                end_fraction = min((position + 7) / float(length), 1.0)
                begin = (
                    int(start[0] + (end[0] - start[0]) * begin_fraction),
                    int(start[1] + (end[1] - start[1]) * begin_fraction),
                )
                finish = (
                    int(start[0] + (end[0] - start[0]) * end_fraction),
                    int(start[1] + (end[1] - start[1]) * end_fraction),
                )
                cv2.line(frame, begin, finish, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_dashed_line(
        frame,
        start,
        end,
        color,
        thickness=1,
        dash_length=7,
        gap_length=5,
    ):
        start = (float(start[0]), float(start[1]))
        end = (float(end[0]), float(end[1]))
        length = max(math.hypot(end[0] - start[0], end[1] - start[1]), 1.0)
        stride = max(int(dash_length + gap_length), 1)
        for position in range(0, int(math.ceil(length)), stride):
            begin_fraction = position / length
            finish_fraction = min((position + dash_length) / length, 1.0)
            begin = (
                int(round(start[0] + (end[0] - start[0]) * begin_fraction)),
                int(round(start[1] + (end[1] - start[1]) * begin_fraction)),
            )
            finish = (
                int(round(start[0] + (end[0] - start[0]) * finish_fraction)),
                int(round(start[1] + (end[1] - start[1]) * finish_fraction)),
            )
            cv2.line(frame, begin, finish, color, thickness, cv2.LINE_AA)

    def _draw_overlay(
        self,
        frame,
        mode,
        state,
        paper,
        regions,
        detections,
        plan,
    ):
        output = frame.copy()
        height, width = output.shape[:2]
        if paper is None:
            paper_color = (
                "BLUE"
                if str(
                    self.vision_config.get("paper_color_mode", "black")
                ).lower()
                == "blue"
                else "BLACK"
            )
            cv2.rectangle(output, (18, 18), (width - 18, height - 18), (0, 178, 255), 2)
            cv2.putText(
                output,
                "WAITING FOR LANDSCAPE {} A4".format(paper_color),
                (32, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 178, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            overlay = output.copy()
            source = _points_contour(regions["source_px"], dtype=np.int32)
            goal = _points_contour(regions["goal_px"], dtype=np.int32)
            cv2.fillPoly(overlay, [source], (25, 117, 198))
            cv2.fillPoly(overlay, [goal], (35, 122, 71))
            output = cv2.addWeighted(overlay, 0.15, output, 0.85, 0.0)
            cv2.polylines(
                output,
                [paper["quad"].astype(np.int32).reshape((-1, 1, 2))],
                True,
                (255, 183, 58),
                2,
                cv2.LINE_AA,
            )
            cv2.polylines(output, [source], True, (0, 178, 255), 2, cv2.LINE_AA)
            cv2.polylines(output, [goal], True, (85, 218, 137), 2, cv2.LINE_AA)
            if regions.get("goal_safe_px"):
                self._draw_dashed_polygon(
                    output,
                    regions["goal_safe_px"],
                    (0, 64, 255),
                    2,
                )
            cv2.putText(
                output,
                "SOURCE",
                tuple(source[0][0] + np.asarray([8, 24])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 178, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                "TARGET",
                tuple(goal[0][0] + np.asarray([8, 24])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (85, 218, 137),
                1,
                cv2.LINE_AA,
            )

        palette = [
            (67, 205, 255),
            (100, 224, 152),
            (255, 154, 87),
            (218, 120, 255),
        ]
        planned_assignments = {}
        if plan:
            planned_assignments = {
                int(item["piece_index"]): item
                for item in plan.get("pieces", [])
                if "piece_index" in item
            }
        for index, detection in enumerate(detections):
            assignment = planned_assignments.get(index)
            piece_id = (
                int(assignment["piece_id"])
                if assignment is not None
                else int(detection["id"])
            )
            color = palette[(piece_id - 1) % len(palette)]
            cv2.drawContours(output, [detection["approx"]], -1, color, 3, cv2.LINE_AA)
            for point in detection["points_px"]:
                cv2.circle(
                    output,
                    (int(round(point[0])), int(round(point[1]))),
                    4,
                    (48, 61, 255),
                    -1,
                    cv2.LINE_AA,
                )
            pick = (
                int(round(detection["pick_px"][0])),
                int(round(detection["pick_px"][1])),
            )
            cv2.circle(output, pick, 7, (255, 232, 94), 2, cv2.LINE_AA)
            cv2.line(output, (pick[0] - 9, pick[1]), (pick[0] + 9, pick[1]), (255, 232, 94), 1)
            cv2.line(output, (pick[0], pick[1] - 9), (pick[0], pick[1] + 9), (255, 232, 94), 1)
            label_origin = (
                max(8, int(detection["center_px"][0]) - 28),
                max(22, int(detection["center_px"][1]) - 16),
            )
            cv2.putText(
                output,
                (
                    "P{} / {:02d} / {}V".format(
                        piece_id,
                        int(assignment["order"]),
                        detection["vertices"],
                    )
                    if assignment is not None
                    else "D{}  {}V".format(
                        detection["id"],
                        detection["vertices"],
                    )
                ),
                label_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )

        if plan:
            steps = list(plan.get("steps", []))
            target_overlay = output.copy()
            for step in steps:
                color = palette[(step["piece_id"] - 1) % len(palette)]
                target_contour = _points_contour(
                    step["target_points_px"],
                    dtype=np.int32,
                )
                cv2.fillPoly(target_overlay, [target_contour], color)
            if steps:
                output = cv2.addWeighted(
                    target_overlay,
                    0.18,
                    output,
                    0.82,
                    0.0,
                )

            previous_target = None
            for step in steps:
                color = palette[(step["piece_id"] - 1) % len(palette)]
                target_points = [
                    (float(point[0]), float(point[1]))
                    for point in step["target_points_px"]
                ]
                self._draw_dashed_polygon(output, target_points, color, 2)
                source = (int(step["source_px"][0]), int(step["source_px"][1]))
                target = (int(step["target_px"][0]), int(step["target_px"][1]))
                if previous_target is not None:
                    self._draw_dashed_line(
                        output,
                        previous_target,
                        source,
                        (151, 163, 158),
                        1,
                    )
                cv2.arrowedLine(
                    output,
                    source,
                    target,
                    (9, 13, 14),
                    5,
                    cv2.LINE_AA,
                    tipLength=0.08,
                )
                cv2.arrowedLine(
                    output,
                    source,
                    target,
                    color,
                    2,
                    cv2.LINE_AA,
                    tipLength=0.08,
                )
                cv2.circle(output, source, 5, color, 2, cv2.LINE_AA)
                cv2.drawMarker(
                    output,
                    target,
                    color,
                    cv2.MARKER_CROSS,
                    12,
                    2,
                    cv2.LINE_AA,
                )
                midpoint = (
                    int(round((source[0] + target[0]) * 0.5)),
                    int(round((source[1] + target[1]) * 0.5)),
                )
                label = "{:02d} P{} R{:+.0f}".format(
                    int(step["order"]),
                    int(step["piece_id"]),
                    float(step["rotation_degrees"]),
                )
                text_size, baseline = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    1,
                )
                label_x = max(
                    4,
                    min(midpoint[0] - text_size[0] // 2, width - text_size[0] - 4),
                )
                label_y = max(16, min(midpoint[1] - 6, height - 40))
                cv2.rectangle(
                    output,
                    (label_x - 3, label_y - text_size[1] - 3),
                    (label_x + text_size[0] + 3, label_y + baseline + 2),
                    (9, 13, 14),
                    -1,
                )
                cv2.putText(
                    output,
                    label,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                previous_target = target

            if plan.get("kind") == "preview" or plan.get("preview"):
                score = float(plan.get("score", 0.0))
                banner = "PLAN PREVIEW // NO SERIAL TX  |  {} STEPS  |  SCORE {:.3f}".format(
                    len(steps),
                    score,
                )
                cv2.rectangle(output, (7, 7), (width - 7, 33), (7, 12, 13), -1)
                cv2.rectangle(output, (7, 7), (width - 7, 33), (78, 229, 196), 1)
                cv2.putText(
                    output,
                    banner,
                    (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (78, 229, 196),
                    1,
                    cv2.LINE_AA,
                )

        status_text = "{}  |  {}  |  PIECES {}  |  {:.1f} FPS".format(
            MODE_LABELS.get(mode, mode.upper()),
            state,
            len(detections),
            self.detect_fps,
        )
        cv2.rectangle(output, (0, height - 34), (width, height), (10, 15, 16), -1)
        cv2.putText(
            output,
            status_text,
            (14, height - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (218, 228, 226),
            1,
            cv2.LINE_AA,
        )
        return output

    @staticmethod
    def public_detections(detections):
        result = []
        for detection in detections:
            result.append(
                {
                    "id": int(detection["id"]),
                    "vertices": int(detection["vertices"]),
                    "area_mm2": round(float(detection["area_mm2"]), 1),
                    "center_mm": _json_point(detection["center_mm"]),
                    "pick_mm": _json_point(detection["pick_mm"]),
                    "angle_degrees": round(
                        float(detection["angle_degrees"]),
                        1,
                    ),
                    "clearance_px": round(
                        float(detection["pick_clearance_px"]),
                        1,
                    ),
                }
            )
        return result

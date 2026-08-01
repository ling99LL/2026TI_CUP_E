"""Geometry primitives and the deterministic 1-4 piece rectangle solver."""

import itertools
import math
import time

import cv2
import numpy as np


EPSILON = 1.0e-9


def normalize_angle_degrees(angle):
    while angle > 180.0:
        angle -= 360.0
    while angle <= -180.0:
        angle += 360.0
    return angle


def polygon_area(points):
    total = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        total += point[0] * next_point[1] - point[1] * next_point[0]
    return 0.5 * total


def polygon_centroid(points):
    signed_area = polygon_area(points)
    if abs(signed_area) < EPSILON:
        count = max(len(points), 1)
        return (
            sum(point[0] for point in points) / count,
            sum(point[1] for point in points) / count,
        )

    center_x = 0.0
    center_y = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        cross = point[0] * next_point[1] - next_point[0] * point[1]
        center_x += (point[0] + next_point[0]) * cross
        center_y += (point[1] + next_point[1]) * cross
    factor = 1.0 / (6.0 * signed_area)
    return center_x * factor, center_y * factor


def edge_length(point_a, point_b):
    return math.hypot(point_b[0] - point_a[0], point_b[1] - point_a[1])


def transform_points(points, angle_radians, translate_x=0.0, translate_y=0.0):
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    return [
        (
            cosine * point[0] - sine * point[1] + translate_x,
            sine * point[0] + cosine * point[1] + translate_y,
        )
        for point in points
    ]


def _cross(point_a, point_b, point_c):
    return (
        (point_b[0] - point_a[0]) * (point_c[1] - point_a[1])
        - (point_b[1] - point_a[1]) * (point_c[0] - point_a[0])
    )


def _point_on_segment(point, start, end, tolerance=0.25):
    length = max(edge_length(start, end), EPSILON)
    distance = abs(_cross(start, end, point)) / length
    if distance > tolerance:
        return False
    return (
        min(start[0], end[0]) - tolerance
        <= point[0]
        <= max(start[0], end[0]) + tolerance
        and min(start[1], end[1]) - tolerance
        <= point[1]
        <= max(start[1], end[1]) + tolerance
    )


def _point_in_polygon_strict(point, polygon, tolerance=0.25):
    for index, start in enumerate(polygon):
        if _point_on_segment(
            point,
            start,
            polygon[(index + 1) % len(polygon)],
            tolerance,
        ):
            return False

    inside = False
    previous = polygon[-1]
    for current in polygon:
        if (current[1] > point[1]) != (previous[1] > point[1]):
            denominator = previous[1] - current[1]
            if abs(denominator) < EPSILON:
                denominator = EPSILON
            intersection_x = (
                (previous[0] - current[0])
                * (point[1] - current[1])
                / denominator
                + current[0]
            )
            if point[0] < intersection_x:
                inside = not inside
        previous = current
    return inside


def _segments_properly_cross(a1, a2, b1, b2, tolerance=0.25):
    cross_a = _cross(a1, a2, b1)
    cross_b = _cross(a1, a2, b2)
    cross_c = _cross(b1, b2, a1)
    cross_d = _cross(b1, b2, a2)
    return (
        cross_a * cross_b < -(tolerance * tolerance)
        and cross_c * cross_d < -(tolerance * tolerance)
    )


def _shrink_polygon(points, factor):
    center = polygon_centroid(points)
    return [
        (
            center[0] + (point[0] - center[0]) * factor,
            center[1] + (point[1] - center[1]) * factor,
        )
        for point in points
    ]


def polygons_overlap(polygon_a, polygon_b, shrink=0.985):
    """Return True for meaningful interior overlap; shared seams are allowed."""
    polygon_a = _shrink_polygon(polygon_a, shrink)
    polygon_b = _shrink_polygon(polygon_b, shrink)

    contour_a = np.asarray(
        polygon_a,
        dtype=np.float32,
    ).reshape((-1, 1, 2))
    contour_b = np.asarray(
        polygon_b,
        dtype=np.float32,
    ).reshape((-1, 1, 2))
    if cv2.isContourConvex(contour_a) and cv2.isContourConvex(contour_b):
        intersection_area, _ = cv2.intersectConvexConvex(
            contour_a,
            contour_b,
        )
        return float(intersection_area) > 0.20

    for index_a, a1 in enumerate(polygon_a):
        a2 = polygon_a[(index_a + 1) % len(polygon_a)]
        for index_b, b1 in enumerate(polygon_b):
            b2 = polygon_b[(index_b + 1) % len(polygon_b)]
            if _segments_properly_cross(a1, a2, b1, b2):
                return True

    if any(_point_in_polygon_strict(point, polygon_b) for point in polygon_a):
        return True
    if any(_point_in_polygon_strict(point, polygon_a) for point in polygon_b):
        return True
    center_a = polygon_centroid(polygon_a)
    center_b = polygon_centroid(polygon_b)
    if _point_in_polygon_strict(center_a, polygon_b):
        return True
    if _point_in_polygon_strict(center_b, polygon_a):
        return True

    minimum_x = min(
        min(point[0] for point in polygon_a),
        min(point[0] for point in polygon_b),
    )
    maximum_x = max(
        max(point[0] for point in polygon_a),
        max(point[0] for point in polygon_b),
    )
    minimum_y = min(
        min(point[1] for point in polygon_a),
        min(point[1] for point in polygon_b),
    )
    maximum_y = max(
        max(point[1] for point in polygon_a),
        max(point[1] for point in polygon_b),
    )
    scale = 2.0
    width = max(int(math.ceil((maximum_x - minimum_x) * scale)) + 5, 5)
    height = max(int(math.ceil((maximum_y - minimum_y) * scale)) + 5, 5)
    if width * height > 1600000:
        return False

    def raster_contour(points):
        return np.asarray(
            [
                (
                    int(round((point[0] - minimum_x) * scale)) + 2,
                    int(round((point[1] - minimum_y) * scale)) + 2,
                )
                for point in points
            ],
            dtype=np.int32,
        ).reshape((-1, 1, 2))

    mask_a = np.zeros((height, width), dtype=np.uint8)
    mask_b = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_a, [raster_contour(polygon_a)], 1)
    cv2.fillPoly(mask_b, [raster_contour(polygon_b)], 1)
    intersection_pixels = int(np.count_nonzero(mask_a & mask_b))
    smaller_pixels = max(
        min(int(np.count_nonzero(mask_a)), int(np.count_nonzero(mask_b))),
        1,
    )
    return intersection_pixels > max(3, int(smaller_pixels * 0.005))


def _convex_hull(points):
    contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
    hull = cv2.convexHull(contour)
    return [(float(point[0][0]), float(point[0][1])) for point in hull]


def _bounds(points):
    minimum_x = min(point[0] for point in points)
    maximum_x = max(point[0] for point in points)
    minimum_y = min(point[1] for point in points)
    maximum_y = max(point[1] for point in points)
    return {
        "min_x": minimum_x,
        "max_x": maximum_x,
        "min_y": minimum_y,
        "max_y": maximum_y,
        "width": maximum_x - minimum_x,
        "height": maximum_y - minimum_y,
    }


def oriented_bounding_box(points):
    """Find the minimum-area bounding box and rotation to axis alignment."""
    hull = _convex_hull(points)
    if len(hull) < 3:
        return None

    best = None
    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        edge_angle = math.atan2(end[1] - start[1], end[0] - start[0])
        rotation = -edge_angle
        rotated = transform_points(hull, rotation)
        bounds = _bounds(rotated)
        area = bounds["width"] * bounds["height"]
        if best is None or area < best["area"]:
            best = {
                "angle": rotation,
                "area": area,
                "width": bounds["width"],
                "height": bounds["height"],
                "bounds": bounds,
            }
    return best


def resample_closed_polygon(points, sample_count=24):
    if len(points) < 3:
        return None
    segment_lengths = []
    perimeter = 0.0
    for index, point in enumerate(points):
        length = edge_length(point, points[(index + 1) % len(points)])
        segment_lengths.append(length)
        perimeter += length
    if perimeter < EPSILON:
        return None

    samples = []
    segment_index = 0
    segment_start_distance = 0.0
    for sample_index in range(sample_count):
        target_distance = perimeter * sample_index / sample_count
        while (
            segment_index < len(segment_lengths) - 1
            and segment_start_distance + segment_lengths[segment_index]
            < target_distance
        ):
            segment_start_distance += segment_lengths[segment_index]
            segment_index += 1
        start = points[segment_index]
        end = points[(segment_index + 1) % len(points)]
        segment_length = max(segment_lengths[segment_index], EPSILON)
        fraction = (target_distance - segment_start_distance) / segment_length
        samples.append(
            (
                start[0] + (end[0] - start[0]) * fraction,
                start[1] + (end[1] - start[1]) * fraction,
            )
        )
    return samples


def rigid_registration(source_points, target_points, sample_count=24):
    """Return the best scale-1, reflection-free source-to-target transform."""
    source_sequence = list(source_points)
    target_sequence = list(target_points)
    # OpenCV contours and configured polygons may describe the same boundary
    # with opposite winding directions. Winding is only a representation
    # detail, so normalize it before establishing perimeter correspondences.
    if polygon_area(source_sequence) * polygon_area(target_sequence) < 0.0:
        target_sequence.reverse()
    source = resample_closed_polygon(source_sequence, sample_count)
    target = resample_closed_polygon(target_sequence, sample_count)
    if source is None or target is None:
        return None

    source_array = np.asarray(source, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    source_center = source_array.mean(axis=0)
    target_center = target_array.mean(axis=0)
    source_centered = source_array - source_center
    target_radius = max(
        float(np.sqrt(np.mean(np.sum((target_array - target_center) ** 2, axis=1)))),
        EPSILON,
    )

    best = None
    for shift in range(sample_count):
        shifted = np.roll(target_array, -shift, axis=0)
        shifted_centered = shifted - target_center
        dot_sum = float(np.sum(source_centered * shifted_centered))
        cross_sum = float(
            np.sum(
                source_centered[:, 0] * shifted_centered[:, 1]
                - source_centered[:, 1] * shifted_centered[:, 0]
            )
        )
        angle = math.atan2(cross_sum, dot_sum)
        cosine = math.cos(angle)
        sine = math.sin(angle)
        rotation = np.asarray(
            [[cosine, -sine], [sine, cosine]],
            dtype=np.float64,
        )
        rotated = np.dot(source_centered, rotation.T)
        error = float(
            np.sqrt(np.mean(np.sum((rotated - shifted_centered) ** 2, axis=1)))
            / target_radius
        )
        translated_center = np.dot(rotation, source_center)
        translation = target_center - translated_center
        candidate = {
            "angle_degrees": normalize_angle_degrees(math.degrees(angle)),
            "angle_radians": angle,
            "translate_x": float(translation[0]),
            "translate_y": float(translation[1]),
            "error": error,
            "shift": shift,
        }
        if best is None or candidate["error"] < best["error"]:
            best = candidate
    return best


def best_unique_assignment(score_matrix):
    if not score_matrix:
        return []
    row_count = len(score_matrix)
    column_count = len(score_matrix[0])
    if row_count > column_count:
        return [None] * row_count
    best_cost = float("inf")
    best_assignment = None
    for columns in itertools.permutations(range(column_count), row_count):
        cost = sum(score_matrix[row][column] for row, column in enumerate(columns))
        if cost < best_cost:
            best_cost = cost
            best_assignment = list(columns)
    return best_assignment or [None] * row_count


def align_polygon_segments(
    source_points,
    source_edge_index,
    target_start,
    target_end,
    source_offset=0.0,
    target_offset=0.0,
    seam_length=None,
):
    """Align a source edge segment against a target edge in reverse direction."""
    source_start = source_points[source_edge_index]
    source_end = source_points[(source_edge_index + 1) % len(source_points)]
    source_length = edge_length(source_start, source_end)
    target_length = edge_length(target_start, target_end)
    if source_length < EPSILON or target_length < EPSILON:
        return None
    if seam_length is None:
        seam_length = min(source_length, target_length)

    source_unit = (
        (source_end[0] - source_start[0]) / source_length,
        (source_end[1] - source_start[1]) / source_length,
    )
    target_unit = (
        (target_end[0] - target_start[0]) / target_length,
        (target_end[1] - target_start[1]) / target_length,
    )
    source_segment_start = (
        source_start[0] + source_unit[0] * source_offset,
        source_start[1] + source_unit[1] * source_offset,
    )
    target_segment_end = (
        target_start[0] + target_unit[0] * (target_offset + seam_length),
        target_start[1] + target_unit[1] * (target_offset + seam_length),
    )

    source_angle = math.atan2(source_unit[1], source_unit[0])
    target_reverse_angle = math.atan2(-target_unit[1], -target_unit[0])
    rotation = target_reverse_angle - source_angle
    cosine = math.cos(rotation)
    sine = math.sin(rotation)
    rotated_source_start = (
        cosine * source_segment_start[0] - sine * source_segment_start[1],
        sine * source_segment_start[0] + cosine * source_segment_start[1],
    )
    translation = (
        target_segment_end[0] - rotated_source_start[0],
        target_segment_end[1] - rotated_source_start[1],
    )
    return {
        "points": transform_points(
            source_points,
            rotation,
            translation[0],
            translation[1],
        ),
        "angle_radians": rotation,
        "translate_x": translation[0],
        "translate_y": translation[1],
    }


def _offset_pairs(source_length, target_length):
    seam_length = min(source_length, target_length)
    if source_length <= target_length:
        difference = target_length - source_length
        target_offsets = sorted(set([0.0, difference * 0.5, difference]))
        return [(0.0, offset, seam_length) for offset in target_offsets]
    difference = source_length - target_length
    source_offsets = sorted(set([0.0, difference * 0.5, difference]))
    return [(offset, 0.0, seam_length) for offset in source_offsets]


def _interior_angle_degrees(points, vertex_index):
    vertex = points[vertex_index]
    previous = points[(vertex_index - 1) % len(points)]
    following = points[(vertex_index + 1) % len(points)]
    vector_a = (
        previous[0] - vertex[0],
        previous[1] - vertex[1],
    )
    vector_b = (
        following[0] - vertex[0],
        following[1] - vertex[1],
    )
    denominator = max(
        math.hypot(*vector_a) * math.hypot(*vector_b),
        EPSILON,
    )
    cosine = (
        vector_a[0] * vector_b[0] + vector_a[1] * vector_b[1]
    ) / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _join_angle_error(
    source_polygon,
    source_edge_index,
    target_polygon,
    target_edge_index,
    source_offset,
    target_offset,
    seam_length,
):
    """Score coincident seam endpoints using rectangle-junction angles."""
    source_length = edge_length(
        source_polygon[source_edge_index],
        source_polygon[(source_edge_index + 1) % len(source_polygon)],
    )
    target_length = edge_length(
        target_polygon[target_edge_index],
        target_polygon[(target_edge_index + 1) % len(target_polygon)],
    )
    endpoint_tolerance = 0.8
    endpoint_pairs = []

    # The source segment start is aligned to the target segment end.
    if source_offset <= endpoint_tolerance:
        if target_offset + seam_length >= target_length - endpoint_tolerance:
            endpoint_pairs.append(
                (
                    source_edge_index,
                    (target_edge_index + 1) % len(target_polygon),
                )
            )
        elif target_offset + seam_length <= endpoint_tolerance:
            endpoint_pairs.append((source_edge_index, target_edge_index))

    # The source segment end is aligned to the target segment start.
    if source_offset + seam_length >= source_length - endpoint_tolerance:
        if target_offset <= endpoint_tolerance:
            endpoint_pairs.append(
                (
                    (source_edge_index + 1) % len(source_polygon),
                    target_edge_index,
                )
            )
        elif target_offset >= target_length - endpoint_tolerance:
            endpoint_pairs.append(
                (
                    (source_edge_index + 1) % len(source_polygon),
                    (target_edge_index + 1) % len(target_polygon),
                )
            )

    if not endpoint_pairs:
        return 0.75

    errors = []
    for source_vertex, target_vertex in endpoint_pairs:
        angle_sum = (
            _interior_angle_degrees(source_polygon, source_vertex)
            + _interior_angle_degrees(target_polygon, target_vertex)
        )
        error = min(
            abs(angle_sum - 90.0),
            abs(angle_sum - 180.0),
            abs(angle_sum - 360.0),
        ) / 90.0
        errors.append(min(error, 1.0))
    return sum(errors) / len(errors)


def _descriptor_cost(descriptor_a, descriptor_b):
    if descriptor_a is None or descriptor_b is None:
        return 1.0
    array_a = np.asarray(descriptor_a, dtype=np.float32)
    array_b = np.asarray(descriptor_b, dtype=np.float32)
    if array_a.ndim != 2 or array_b.ndim != 2:
        return 1.0
    width = min(array_a.shape[1], array_b.shape[1])
    count = min(array_a.shape[0], array_b.shape[0])
    if width <= 0 or count < 4:
        return 1.0
    indices_a = np.linspace(0, array_a.shape[0] - 1, count).astype(np.int32)
    indices_b = np.linspace(array_b.shape[0] - 1, 0, count).astype(np.int32)
    difference = np.abs(array_a[indices_a, :width] - array_b[indices_b, :width])
    return min(float(np.mean(difference)), 1.0)


def _size_range_error(long_side, short_side, config):
    def interval_error(value, minimum, maximum):
        if value < minimum:
            return (minimum - value) / max(minimum, EPSILON)
        if value > maximum:
            return (value - maximum) / max(maximum, EPSILON)
        return 0.0

    return interval_error(
        long_side,
        float(config["target_long_min_mm"]),
        float(config["target_long_max_mm"]),
    ) + interval_error(
        short_side,
        float(config["target_short_min_mm"]),
        float(config["target_short_max_mm"]),
    )


def _outer_edge_penalty(placements, rotation, bounds, tolerance=3.5):
    missing = 0
    for polygon in placements.values():
        rotated = transform_points(polygon, rotation)
        touches = False
        for index, start in enumerate(rotated):
            end = rotated[(index + 1) % len(rotated)]
            for axis, boundary in (
                (0, bounds["min_x"]),
                (0, bounds["max_x"]),
                (1, bounds["min_y"]),
                (1, bounds["max_y"]),
            ):
                if (
                    abs(start[axis] - boundary) <= tolerance
                    and abs(end[axis] - boundary) <= tolerance
                ):
                    touches = True
                    break
            if touches:
                break
        if not touches:
            missing += 1
    return missing / max(len(placements), 1)


def evaluate_arrangement(placements, total_area, seam_error, texture_error, config):
    placement_items = list(placements.items())
    for left_index in range(len(placement_items)):
        for right_index in range(left_index + 1, len(placement_items)):
            if polygons_overlap(
                placement_items[left_index][1],
                placement_items[right_index][1],
                float(config.get("overlap_shrink", 0.985)),
            ):
                return None

    all_points = []
    for polygon in placements.values():
        all_points.extend(polygon)
    box = oriented_bounding_box(all_points)
    if box is None or total_area <= EPSILON:
        return None

    box_area = max(box["area"], EPSILON)
    fill_gap = max(0.0, (box_area - total_area) / total_area)
    long_side = max(box["width"], box["height"])
    short_side = min(box["width"], box["height"])
    size_tolerance = float(config.get("size_tolerance_mm", 5.0))
    if (
        long_side < float(config["target_long_min_mm"]) - size_tolerance
        or long_side > float(config["target_long_max_mm"]) + size_tolerance
        or short_side < float(config["target_short_min_mm"]) - size_tolerance
        or short_side > float(config["target_short_max_mm"]) + size_tolerance
    ):
        return None
    size_error = _size_range_error(long_side, short_side, config)
    outer_penalty = _outer_edge_penalty(
        placements,
        box["angle"],
        box["bounds"],
    )
    texture_weight = float(config.get("texture_weight", 0.4))
    score = (
        5.0 * fill_gap
        + 1.8 * size_error
        + 0.22 * seam_error
        + 0.55 * outer_penalty
        + texture_weight * texture_error
    )
    return {
        "score": score,
        "geometry_score": (
            5.0 * fill_gap
            + 1.8 * size_error
            + 0.22 * seam_error
            + 0.55 * outer_penalty
        ),
        "texture_score": texture_error,
        "fill_gap": fill_gap,
        "size_error": size_error,
        "outer_penalty": outer_penalty,
        "long_side_mm": long_side,
        "short_side_mm": short_side,
        "box": box,
    }


def solve_unknown_rectangle(pieces, goal_center_mm, config, use_texture=False):
    """Search all plausible rigid edge joins and return the best rectangle plan."""
    minimum = int(config.get("min_pieces", 1))
    maximum = int(config.get("max_pieces", 4))
    if len(pieces) < minimum or len(pieces) > maximum:
        return None

    polygons = [
        [(float(point[0]), float(point[1])) for point in piece["points_mm"]]
        for piece in pieces
    ]
    areas = [abs(polygon_area(points)) for points in polygons]
    total_area = sum(areas)
    if total_area <= EPSILON:
        return None

    anchor_index = max(range(len(polygons)), key=lambda index: areas[index])
    placements = {anchor_index: polygons[anchor_index]}
    order = [anchor_index]
    start_time = time.monotonic()
    max_nodes = int(config.get("max_nodes", 24000))
    timeout_seconds = float(config.get("timeout_seconds", 1.2))
    branch_limit = int(config.get("branch_limit", 56))
    length_tolerance = float(config.get("edge_length_tolerance", 0.20))
    partial_ratio_max = float(config.get("partial_edge_ratio_max", 1.85))
    overlap_shrink = float(config.get("overlap_shrink", 0.985))
    max_solutions = int(config.get("max_solutions", 16))
    node_count = 0
    completed = []
    perfect_solution_found = False

    def timed_out():
        return (
            perfect_solution_found
            or
            node_count >= max_nodes
            or time.monotonic() - start_time >= timeout_seconds
        )

    def keep_solution(solution):
        nonlocal perfect_solution_found
        completed.append(solution)
        completed.sort(key=lambda item: item["score"])
        del completed[max_solutions:]
        perfect_solution_found = (
            solution["fill_gap"]
            <= float(config.get("perfect_fill_gap", 0.07))
            and solution["size_error"] <= 0.01
            and solution["outer_penalty"] <= 0.01
            and solution["score"]
            <= float(config.get("perfect_score", 0.45))
        )

    def search(current, current_order, seam_error, texture_error):
        nonlocal node_count
        if timed_out():
            return
        node_count += 1

        if len(current) == len(polygons):
            evaluation = evaluate_arrangement(
                current,
                total_area,
                seam_error,
                texture_error,
                config,
            )
            if evaluation is not None:
                evaluation["placements"] = {
                    index: list(polygon) for index, polygon in current.items()
                }
                evaluation["order"] = list(current_order)
                keep_solution(evaluation)
            return

        unplaced = [
            index for index in range(len(polygons)) if index not in current
        ]
        candidates = []
        for placed_index in current_order:
            target_polygon = current[placed_index]
            for target_edge_index, target_start in enumerate(target_polygon):
                target_end = target_polygon[
                    (target_edge_index + 1) % len(target_polygon)
                ]
                target_length = edge_length(target_start, target_end)
                if target_length < 8.0:
                    continue

                for piece_index in unplaced:
                    source_polygon = polygons[piece_index]
                    for source_edge_index, source_start in enumerate(source_polygon):
                        source_end = source_polygon[
                            (source_edge_index + 1) % len(source_polygon)
                        ]
                        source_length = edge_length(source_start, source_end)
                        if source_length < 8.0:
                            continue
                        ratio = max(source_length, target_length) / max(
                            min(source_length, target_length),
                            EPSILON,
                        )
                        relative_error = abs(source_length - target_length) / max(
                            source_length,
                            target_length,
                        )
                        if (
                            relative_error > length_tolerance
                            and ratio > partial_ratio_max
                        ):
                            continue

                        for source_offset, target_offset, seam_length in _offset_pairs(
                            source_length,
                            target_length,
                        ):
                            aligned = align_polygon_segments(
                                source_polygon,
                                source_edge_index,
                                target_start,
                                target_end,
                                source_offset,
                                target_offset,
                                seam_length,
                            )
                            if aligned is None:
                                continue
                            candidate_polygon = aligned["points"]
                            if any(
                                polygons_overlap(
                                    candidate_polygon,
                                    other,
                                    overlap_shrink,
                                )
                                for other in current.values()
                            ):
                                continue

                            partial_points = list(candidate_polygon)
                            for other in current.values():
                                partial_points.extend(other)
                            partial_box = oriented_bounding_box(partial_points)
                            if (
                                partial_box is not None
                                and partial_box["area"] > total_area * 2.10
                            ):
                                continue
                            placed_area = areas[piece_index] + sum(
                                areas[index] for index in current
                            )
                            partial_gap = (
                                max(
                                    0.0,
                                    partial_box["area"] - placed_area,
                                )
                                / total_area
                                if partial_box is not None
                                else 1.0
                            )

                            edge_texture = 0.0
                            if use_texture:
                                placed_descriptors = pieces[placed_index].get(
                                    "edge_descriptors",
                                    [],
                                )
                                source_descriptors = pieces[piece_index].get(
                                    "edge_descriptors",
                                    [],
                                )
                                descriptor_a = (
                                    placed_descriptors[target_edge_index]
                                    if target_edge_index < len(placed_descriptors)
                                    else None
                                )
                                descriptor_b = (
                                    source_descriptors[source_edge_index]
                                    if source_edge_index < len(source_descriptors)
                                    else None
                                )
                                edge_texture = _descriptor_cost(
                                    descriptor_a,
                                    descriptor_b,
                                )
                            partial_match = relative_error > length_tolerance
                            seam_error = (
                                0.0 if partial_match else relative_error
                            )
                            length_priority = (
                                0.08 if partial_match else relative_error
                            )
                            angle_error = _join_angle_error(
                                source_polygon,
                                source_edge_index,
                                target_polygon,
                                target_edge_index,
                                source_offset,
                                target_offset,
                                seam_length,
                            )
                            length_scale = max(
                                math.sqrt(total_area),
                                1.0,
                            )
                            candidates.append(
                                (
                                    length_priority
                                    + angle_error * 0.65
                                    + edge_texture * 0.18
                                    + partial_gap * 0.45
                                    - seam_length / length_scale * 0.12,
                                    piece_index,
                                    candidate_polygon,
                                    seam_error,
                                    edge_texture,
                                )
                            )

        candidates.sort(key=lambda item: item[0])
        seen = set()
        branches = 0
        for (
            _,
            piece_index,
            candidate_polygon,
            relative_error,
            edge_texture,
        ) in candidates:
            center = polygon_centroid(candidate_polygon)
            edge_angle = math.atan2(
                candidate_polygon[1][1] - candidate_polygon[0][1],
                candidate_polygon[1][0] - candidate_polygon[0][0],
            )
            signature = (
                piece_index,
                int(round(center[0] / 1.5)),
                int(round(center[1] / 1.5)),
                int(round(math.degrees(edge_angle) / 2.0)),
            )
            if signature in seen:
                continue
            seen.add(signature)
            current[piece_index] = candidate_polygon
            current_order.append(piece_index)
            search(
                current,
                current_order,
                seam_error + relative_error,
                texture_error + edge_texture,
            )
            current_order.pop()
            del current[piece_index]
            branches += 1
            if branches >= branch_limit or timed_out():
                break

    search(placements, order, 0.0, 0.0)
    elapsed_ms = int(round((time.monotonic() - start_time) * 1000.0))
    if not completed:
        return None

    best = completed[0]
    if best["score"] > float(config.get("max_score", 2.5)):
        return None
    if best["fill_gap"] > float(config.get("max_fill_gap", 0.08)):
        return None

    final_rotation = best["box"]["angle"]
    rotated_all = []
    for polygon in best["placements"].values():
        rotated_all.extend(transform_points(polygon, final_rotation))
    rotated_bounds = _bounds(rotated_all)
    if rotated_bounds["width"] < rotated_bounds["height"]:
        final_rotation += math.pi / 2.0
    final_rotation += math.radians(
        float(config.get("target_rotation_degrees", 0.0))
    )

    rotated_placements = {
        index: transform_points(polygon, final_rotation)
        for index, polygon in best["placements"].items()
    }
    rotated_all = [
        point
        for polygon in rotated_placements.values()
        for point in polygon
    ]
    final_bounds = _bounds(rotated_all)
    translation_x = goal_center_mm[0] - (
        final_bounds["min_x"] + final_bounds["max_x"]
    ) * 0.5
    translation_y = goal_center_mm[1] - (
        final_bounds["min_y"] + final_bounds["max_y"]
    ) * 0.5

    order_by_piece = {
        piece_index: step + 1
        for step, piece_index in enumerate(best["order"])
    }
    planned_pieces = []
    for piece_index, source_polygon in enumerate(polygons):
        target_polygon = transform_points(
            rotated_placements[piece_index],
            0.0,
            translation_x,
            translation_y,
        )
        registration = rigid_registration(source_polygon, target_polygon)
        planned_pieces.append(
            {
                "piece_index": piece_index,
                "piece_id": piece_index + 1,
                "order": order_by_piece[piece_index],
                "source_points_mm": source_polygon,
                "target_points_mm": target_polygon,
                "source_center_mm": polygon_centroid(source_polygon),
                "target_center_mm": polygon_centroid(target_polygon),
                "rotation_degrees": (
                    registration["angle_degrees"] if registration else 0.0
                ),
            }
        )
    planned_pieces.sort(key=lambda item: item["order"])
    return {
        "pieces": planned_pieces,
        "score": float(best["score"]),
        "geometry_score": float(best["geometry_score"]),
        "texture_score": float(best["texture_score"]),
        "fill_gap": float(best["fill_gap"]),
        "long_side_mm": float(best["long_side_mm"]),
        "short_side_mm": float(best["short_side_mm"]),
        "candidate_count": len(completed),
        "nodes": node_count,
        "elapsed_ms": elapsed_ms,
        "confidence": float(math.exp(-max(best["score"], 0.0))),
    }


def interior_pick_point(contour, frame_shape, allowed_mask=None):
    """Find the deepest interior point, optionally inside an allowed mask."""
    x, y, width, height = cv2.boundingRect(contour)
    padding = 4
    x0 = max(x - padding, 0)
    y0 = max(y - padding, 0)
    x1 = min(x + width + padding, frame_shape[1])
    y1 = min(y + height + padding, frame_shape[0])
    local = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), dtype=np.uint8)
    shifted = contour.astype(np.int32).copy()
    shifted[:, 0, 0] -= x0
    shifted[:, 0, 1] -= y0
    cv2.fillPoly(local, [shifted], 255)
    distance = cv2.distanceTransform(local, cv2.DIST_L2, 5)
    if allowed_mask is not None:
        allowed = np.asarray(allowed_mask)
        if allowed.ndim != 2 or allowed.shape != tuple(frame_shape[:2]):
            raise ValueError("allowed pick mask must match the frame")
        local_allowed = allowed[y0:y1, x0:x1]
        distance = np.where(local_allowed > 0, distance, 0.0).astype(
            np.float32
        )
    _, maximum, _, location = cv2.minMaxLoc(distance)
    if maximum <= 0.0:
        return None, 0.0
    return (int(location[0] + x0), int(location[1] + y0)), float(maximum)

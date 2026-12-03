#!/usr/bin/env python3
"""Register repeated scans and render the finished pages for PDF and OCR."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
from multiprocessing import get_context
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import psutil
from tqdm import tqdm

# also import files from parent dir
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(__file__))}/src")

# prefer to import files from workdir
sys.path.insert(0, f"{os.getcwd()}/src")

from epub_fxl_scanner.shared import (
    load_config,
    filename_of_page,
    PageFilter,
)

from epub_fxl_scanner import (
    find_best_scans,
    remove_page_borders,
    rotate_crop,
    level_colors,
)


EDGES = ("top", "right", "bottom", "left")
PREVIEW_LIMIT = 1800
LOCAL_STREAK_THRESHOLD = 3.0
INK_STREAK_THRESHOLD = 8.0


def gray8(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.dtype == np.uint16:
        return (gray / 257).astype(np.uint8)
    return gray


def orient(array, edge, page):
    turns = {"top": 0, "bottom": 2, "inside": 1, "outside": -1}[edge]
    if edge in ("inside", "outside") and page % 2 == 0:
        turns = -turns
    return np.ascontiguousarray(np.rot90(array, turns))


@dataclass
class Scan:
    path: Path
    image: np.ndarray
    score: float
    feed_axis: int
    streaks: np.ndarray
    preview: np.ndarray
    valid: np.ndarray
    preview_to_image: np.ndarray
    corners: np.ndarray
    paper_limits: dict[str, np.ndarray]
    local_streaks: tuple[np.ndarray, int] | None = None
    ink_streaks: tuple[np.ndarray, int] | None = None


def bright_paper_limit(gray, line, edge, cropped=False):
    """Find the outermost paper pixel near the expected edge."""
    vertical = edge in ("left", "right")
    profiles = gray if vertical else gray.T
    length, depth = profiles.shape
    vx, vy, x0, y0 = line
    along = np.arange(length)
    center = x0 + (along - y0) * vx / vy if vertical else y0 + (along - x0) * vy / vx
    radius = max(6, round(depth * .003))
    inward = -1 if edge in ("right", "bottom") else 1
    offsets = np.arange(0 if cropped else -radius, radius + 1)
    columns = np.rint(center).astype(int)[:, None] + inward * offsets
    in_scan = (columns >= 0) & (columns < depth)
    strip = profiles[along[:, None], np.clip(columns, 0, depth - 1)]
    paper = np.median(strip[:, -4:], axis=1)
    if cropped:
        # A clipped edge can start directly in the shadow. Require a
        # dark boundary shared by adjacent profiles before trimming it.
        boundary = strip[:, 0].copy()
        boundary = cv2.medianBlur(boundary[:, None], 5).ravel()
        evidence = (paper >= 160) & (paper - boundary >= 30) & (strip[:, 0] < paper - 20)
    else:
        # The scanner can pad the gray backing with white. Look for an
        # uninterrupted gray band near the fit instead of sampling that pad.
        outer = strip[:, :radius + 2]
        bands = np.lib.stride_tricks.sliding_window_view(outer, 3, axis=1)
        # A partial window still gives a reliable baseline when the
        # remaining band is dark enough to be scanner gray.
        band_end = np.where(in_scan[:, 0], np.minimum(paper - 40, 180),
                            np.minimum(paper - 30, 150))
        gray_band = (bands.min(axis=2) >= 80) & (bands.max(axis=2) <= band_end[:, None])
        gray_band &= in_scan[:, :radius] & in_scan[:, 2:radius + 2]
        evidence = gray_band.any(axis=1)
    # Measure the contrast locally so off-white paper can still define an edge.
    light = in_scan & (strip >= (paper - 20)[:, None])
    if cropped:
        # Allow one noisy paper sample after the transition.
        following = (light[:, 1:-2].astype(np.uint8) + light[:, 2:-1] + light[:, 3:])
        runs = light[:, :-3] & (following >= 2)
    else:
        runs = light[:, :-2] & light[:, 1:-1] & light[:, 2:]
        # Start looking for paper after the gray band, past any white padding.
        last_band = gray_band.shape[1] - 1 - gray_band[:, ::-1].argmax(axis=1)
        runs &= np.arange(runs.shape[1]) >= (last_band + 3)[:, None]
    first = runs.argmax(axis=1)
    confirmed = in_scan[:, -1] & evidence & runs.any(axis=1)
    return np.where(confirmed, columns[along, first], 0 if inward == 1 else depth - 1)


def inside_paper_limits(sx, sy, limits):
    valid = np.ones(sx.shape, dtype=bool)
    for edge, limit in limits.items():
        along, across = (sy, sx) if edge in ("left", "right") else (sx, sy)
        # Both rows or columns used by bilinear sampling must be inside.
        index = np.clip(np.floor(along).astype(int), 0, len(limit) - 1)
        next_index = np.clip(np.ceil(along).astype(int), 0, len(limit) - 1)
        if edge in ("left", "top"):
            valid &= np.floor(across) >= np.maximum(limit[index], limit[next_index])
        else:
            valid &= np.ceil(across) <= np.minimum(limit[index], limit[next_index])
    return valid


def source_coordinates(matrix, x, y):
    norm = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    sx = (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / norm
    sy = (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / norm
    return np.float32(sx), np.float32(sy)


def page_corners(gray, cropped_edge, dims, clean_cropped_shadow):
    """Fit visible paper edges, using the scan boundary for clipped edges."""
    h, w = gray.shape
    edge_ids = [getattr(remove_page_borders, f"EDGE_{edge.upper()}") for edge in EDGES]
    boundaries = [(1, 0, 0, 0), (0, 1, w - 1, 0),
                  (1, 0, 0, h - 1), (0, 1, 0, 0)]
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # A second mask allows dark full-bleed artwork against the gray backing.
    masks = (bright, cv2.inRange(gray, 0, 79))
    kernel = np.ones((5, 5), np.uint8)
    masks = [cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) for mask in masks]
    curves = {}
    limits = {}
    lines = []
    for index, (edge, edge_id, boundary) in enumerate(zip(EDGES, edge_ids, boundaries)):
        if edge == cropped_edge:
            lines.append(boundary)
            if clean_cropped_shadow:
                limits[edge] = bright_paper_limit(gray, boundary, edge, cropped=True)
            continue
        horizontal = index % 2 == 0
        depth, length = (h, w) if horizontal else (w, h)
        expected = dims[1 if horizontal else 0]
        search = min(depth // 3, max(round(depth * .08), round(depth - .94 * expected)))
        axis = 0 if horizontal else 1
        candidates = []
        for mask_index, mask in enumerate(masks):
            points = remove_page_borders.detect_edge_points(gray, mask, edge_id, max(4, search))
            points = points.reshape(-1, 2)
            points = points[(points[:, axis] > .10 * length) &
                            (points[:, axis] < .90 * length)]
            line = remove_page_borders.fit_line_ransac_or_none(points)
            if line is None or abs(line[1 if horizontal else 0]) > .20:
                continue
            vx, vy, x0, y0 = line
            distances = abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx)
            inliers = points[distances < max(5, depth * .003)]
            if len(inliers) >= .25 * length:
                candidates.append((len(inliers), line, inliers, mask_index))
        if candidates:
            _, line, points, mask_index = max(candidates, key=lambda item: item[0])
            lines.append(line)
            curves[edge_id] = points
            if mask_index == 0:
                limits[edge] = bright_paper_limit(gray, line, edge)
        else:
            lines.append(boundary)

    corners = np.float32([remove_page_borders.intersect_lines(lines[i - 1], lines[i])
                          for i in range(4)])
    width, height = (np.linalg.norm(corners[1] - corners[0]),
                     np.linalg.norm(corners[3] - corners[0]))
    if (not cv2.isContourConvex(corners) or
            any(not .80 <= measured / expected <= 1.14
                for measured, expected in zip((width, height), dims))):
        raise ValueError(f"edge detection found implausible paper size {width:.0f}×{height:.0f}"
                         f" px (expected approximately {dims[0]:.0f}×{dims[1]:.0f})")
    return corners, curves, limits


def has_binding_shadow(gray, dpi):
    """Check for the broad paper shadow at the leading binding edge."""
    width = gray.shape[1]
    center = gray[:, width // 10:width - width // 10]
    edge_end = max(1, round(.5 * dpi / 25.4))
    inner_start = round(3 * dpi / 25.4)
    inner_end = round(5 * dpi / 25.4)
    if not edge_end <= inner_start < inner_end <= len(center):
        return False
    # The upper quartile measures the paper while discounting ink and streaks.
    edge_light = np.percentile(center[:edge_end], 75, axis=1)
    inner_light = np.percentile(center[inner_start:inner_end], 75, axis=1)
    return np.median(inner_light) - np.median(edge_light) >= 8


def prepare(path, page, metadata, config, size):
    edge = metadata.get("scan_top_edge", config.scan_top_edge)
    dpi = float(metadata.get("scan_resolution", config.scan_resolution))
    if edge not in ("inside", "outside", "top", "bottom") or not np.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"invalid scan orientation or resolution in {path.parent}")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype not in (np.uint8, np.uint16):
        raise ValueError("expected a readable 8-bit or 16-bit scan")
    if image.ndim == 3 and image.shape[2] == 4:
        max_value = np.iinfo(image.dtype).max
        alpha = image[:, :, 3].astype(np.float32) / max_value
        image = (image[:, :, :3] * alpha[:, :, None] +
                 max_value * (1 - alpha[:, :, None])).astype(image.dtype)
    raw_gray = gray8(image)
    trimmed = rotate_crop.remove_bottom_white_rectangle(raw_gray)
    feed_mm = (metadata.get("unbinded_page_width_mm", config.unbinded_page_width_mm)
               if edge in ("inside", "outside") else metadata.get("page_height_mm", config.page_height_mm))
    missing_feed = 0.
    if trimmed.shape[0] >= .95 * float(feed_mm) * dpi / 25.4:
        if len(trimmed) < len(raw_gray) and edge in ("inside", "outside"):
            # The scanner appends white rows when it stops imaging early.
            # Only the tail beyond the requested trailing margin is missing
            # feed travel. Do not stretch that missing span into the text.
            requested_feed = float(metadata.get("scan_height_mm", feed_mm))
            margined_feed = float(metadata.get("margined_scan_height_mm",
                                               requested_feed + config.scan_margin_mm))
            margin = max(0., margined_feed - requested_feed) * dpi / 25.4
            missing_feed = max(0., len(raw_gray) - len(trimmed) - margin)
            # A visible binding shadow locates the leading edge on the paper.
            # In that case the trailing white rows are outside the page.
            if missing_feed and edge == "inside" and has_binding_shadow(trimmed, dpi):
                missing_feed = 0.
        image = image[:len(trimmed)]
        raw_gray = trimmed
    score = find_best_scans.score_image(path, gray=raw_gray)["score"]
    strength = find_best_scans.vertical_line_strength(raw_gray)
    # Widen the mask to cover the interpolation footprint around a streak.
    streaks = cv2.dilate(np.uint8(strength[None, :] >= 4), np.ones((1, 5), np.uint8))
    feed_axis = 0 if edge in ("inside", "outside") else 1
    streaks = orient(streaks, edge, page).ravel()
    image = orient(image, edge, page)
    if getattr(config, "do_crop", False) and edge == config.scan_top_edge and dpi == config.scan_resolution:
        left, top, right, bottom = config.crop_odd_box if page % 2 else config.crop_even_box
        image = image[top:bottom, left:right]
        streaks = streaks[top:bottom] if feed_axis == 0 else streaks[left:right]
    if image.size == 0 or min(image.shape[:2]) < 32:
        raise ValueError("empty or undersized scan after cropping")

    cropped_edge = edge
    if edge in ("inside", "outside"):
        cropped_edge = "left" if (edge == "inside") == bool(page % 2) else "right"
    dims = (float(metadata.get("unbinded_page_width_mm", config.unbinded_page_width_mm)) * dpi / 25.4,
            float(metadata.get("page_height_mm", config.page_height_mm)) * dpi / 25.4)
    gray = gray8(image)
    corners, edge_points, paper_limits = page_corners(
        gray, cropped_edge, dims, getattr(config, "clean_scan_top_shadow", True),
    )
    width, height = size
    left, right = 0., width - 1.
    if missing_feed:
        scan_span = np.linalg.norm(corners[[1, 2]] - corners[[0, 3]], axis=1).mean()
        span = (width - 1) * scan_span / (scan_span + missing_feed)
        if cropped_edge == "left":
            left = right - span
        else:
            right = span
    rectangle = np.float32([[left, 0], [right, 0],
                            [right, height - 1], [left, height - 1]])
    matrix = cv2.getPerspectiveTransform(corners, rectangle)
    scale = min(1., PREVIEW_LIMIT / max(size))
    preview_size = tuple(max(2, round(value * scale)) for value in size)
    preview_matrix_scale_x = (preview_size[0] - 1) / (width - 1)
    preview_matrix = np.diag([preview_matrix_scale_x,
                              (preview_size[1] - 1) / (height - 1), 1.]) @ matrix
    # The preview carries an alpha mask from the existing curved-edge cleanup.
    preview = cv2.warpPerspective(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA),
                                  preview_matrix, preview_size)
    remove_page_borders.remove_background_outside_page(
        preview, edge_points, np.eye(2, 3), preview_matrix, bool(page % 2), edge,
        transparent=True,
    )
    valid = preview[:, :, 3].copy()
    preview_to_image = np.linalg.inv(preview_matrix)
    if paper_limits:
        x = np.arange(preview_size[0], dtype=np.float32)[None, :]
        y = np.arange(preview_size[1], dtype=np.float32)[:, None]
        sx, sy = source_coordinates(preview_to_image, x, y)
        valid[~inside_paper_limits(sx, sy, paper_limits)] = 0
    if missing_feed:
        columns = np.arange(preview_size[0]) / preview_matrix_scale_x
        valid[:, (columns < left - .001) | (columns > right + .001)] = 0
    preview = np.where(valid >= 250, preview[:, :, 0], 255).astype(np.uint8)
    return Scan(path, image, score, feed_axis, streaks, preview, valid,
                preview_to_image, corners, paper_limits, local_streak_strength(gray, feed_axis),
                local_ink_streak_strength(gray, feed_axis))


def matched_points(first, second):
    """Return mutually distinctive corresponding features in preview pixels."""
    points_a, desc_a = first
    points_b, desc_b = second
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
        raise ValueError("too few page features")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward, reverse = (matcher.knnMatch(desc_a, desc_b, k=2),
                        matcher.knnMatch(desc_b, desc_a, k=2))
    back = {best.queryIdx: best.trainIdx for best, other in reverse
            if best.distance < .76 * other.distance}
    pairs = [(best.queryIdx, best.trainIdx) for best, other in forward
             if best.distance < .76 * other.distance and back.get(best.trainIdx) == best.queryIdx]
    if len(pairs) < 16:
        raise ValueError(f"only {len(pairs)} distinctive feature matches")
    a, b = np.array(pairs).T
    return points_a[a], points_b[b]


def interpolate(values, knots, targets):
    """Interpolate, extending the end segments outside the matched interval."""
    clip = np.clip(values, knots[0], knots[-1])
    result = np.interp(clip, knots, targets)
    left = min(1.08, max(.92, (targets[1] - targets[0]) / (knots[1] - knots[0])))
    right = min(1.08, max(.92, (targets[-1] - targets[-2]) / (knots[-1] - knots[-2])))
    result += left * np.minimum(values - knots[0], 0)
    result += right * np.maximum(values - knots[-1], 0)
    return result


def axis_map(source, target, length):
    """Estimate a smooth, monotone displacement from distributed feature matches."""
    knots, mapped = [], []
    for indices in np.array_split(np.argsort(source), min(28, max(3, len(source) // 7))):
        x = np.median(source[indices])
        if knots and x - knots[-1] < 2:
            continue
        knots.append(x)
        mapped.append(x + np.median((target - source)[indices]))
    knots, mapped = np.array(knots), np.array(mapped)
    if len(knots) < 3 or knots[-1] - knots[0] < .38 * length:
        raise ValueError("features cover too little of one axis")
    slopes = np.diff(mapped) / np.diff(knots)
    if np.any((slopes < .80) | (slopes > 1.20)):
        raise ValueError("feature matches imply implausible local stretch")
    return knots, mapped


def fit_maps(reference, moving, shape):
    # Clip gross false matches before fitting local displacements.
    nearby = np.all(abs(reference - moving) < .12 * np.array(shape), axis=1)
    reference, moving = reference[nearby], moving[nearby]
    if len(reference) < 16:
        raise ValueError("too few features near their expected positions")
    def fit_and_measure(a, b):
        maps = tuple(axis_map(a[:, axis], b[:, axis], length)
                     for axis, length in enumerate(shape))
        residual = np.column_stack([
            interpolate(a[:, axis], *mapping) - b[:, axis]
            for axis, mapping in enumerate(maps)
        ])
        return maps, np.linalg.norm(residual, axis=1)

    maps, errors = fit_and_measure(reference, moving)
    inliers = errors < 3
    if np.count_nonzero(inliers) < max(16, .75 * len(errors)):
        raise ValueError("too few correspondences agree with the feed-stretch model")
    maps, errors = fit_and_measure(reference[inliers], moving[inliers])
    error = float(np.percentile(errors, 90))
    if error > 2.0:
        raise ValueError(f"90th percentile registration error is {error:.2f} preview pixels")
    return maps, error


def register(scans, primary=0):
    """Choose the canonical axes and register each accepted source to them."""
    sift = cv2.SIFT_create(nfeatures=6500)
    features = {}
    for index, scan in enumerate(scans):
        keys, descriptors = sift.detectAndCompute(scan.preview, registration_mask(scan))
        features[index] = np.float32([key.pt for key in keys]), descriptors
    height, width = scans[0].preview.shape
    shape = (width, height)
    selected = {primary: (None, None)}
    details = {"x_source": primary, "y_source": primary, "orthogonal": False,
               "matches": [], "pair_trials": []}
    anchors = list(selected.items())
    for other, scan in enumerate(scans):
        if scan.feed_axis == scans[primary].feed_axis:
            continue
        i, j = (primary, other) if scans[primary].feed_axis == 1 else (other, primary)
        try:
            a, b = matched_points(features[i], features[j])
            # The horizontal coordinate comes from the vertical-fed scan
            # and the vertical coordinate comes from the horizontal-fed scan.
            canonical = np.column_stack((a[:, 0], b[:, 1]))
            maps_a, error_a = fit_maps(canonical, a, shape)
            maps_b, error_b = fit_maps(canonical, b, shape)
        except ValueError as exc:
            details["pair_trials"].append({"sources": [i, j], "rejected": str(exc)})
            continue
        selected = {i: (None, maps_a[1]), j: (maps_b[0], None)}
        anchors = list(selected.items())
        details.update(x_source=i, y_source=j, orthogonal=True)
        details["matches"].append({"sources": [i, j], "count": len(a),
                                   "error_px": [error_a, error_b]})
        break

    for index in range(len(scans)):
        if index in selected:
            continue
        for anchor, mappings in anchors:
            try:
                a, b = matched_points(features[anchor], features[index])
                for axis, mapping in enumerate(mappings):
                    if mapping is not None:
                        a[:, axis] = interpolate(a[:, axis], *mapping[::-1])
                maps, error = fit_maps(a, b, shape)
            except ValueError as exc:
                details["matches"].append({"sources": [anchor, index], "rejected": str(exc)})
                continue
            selected[index] = maps
            details["matches"].append({"sources": [anchor, index], "count": len(a),
                                       "error_px": error})
            break
    details["maps"] = {
        index: [None if axis is None else [part.tolist() for part in axis] for axis in mapping]
        for index, mapping in selected.items()
    }
    return selected, details


def registration_mask(scan):
    """Ignore unstable feature centers at paper edges and in scanner streaks."""
    h, w = scan.preview.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    points = cv2.perspectiveTransform(np.dstack((xx, yy)), scan.preview_to_image)
    axis = 1 - scan.feed_axis
    positions = np.clip(np.rint(points[:, :, axis]).astype(int), 0, len(scan.streaks) - 1)
    mask = scan.valid.copy()
    mask[scan.streaks[positions] > 0] = 0
    return cv2.erode(mask, np.ones((9, 9), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)


def local_streak_strength(gray, feed_axis):
    """Measure narrow dark lines on nearby paper at original column resolution."""
    rows = gray.T if feed_axis == 0 else gray
    h, w = rows.shape
    step = max(12, round(h / 96))
    distance = max(3, round(w * .0018))
    strength = np.zeros(((h - 1) // step + 1, w), np.float32)
    for block in range(len(strength)):
        center = block * step
        sample = rows[max(0, center - 2 * step):center + 2 * step + 1:2].astype(np.int16)
        left, middle, right = sample[:, :-2*distance], sample[:, distance:-distance], sample[:, 2*distance:]
        paper = (middle >= 190) & (left >= 205) & (right >= 205)
        count = np.count_nonzero(paper, axis=0)
        dark = np.minimum(left, right) - middle
        # A weak but persistent line can be absent from the page-wide mask.
        # Clip outliers so dirt and dither on a few rows carry little weight.
        mean = np.sum(np.where(paper, np.clip(dark, -12, 24), 0), axis=0) / np.maximum(count, 1)
        strength[block, distance:-distance] = np.where(count >= max(8, len(sample) // 4), mean, 0)
    return cv2.dilate(strength, np.ones((1, 5), np.uint8)), step


def local_ink_streak_strength(gray, feed_axis):
    """Find lines that lighten ink, using strokes on either side as evidence."""
    rows = gray.T if feed_axis == 0 else gray
    h, w = rows.shape
    step = max(12, round(h / 96))
    distance = max(2, round(w * .001))
    strength = np.zeros(((h - 1) // step + 1, w), np.float32)
    for block in range(len(strength)):
        center = block * step
        sample = rows[max(0, center - 3 * step):center + 3 * step + 1].astype(np.int16)
        left, middle, right = sample[:, :-2*distance], sample[:, distance:-distance], sample[:, 2*distance:]
        dark_between_strokes = (left < 115) & (right < 115)
        count = np.count_nonzero(dark_between_strokes, axis=0)
        lift = np.clip(middle - np.maximum(left, right), -22, 66)
        mean = np.sum(np.where(dark_between_strokes, lift, 0), axis=0) / np.maximum(count, 1)
        strength[block, distance:-distance] = np.where(count >= 10, mean, 0)
    return cv2.dilate(strength, np.ones((1, 3), np.uint8)), step


def scan_damage(scan):
    """Rank text damage first and use the total area flagged by streaks second."""
    yy, xx = np.indices(scan.preview.shape, dtype=np.float32)
    _, _, valid, streak, _, ink_damage = scan_coordinates(scan, (None, None), xx, yy)
    gray = scan.preview
    ink = cv2.dilate(np.uint8(gray < 130), np.ones((3, 3), np.uint8)) > 0
    affected = valid & ink & ink_damage
    return int(np.count_nonzero(affected)), int(np.count_nonzero(valid & streak))


def sample_streak_field(scan, streak_field, sx, sy):
    if streak_field is None:
        return np.zeros(sx.shape, np.float32)
    field, step = streak_field
    along, across = (sx, sy) if scan.feed_axis == 0 else (sy, sx)
    return cv2.remap(field, across, along / step, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def scan_coordinates(scan, mapping, px, py):
    map_x, map_y = [
        np.float32(interpolate(values, *axis)) if axis is not None else values
        for values, axis in zip((px, py), mapping)
    ]
    sx, sy = source_coordinates(scan.preview_to_image, map_x, map_y)
    h, w = scan.image.shape[:2]
    valid = cv2.remap(scan.valid, map_x, map_y, cv2.INTER_NEAREST) >= 250
    valid &= (sx >= -.001) & (sx <= w - .999) & (sy >= -.001) & (sy <= h - .999)
    if scan.paper_limits:
        valid &= inside_paper_limits(sx, sy, scan.paper_limits)
    transverse = sy if scan.feed_axis == 0 else sx
    column = np.clip(np.rint(transverse).astype(int), 0, len(scan.streaks) - 1)
    strength = sample_streak_field(scan, scan.local_streaks, sx, sy)
    ink_strength = sample_streak_field(scan, scan.ink_streaks, sx, sy)
    # A light gap between strokes is common in print. Require a nearby
    # dark line on paper at the same scanner column to corroborate it.
    ink_damage = (ink_strength >= INK_STREAK_THRESHOLD) & (strength >= 2.)
    streak = (scan.streaks[column] > 0) | (strength >= LOCAL_STREAK_THRESHOLD) | ink_damage
    return sx, sy, valid, streak, strength, ink_damage


def aligned_preview(scan, mapping, xx, yy):
    sx, sy, valid, streak, strength, ink_damage = scan_coordinates(scan, mapping, xx, yy)
    gray = cv2.remap(gray8(scan.image), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray[~valid] = 255
    return gray, valid, streak, strength, ink_damage


def text_contrast(gray):
    # Reduce differences in paper color and weak scanner streaks.
    return cv2.subtract(cv2.GaussianBlur(gray, (0, 0), 4), gray)


def local_offsets(reference, moving, usable):
    """Find residual shifts in overlapping text patches and blend nearby measurements."""
    h, w = reference.shape
    step, radius, search = 24, 23, 6
    weights = np.zeros(((h - 1) // step + 2, (w - 1) // step + 2), np.float32)
    shifts = np.zeros((*weights.shape, 2), np.float32)
    for row, col in np.ndindex(weights.shape):
        y, x = row * step, col * step
        margin = radius + search
        if not (margin <= y < h - margin and margin <= x < w - margin):
            continue
        window = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        template = reference[window]
        mask = usable[window]
        if np.count_nonzero((template > 30) & mask) < 28:
            continue
        area = moving[y-margin:y+margin+1, x-margin:x+margin+1]
        scores = cv2.matchTemplate(area, template, cv2.TM_CCORR_NORMED, mask=np.uint8(mask))
        scores[~np.isfinite(scores)] = -1
        _, score, _, (mx, my) = cv2.minMaxLoc(scores)
        if score < .84 or not (0 < mx < 2 * search and 0 < my < 2 * search):
            continue
        others = scores.copy()
        others[max(0, my-2):my+3, max(0, mx-2):mx+3] = -1
        if score - others.max() < .025:
            continue

        def peak(left, center, right):
            curvature = 2 * (2 * center - left - right)
            return np.clip((right - left) / max(.0001, curvature), -.5, .5)

        offset_x = mx - search + peak(*scores[my, mx-1:mx+2])
        offset_y = my - search + peak(*scores[my-1:my+2, mx])
        weight = (score - .8) ** 2
        weights[row, col] = weight
        shifts[row, col] = (offset_x * weight, offset_y * weight)
    weights = cv2.GaussianBlur(weights, (5, 5), .95)
    shifts = cv2.GaussianBlur(shifts, (5, 5), .95)
    # Keep the small grid for full-resolution rendering. Its coordinates
    # are measured in canonical preview pixels.
    offsets = shifts / np.maximum(weights[:, :, None], .00001)
    # A sparse or conflicting patch match must not bend individual strokes.
    # Bound adjacent grid offsets before bilinear sampling of the field.
    for axis in (0, 1):
        values = np.moveaxis(offsets, axis, 0)
        ramp = np.arange(len(values), dtype=np.float32)[:, None, None] * (step * .04)

        def lower_envelope(grid):
            forward = np.minimum.accumulate(grid - ramp, axis=0) + ramp
            backward = (np.minimum.accumulate((grid + ramp)[::-1], axis=0)[::-1] - ramp)
            return np.minimum(forward, backward)

        values[:] = .5 * (lower_envelope(values) - lower_envelope(-values))
    return offsets, step


def shifted(offsets, px, py):
    grid, step = offsets
    delta = cv2.remap(grid, px / step, py / step, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    return px + delta[:, :, 0], py + delta[:, :, 1]


def stitch_character(region, primary, candidates, clean, ink, aligned, footprint):
    """Fill dirty portions only where nearby shared strokes support the seam."""
    owners = np.full(region.shape, primary + 1, np.uint16)
    missing = region & ~clean[primary]
    neighborhood = np.ones((7, 7), np.uint8)
    patches = []
    for _, _, _, index in candidates:
        offered = missing & clean[index]
        count, parts = cv2.connectedComponents(np.uint8(offered), connectivity=8)
        for part in range(1, count):
            patch = parts == part
            owners[patch] = index + 1
            patches.append((index, patch))
        missing[offered] = False

    def seams_match(index, patch):
        edge = (cv2.dilate(np.uint8(patch), footprint) > 0) & region & ~patch
        for previous_owner in np.unique(owners[edge]):
            previous = int(previous_owner) - 1
            seam = edge & (owners == previous_owner)
            foreground = cv2.dilate(np.uint8(ink[previous] | ink[index]), footprint) > 0
            across_ink = seam & foreground
            if not across_ink.any():
                continue
            shared = region & clean[previous] & clean[index] & foreground
            delta = cv2.absdiff(aligned[previous], aligned[index])
            agrees = shared & (delta <= 30)
            disagrees = shared & ((delta > 60) | (ink[previous] != ink[index]))
            supported = cv2.dilate(np.uint8(agrees), neighborhood) > 0
            conflicts = cv2.dilate(np.uint8(disagrees), footprint) > 0
            if np.any(across_ink & (~supported | conflicts)):
                return False
        return True

    # Complementary patches can validate one another. After removing an
    # unsafe patch, recheck the new seams against the reference.
    while patches:
        retained = []
        for index, patch in patches:
            if seams_match(index, patch):
                retained.append((index, patch))
            else:
                owners[patch] = primary + 1
                missing[patch] = True
        if len(retained) == len(patches):
            break
        patches = retained
    return owners, bool(patches), bool(missing.any())


def plan_replacements(scans, mappings, primary=None, skip_repair=False):
    """Prefer a clean whole character; validate each seam when patching is needed."""
    primary = min(mappings) if primary is None else primary
    yy, xx = np.indices(scans[primary].preview.shape, dtype=np.float32)
    aligned, offsets, clean, ink, strengths = {}, {}, {}, {}, {}
    footprint = np.ones((3, 3), np.uint8)
    for index in (primary, *(index for index in sorted(mappings) if index != primary)):
        scan, mapping = scans[index], mappings[index]
        gray, valid, streak, strength, ink_damage = aligned_preview(scan, mapping, xx, yy)
        contrast = text_contrast(gray)
        if index == primary:
            reference = contrast
            reference_clean = valid & ~streak
            reference_ink_damage = ink_damage if scan.ink_streaks is not None else streak
        elif not skip_repair:
            offsets[index] = local_offsets(reference, contrast, reference_clean)
            gray, valid, streak, strength, ink_damage = aligned_preview(scan, mapping, *shifted(offsets[index], xx, yy))
            contrast = text_contrast(gray)
        aligned[index] = gray
        strengths[index] = strength
        clean[index] = cv2.erode(np.uint8(valid & ~streak), footprint,
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        ink[index] = (contrast > 24) & (gray < 206) & valid

    if skip_repair:
        return np.full(xx.shape, primary + 1, np.uint16), offsets, aligned, strengths, {
            "replaced": 0, "stitched": 0, "stitched_with_streaks_remaining": 0, "kept": 0,
        }

    # Include all scans' foreground in the region boundaries so a shifted
    # donor stroke cannot straddle a seam. Close small vertical gaps to
    # group dots and accents with their stems, and fill enclosed counters.
    union = np.logical_or.reduce(list(ink.values()))
    regions = cv2.morphologyEx(np.uint8(union), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    regions = cv2.dilate(regions, footprint)
    contours, _ = cv2.findContours(regions, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(regions, contours, -1, 1, cv2.FILLED)
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(regions, connectivity=8)
    choices = np.full(count, primary + 1, np.uint16)
    choices[0] = 0
    stitched_regions = []
    replaced = stitched = kept = remaining = 0
    for label, (x, y, w, h, _) in enumerate(boxes[1:], start=1):
        box = np.s_[y:y+h, x:x+w]
        region = labels[box] == label
        # Weak paper-only marks can be cleaned in the background without
        # trading entire glyphs or cutting seams through sound ink.
        if not np.any(region & reference_ink_damage[box]):
            continue
        # Large connected illustrations stay on one source as well, but
        # there is no reliable character match for such a region.
        if w > 130 or h > 95:
            kept += 1
            continue
        clean_region = {index: mask[box] for index, mask in clean.items()}
        ink_region = {index: mask[box] & region for index, mask in ink.items()}
        gray_region = {index: gray[box] for index, gray in aligned.items()}
        base_text = ink_region[primary]
        base_halo = cv2.dilate(np.uint8(base_text), footprint) > 0
        whole, partial = [], []
        for index in sorted(offsets):
            trusted = region & clean_region[primary] & clean_region[index]
            donor_text = ink_region[index]
            known_ink = base_text & trusted
            if np.count_nonzero(donor_text & clean_region[index]) < 3:
                continue
            # The common clean area must include enough matching strokes to
            # identify the character, even if both scans have a streak.
            donor_halo = cv2.dilate(np.uint8(donor_text & clean_region[index]), footprint) > 0
            misses = np.count_nonzero(known_ink & ~donor_halo)
            extras = np.count_nonzero(donor_text & trusted & ~base_halo)
            support = np.count_nonzero(known_ink)
            if support < 5 or misses + extras > max(1, .13 * support):
                continue
            compare = trusted & (base_halo | donor_halo)
            error = np.mean(cv2.absdiff(gray_region[primary], gray_region[index])[compare])
            risk = float(np.percentile(strengths[index][box][region], 95))
            missing = np.count_nonzero(region & ~clean_region[index])
            if missing:
                repair = np.count_nonzero(region & ~clean_region[primary] & clean_region[index])
                if repair:
                    partial.append((-repair, risk, error, index))
            else:
                whole.append((risk, error, index))
        if whole:
            choices[label] = min(whole)[2] + 1
            replaced += 1
        else:
            owners, changed, incomplete = stitch_character(
                region, primary, sorted(partial), clean_region, ink_region, gray_region, footprint,
            )
            if changed:
                stitched_regions.append((box, label, owners))
                stitched += 1
                remaining += int(incomplete)
            else:
                kept += 1
    owner_map = choices[labels]
    for box, label, owners in stitched_regions:
        region = labels[box] == label
        owner_map[box][region] = owners[region]
    return owner_map, offsets, aligned, strengths, {
        "replaced": replaced, "stitched": stitched, "stitched_with_streaks_remaining": remaining,
        "kept": kept,
    }


def render(scans, mappings, size, angle, preview=False,
           choices=None, offsets=None, primary=None):
    """Sample each original through the composed inverse map, in row strips."""
    primary = min(mappings) if primary is None else primary
    source_order = sorted(mappings, key=lambda index: index != primary)
    preview_inputs = {index: gray8(scans[index].image) for index in mappings} if preview else {}
    width, height = size
    dtype = np.uint8 if preview else max((scans[i].image.dtype for i in mappings),
                                        key=lambda value: value.itemsize)
    channels = 1 if preview or all(scans[i].image.ndim == 2 for i in mappings) else 3
    maximum = np.iinfo(dtype).max
    shape = (height, width) if channels == 1 else (height, width, channels)
    output = np.full(shape, maximum, dtype=dtype)
    picks = np.zeros((height, width), np.uint16)
    unresolved = 0
    affine = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
    inverse = cv2.invertAffineTransform(affine)
    x = np.arange(width, dtype=np.float32)[None, :]
    for start in range(0, height, 256):
        stop = min(start + 256, height)
        y = np.arange(start, stop, dtype=np.float32)[:, None]
        xx = np.float32(inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2])
        yy = np.float32(inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2])
        inside = (xx >= -.001) & (xx <= width - .999) & (yy >= -.001) & (yy <= height - .999)
        tile = output[start:stop]
        picked = picks[start:stop]
        clean = np.zeros(xx.shape, dtype=bool)
        hp, wp = scans[min(mappings)].preview.shape
        px = xx * ((wp - 1) / (width - 1))
        py = yy * ((hp - 1) / (height - 1))
        owners = cv2.remap(choices, px, py, cv2.INTER_NEAREST) if choices is not None else 0
        for index in source_order:
            scan = scans[index]
            coords = shifted(offsets[index], px, py) if offsets and index in offsets else (px, py)
            sx, sy, valid, streak, _, _ = scan_coordinates(scan, mappings[index], *coords)
            automatic = (owners == 0) & ~clean & (~streak | (picked == 0))
            take = inside & valid & (automatic | (owners == index + 1))
            if not take.any():
                continue
            if preview:
                samples = cv2.remap(preview_inputs[index], sx, sy, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
            else:
                samples = cv2.remap(scan.image, sx, sy, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
                if channels == 3 and samples.ndim == 2:
                    samples = cv2.cvtColor(samples, cv2.COLOR_GRAY2BGR)
                if samples.dtype != dtype:
                    samples = samples.astype(dtype) * 257
            tile[take] = samples[take]
            picked[take] = index + 1
            clean[take] = ~streak[take]
        unresolved += int(np.count_nonzero((picked > 0) & ~clean))
    return output, picks, unresolved


def content_angle(gray, config, page):
    lightness = gray.mean() / 255
    if (page in getattr(config, "deskew_ignore_pages", ()) or
            lightness >= getattr(config, "deskew_white_lightness_threshold", .9995) or
            lightness <= getattr(config, "deskew_black_lightness_threshold", .0005)):
        return 0.
    h, w = gray.shape
    border_y, border_x = max(1, h // 20), max(1, w // 20)
    inner = gray[border_y:-border_y, border_x:-border_x]
    if lightness < getattr(config, "deskew_dark_lightness_threshold", .25):
        inner = 255 - inner
    _, ink = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(3, w // 3)), np.uint8))
    yy, xx = np.nonzero(ink & ~rules)
    if len(xx) < 100 or len(xx) > inner.size * .35:
        return 0.
    stride = max(1, len(xx) // 70000)
    yy, xx = yy[::stride], xx[::stride] - inner.shape[1] / 2

    # Text rows form peaks in the horizontal projection at the right angle.
    # Measure the profile contrast after light smoothing to reduce binning noise.
    def contrast(angle):
        projection = yy - np.tan(np.radians(angle)) * xx
        profile = np.bincount(np.rint(projection + w).astype(int))
        smoothed = np.convolve(profile, [.25, .5, .25], mode="same")
        return float(smoothed @ smoothed)

    coarse = np.linspace(-6, 6, 49)
    scores = np.array([contrast(angle) for angle in coarse])
    index = int(scores.argmax())
    if index in (0, len(coarse) - 1) or scores[index] < 1.025 * scores[24]:
        return 0.
    distant = abs(coarse - coarse[index]) >= .75
    if scores[index] < 1.015 * scores[distant].max():
        return 0.
    refined = np.linspace(coarse[index - 1], coarse[index + 1], 11)
    return float(max(refined, key=contrast))


def write_image(path, image, params=()):
    # An interrupted run leaves any previous completed page intact.
    with TemporaryDirectory(dir=path.parent, prefix=".scan-") as directory:
        temp = Path(directory) / path.name
        if not cv2.imwrite(str(temp), image, params):
            raise RuntimeError(f"cannot write {path}")
        temp.replace(path)


def process_page(page, candidates, metadata, config, output, debug):
    target = (round(config.page_width_px), round(config.page_height_px))
    size = (min(target[0], round(config.unbinded_page_width_mm * config.scan_resolution / 25.4)),
            target[1])
    if min(size) < 32:
        raise ValueError("configured paper dimensions are too small")
    scans, rejected = [], {}
    for path in candidates:
        try:
            scans.append(prepare(path, page, metadata[path.parent], config, size))
        except (TypeError, ValueError, RuntimeError, cv2.error) as exc:
            rejected[str(path)] = str(exc)
    if not scans:
        raise ValueError(f"no usable scans: {rejected}")
    scans.sort(key=lambda scan: (scan.score, scan.path))
    damage = [scan_damage(scan) for scan in scans]
    primary = min(range(len(scans)), key=lambda index: (damage[index], scans[index].score))
    mappings, details = register(scans, primary) if len(scans) > 1 else (
        {0: (None, None)}, {"orthogonal": False, "x_source": 0, "y_source": 0, "maps": {0: [None, None]}}
    )
    skip_repair = damage[primary] == (0, 0)
    render_maps = {primary: mappings[primary]} if skip_repair else mappings
    choices, offsets, aligned, strengths, glyphs = plan_replacements(
        scans, mappings if debug else render_maps, primary, skip_repair,
    )
    merge, _, _ = render_preview(scans, render_maps, choices, offsets, primary)
    angle = content_angle(merge, config, page)
    if config.deskew_fix_page_size_keep_small_pages:
        target = size
    image, picks, unresolved = render(scans, render_maps, size, angle,
                                      choices=choices, offsets=offsets, primary=primary)
    if target != size:
        padding = target[0] - size[0]
        left, right = (padding, 0) if page % 2 else (0, padding)
        white = (np.iinfo(image.dtype).max,) * 3
        image = cv2.copyMakeBorder(image, 0, 0, left, right, cv2.BORDER_CONSTANT, value=white)
        picks = cv2.copyMakeBorder(picks, 0, 0, left, right, cv2.BORDER_CONSTANT)
    if debug:
        details.update(
            page=page, rejected=rejected, angle_degrees=angle, unresolved_streak_pixels=unresolved,
            character_regions=glyphs, primary_source=primary, repair_skipped=skip_repair,
            sources=[{"path": str(scan.path), "score": scan.score, "feed_axis": "xy"[scan.feed_axis],
                      "ink_streak_pixels": damage[index][0], "streak_pixels": damage[index][1],
                      "masked_columns": int(scan.streaks.sum()), "corners": scan.corners.tolist(),
                      "pixels_used": int(np.count_nonzero(picks == index + 1))}
                     for index, scan in enumerate(scans)],
        )
        debug.mkdir(parents=True, exist_ok=True)
        for index, scan in enumerate(scans):
            write_image(debug / f"{index:02d}-rectified.png", scan.preview)
            write_image(debug / f"{index:02d}-valid.png", scan.valid)
            write_image(debug / f"{index:02d}-streaks.png", scan.streaks[None, :] * 255)
            if index in mappings:
                write_image(debug / f"{index:02d}-aligned.png", aligned[index])
                risk = np.uint8(np.clip(strengths[index] * 16, 0, 255))
                write_image(debug / f"{index:02d}-local-streak-strength.png", risk)
        write_image(debug / "merged-preview.png", merge)
        write_image(debug / "character-sources.png", choices)
        write_image(debug / "source-index.png", picks)
        write_image(debug / "deskewed-unleveled.png", image)
        (debug / "registration.json").write_text(json.dumps(details, indent=2) + "\n")
    if config.do_level:
        artwork = config.image_pages == "all" or (
            isinstance(config.image_pages, list) and page in config.image_pages
        )
        low, high = ((config.images_lowthresh, config.images_highthresh) if artwork
                     else (config.text_lowthresh, config.text_highthresh))
        image = level_colors.apply_level(image, low, high)
    params = list(config.cv2_imwrite_params)
    if output.suffix.lower() in (".tif", ".tiff"):
        dpi = round(config.scan_resolution)
        params.extend([cv2.IMWRITE_TIFF_RESUNIT, 2, cv2.IMWRITE_TIFF_XDPI, dpi,
                       cv2.IMWRITE_TIFF_YDPI, dpi])
    write_image(output, image, params)
    if debug:
        geometry = ("Corrected stretch in both directions." if details["orthogonal"]
                    else "Used one scan as the geometry reference.")
        deskew = f"Straightened text by {abs(angle):.2f}°." if angle else "Kept the text angle."
        streaks = (f"{unresolved:,} flagged streak pixels remain after safe replacements."
                   if unresolved else "No flagged streak pixels remain.")
        return [
            f"Page {output.stem}. Aligned {len(mappings)} of {len(candidates)} scans. "
            f"{geometry} {deskew} {streaks}",
            f"  Base scan {primary:02d} had {damage[primary][0]:,} preview pixels flagged for ink damage.",
            f"  Replaced {glyphs['replaced']} whole character regions. "
            f"Stitched {glyphs['stitched']} with compatible donors. "
            f"Kept {glyphs['kept']} streak-crossed regions on the reference scan.",
            *(f"  Could not read or crop {path}: {reason}" for path, reason in rejected.items()),
        ]


def render_preview(scans, mappings, choices, offsets, primary):
    # Use the same source priority and validity rules on the reduced images.
    size = scans[0].preview.shape[::-1]
    return render(scans, mappings, size, 0, preview=True,
                  choices=choices, offsets=offsets, primary=primary)


def init_worker(metadata):
    cv2.setNumThreads(1)
    global worker_metadata, worker_config
    worker_metadata = metadata
    worker_config = load_config()


def process_page_task(page, candidates, output, debug):
    return process_page(page, candidates, worker_metadata, worker_config, output, debug)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", nargs="?", type=Path, default=Path("040-scan-pages"))
    parser.add_argument("--batch", action="append", type=Path, default=[],
                        help="include an additional scan batch (repeatable)")
    parser.add_argument("--dst", type=Path, default=Path(Path(__file__).stem),
                        help="output directory (default: %(default)s)")
    parser.add_argument("--pages", type=PageFilter, default=PageFilter("all"),
                        help="page selection, e.g. 3,8-12")
    parser.add_argument("--debug", action="store_true",
                        help="explain per-page results and write intermediate files under DST/debug")
    args = parser.parse_args()

    config = load_config()
    pages = find_best_scans.discover_sources(args.src)
    for batch in args.batch:
        for page, path in find_best_scans.page_images(batch):
            pages.setdefault(page, []).append(path)
    pages = {page: sorted({path.resolve() for path in paths})
             for page, paths in sorted(pages.items()) if args.pages(page)}
    if not pages:
        parser.error("no scans found for the selected pages")
    directories = {path.parent for paths in pages.values() for path in paths}
    if args.dst.resolve() in directories:
        parser.error("output directory must differ from the scan batches")
    outputs = {page: args.dst / filename_of_page(page, config) for page in pages}
    for page, output in outputs.items():
        if not output.is_file():
            break
        output_mtime = output.stat().st_mtime_ns
        if any(path.stat().st_mtime_ns > output_mtime for path in pages[page]):
            break
    else:
        print("nothing to do")
        return 0

    metadata = {}
    for directory in sorted(directories):
        path = directory / "config.json"
        if path.exists():
            metadata[directory] = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(metadata[directory], dict):
                parser.error(f"expected an object in {path}")
        else:
            if args.debug:
                tqdm.write(f"{directory}: config.json missing, using the book's orientation and DPI")
            metadata[directory] = {}
    args.dst.mkdir(parents=True, exist_ok=True)
    num_workers = psutil.cpu_count(logical=False) or 1
    # Spawn gives NumPy and its math libraries the thread limits before import.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    failed = False
    executor_kwargs = dict(
        max_workers=num_workers,
        mp_context=get_context("spawn"),
        initializer=init_worker,
        initargs=(metadata,),
    )
    tqdm_kwargs = dict(
        total=len(pages),
        ncols=80,
        unit="page",
    )
    with (
        ProcessPoolExecutor(**executor_kwargs) as executor,
        tqdm(**tqdm_kwargs) as progress,
    ):
        futures = {}
        for page, candidates in pages.items():
            output = outputs[page]
            debug = args.dst / "debug" / output.stem if args.debug else None
            futures[executor.submit(process_page_task, page, candidates, output, debug)] = page
        for future in as_completed(futures):
            try:
                messages = future.result()
            except (ValueError, RuntimeError, cv2.error, OSError) as exc:
                progress.write(f"Page {futures[future]} failed: {exc}", file=progress.fp)
                failed = True
            else:
                if messages:
                    progress.write("\n".join(messages), file=progress.fp)
            progress.update(1)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

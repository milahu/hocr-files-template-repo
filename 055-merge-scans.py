#!/usr/bin/env python3
"""Register repeated scans and render the finished pages for PDF and OCR."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import importlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import psutil
from tqdm import tqdm

from _shared import PageFilter, filename_of_page, load_config


EDGES = ("top", "right", "bottom", "left")
PREVIEW_LIMIT = 1800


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


def page_corners(gray, cropped_edge, dims, borders):
    """Fit visible paper edges, using the scan boundary for clipped edges."""
    h, w = gray.shape
    edge_ids = [getattr(borders, f"EDGE_{edge.upper()}") for edge in EDGES]
    boundaries = [(1, 0, 0, 0), (0, 1, w - 1, 0),
                  (1, 0, 0, h - 1), (0, 1, 0, 0)]
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # A second mask allows dark full-bleed artwork against the gray backing.
    masks = (bright, cv2.inRange(gray, 0, 79))
    kernel = np.ones((5, 5), np.uint8)
    masks = [cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) for mask in masks]
    curves = {}
    lines = []
    for index, (edge, edge_id, boundary) in enumerate(zip(EDGES, edge_ids, boundaries)):
        if edge == cropped_edge:
            lines.append(boundary)
            continue
        horizontal = index % 2 == 0
        depth, length = (h, w) if horizontal else (w, h)
        expected = dims[1 if horizontal else 0]
        search = min(depth // 3, max(round(depth * .08), round(depth - .94 * expected)))
        axis = 0 if horizontal else 1
        candidates = []
        for mask in masks:
            points = borders.detect_edge_points(gray, mask, edge_id, max(4, search))
            points = points.reshape(-1, 2)
            points = points[(points[:, axis] > .10 * length) &
                            (points[:, axis] < .90 * length)]
            line = borders.fit_line_ransac_or_none(points)
            if line is None or abs(line[1 if horizontal else 0]) > .20:
                continue
            vx, vy, x0, y0 = line
            distances = abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx)
            inliers = points[distances < max(5, depth * .003)]
            if len(inliers) >= .25 * length:
                candidates.append((len(inliers), line, inliers))
        if candidates:
            _, line, points = max(candidates, key=lambda item: item[0])
            lines.append(line)
            curves[edge_id] = points
        else:
            lines.append(boundary)

    corners = np.float32([borders.intersect_lines(lines[i - 1], lines[i])
                          for i in range(4)])
    width, height = (np.linalg.norm(corners[1] - corners[0]),
                     np.linalg.norm(corners[3] - corners[0]))
    if (not cv2.isContourConvex(corners) or
            any(not .80 <= measured / expected <= 1.14
                for measured, expected in zip((width, height), dims))):
        raise ValueError(f"edge detection found implausible paper size {width:.0f}×{height:.0f}"
                         f" px (expected approximately {dims[0]:.0f}×{dims[1]:.0f})")
    return corners, curves


def prepare(path, page, metadata, config, size, ranking, borders, rotate_crop):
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
    if trimmed.shape[0] >= .95 * float(feed_mm) * dpi / 25.4:
        image = image[:len(trimmed)]
        raw_gray = trimmed
    score = ranking.score_image(path, raw_gray)["score"]
    strength = ranking.vertical_line_strength(raw_gray)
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
    corners, edge_points = page_corners(gray, cropped_edge, dims, borders)
    width, height = size
    rectangle = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(corners, rectangle)
    scale = min(1., PREVIEW_LIMIT / max(size))
    preview_size = tuple(max(2, round(value * scale)) for value in size)
    preview_matrix = np.diag([(preview_size[0] - 1) / (width - 1),
                              (preview_size[1] - 1) / (height - 1), 1.]) @ matrix
    # The preview carries an alpha mask from the existing curved-edge cleanup.
    preview = cv2.warpPerspective(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA),
                                  preview_matrix, preview_size)
    borders.remove_background_outside_page(
        preview, edge_points, np.eye(2, 3), preview_matrix, bool(page % 2), edge,
        transparent=True,
    )
    valid = preview[:, :, 3].copy()
    preview = np.where(valid >= 250, preview[:, :, 0], 255).astype(np.uint8)
    return Scan(path, image, score, feed_axis, streaks, preview, valid,
                np.linalg.inv(preview_matrix), corners)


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


def register(scans):
    """Choose the canonical axes and register each accepted source to them."""
    sift = cv2.SIFT_create(nfeatures=6500)
    features = {}
    for index, scan in enumerate(scans):
        keys, descriptors = sift.detectAndCompute(scan.preview, registration_mask(scan))
        features[index] = np.float32([key.pt for key in keys]), descriptors
    height, width = scans[0].preview.shape
    shape = (width, height)
    selected = {0: (None, None)}
    details = {"x_source": 0, "y_source": 0, "orthogonal": False, "matches": [], "pair_trials": []}
    anchors = [(0, selected[0])]
    for i, vertical in enumerate(scans):
        if vertical.feed_axis != 1:
            continue
        for j, horizontal in enumerate(scans):
            if horizontal.feed_axis != 0:
                continue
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
        if details["orthogonal"]:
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


def render(scans, mappings, size, output_size, translation, angle, preview=False):
    """Sample each original through the composed inverse map, in row strips."""
    width, height = size
    out_w, out_h = output_size
    dtype = np.uint8 if preview else max((scans[i].image.dtype for i in mappings),
                                        key=lambda value: value.itemsize)
    channels = 1 if preview or all(scans[i].image.ndim == 2 for i in mappings) else 3
    maximum = np.iinfo(dtype).max
    shape = (out_h, out_w) if channels == 1 else (out_h, out_w, channels)
    output = np.full(shape, maximum, dtype=dtype)
    picks = np.zeros((out_h, out_w), np.uint16)
    unresolved = 0
    affine = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
    inverse = cv2.invertAffineTransform(affine)
    x = np.arange(out_w, dtype=np.float32)[None, :] - translation[0]
    for start in range(0, out_h, 256):
        stop = min(out_h, start + 256)
        y = np.arange(start, stop, dtype=np.float32)[:, None] - translation[1]
        xx = np.float32(inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2])
        yy = np.float32(inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2])
        inside = (xx >= -.001) & (xx <= width - .999) & (yy >= -.001) & (yy <= height - .999)
        tile = output[start:stop]
        picked = picks[start:stop]
        clean = np.zeros(xx.shape, dtype=bool)
        for index in sorted(mappings):
            scan = scans[index]
            hp, wp = scan.preview.shape
            px, py = xx * ((wp - 1) / (width - 1)), yy * ((hp - 1) / (height - 1))
            coords = [
                np.float32(interpolate(values, *mapping)) if mapping is not None else values
                for values, mapping in zip((px, py), mappings[index])
            ]
            map_x, map_y = coords
            valid = inside & (cv2.remap(scan.valid, map_x, map_y, cv2.INTER_NEAREST) >= 250)
            matrix = scan.preview_to_image
            norm = matrix[2, 0] * map_x + matrix[2, 1] * map_y + matrix[2, 2]
            sx = np.float32((matrix[0, 0] * map_x + matrix[0, 1] * map_y + matrix[0, 2]) / norm)
            sy = np.float32((matrix[1, 0] * map_x + matrix[1, 1] * map_y + matrix[1, 2]) / norm)
            h, w = scan.image.shape[:2]
            valid &= (sx >= -.001) & (sx <= w - .999) & (sy >= -.001) & (sy <= h - .999)
            transverse = sy if scan.feed_axis == 0 else sx
            streak = scan.streaks[np.clip(np.rint(transverse).astype(int), 0, len(scan.streaks) - 1)] > 0
            take = valid & ~clean & (~streak | (picked == 0))
            if not take.any():
                continue
            if preview:
                samples = cv2.remap(scan.preview, map_x, map_y, cv2.INTER_LINEAR)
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


def process_page(page, candidates, metadata, config, output, debug, modules):
    ranking, borders, rotate_crop, level = modules
    target = (round(config.page_width_px), round(config.page_height_px))
    size = (min(target[0], round(config.unbinded_page_width_mm * config.scan_resolution / 25.4)),
            target[1])
    if min(size) < 32:
        raise ValueError("configured paper dimensions are too small")
    scans, rejected = [], {}
    for path in candidates:
        try:
            scans.append(prepare(path, page, metadata[path.parent], config, size,
                                 ranking, borders, rotate_crop))
        except (TypeError, ValueError, RuntimeError, cv2.error) as exc:
            rejected[str(path)] = str(exc)
    if not scans:
        raise ValueError(f"no usable scans: {rejected}")
    scans.sort(key=lambda scan: (scan.score, scan.path))
    mappings, details = register(scans) if len(scans) > 1 else (
        {0: (None, None)}, {"orthogonal": False, "x_source": 0, "y_source": 0, "maps": {0: [None, None]}}
    )
    merge, _, _ = render_preview(scans, mappings)
    angle = content_angle(merge, config, page)
    if config.deskew_fix_page_size_keep_small_pages:
        target = size
    translation = (target[0] - size[0] if page % 2 else 0, (target[1] - size[1]) // 2)
    image, picks, unresolved = render(scans, mappings, size, target, translation, angle)
    if debug:
        details.update(
            page=page, rejected=rejected, angle_degrees=angle, unresolved_streak_pixels=unresolved,
            sources=[{"path": str(scan.path), "score": scan.score, "feed_axis": "xy"[scan.feed_axis],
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
                aligned, _, _ = render_preview(scans, {index: mappings[index]})
                write_image(debug / f"{index:02d}-aligned.png", aligned)
        write_image(debug / "merged-preview.png", merge)
        write_image(debug / "source-index.png", picks)
        write_image(debug / "deskewed-unleveled.png", image)
        (debug / "registration.json").write_text(json.dumps(details, indent=2) + "\n")
    if config.do_level:
        artwork = config.image_pages == "all" or (
            isinstance(config.image_pages, list) and page in config.image_pages
        )
        low, high = ((config.images_lowthresh, config.images_highthresh) if artwork
                     else (config.text_lowthresh, config.text_highthresh))
        image = level.apply_level(image, low, high)
    write_image(output, image, config.cv2_imwrite_params)
    if debug:
        geometry = ("Corrected stretch in both directions." if details["orthogonal"]
                    else "Used one scan as the geometry reference.")
        deskew = f"Straightened text by {abs(angle):.2f}°." if angle else "Kept the text angle."
        streaks = (f"No clean scan covered {unresolved:,} pixels flagged as streaks."
                   if unresolved else "No flagged streak pixels remain.")
        return [
            f"Page {output.stem}. Aligned {len(mappings)} of {len(candidates)} scans. "
            f"{geometry} {deskew} {streaks}",
            *(f"  Could not read or crop {path}: {reason}" for path, reason in rejected.items()),
        ]


def render_preview(scans, mappings):
    # Use the same source priority and validity rules on the reduced images.
    size = scans[0].preview.shape[::-1]
    return render(scans, mappings, size, size, (0, 0), 0, preview=True)


def init_worker(metadata):
    cv2.setNumThreads(1)
    global worker_metadata, worker_config, worker_modules
    worker_metadata = metadata
    worker_config = load_config()
    worker_modules = tuple(importlib.import_module(name) for name in
                           ("045-find-best-scans", "065-remove-page-borders",
                            "060-rotate-crop", "075-level"))


def process_page_task(page, candidates, output, debug):
    return process_page(page, candidates, worker_metadata, worker_config, output, debug, worker_modules)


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

    ranking = importlib.import_module("045-find-best-scans")
    config = load_config()
    pages = ranking.discover_sources(args.src)
    for batch in args.batch:
        for page, path in ranking.page_images(batch):
            pages.setdefault(page, []).append(path)
    pages = {page: sorted({path.resolve() for path in paths})
             for page, paths in sorted(pages.items()) if args.pages(page)}
    if not pages:
        parser.error("no scans found for the selected pages")
    directories = {path.parent for paths in pages.values() for path in paths}
    if args.dst.resolve() in directories:
        parser.error("output directory must differ from the scan batches")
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
            output = args.dst / filename_of_page(page, config)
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

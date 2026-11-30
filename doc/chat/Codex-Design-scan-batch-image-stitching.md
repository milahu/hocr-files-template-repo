# Design scan-batch image stitching

> i have a complex task. i want to join multiple scripts (045-find-best-scans.py + 060-rotate-crop.py + 065-remove-page-borders.py + trash/070-deskew\.py + trash/072-deskew-fix-page-size.py + 075-level.py), and i want to add a feature: stitch together pieces from different scan-batches (produced by 040-scan-pages.py) to remove scanner artifacts (vertical gray lines parallel to the scanner feed direction).
> one part of the complexity of this task is the alignment of the different scan-batches for each scanned page. because each scan batch can have a different config.scan_top_edge (stored in "{scan_batch_dir}/config.json" in the "scan_top_edge" dict key), but that part is trivial because we just have to rotate the image. the hard part is that the document scanner adds non-linear stretching errors along the scanner feed direction (somewhere between -5% and +5%), but we can assume that the scanner does not produce such streching errors orthogonal to the scanner feed direction... so we can use some scan batches for correct X positions, and other scan batches for correct Y positions, and then somehow (magic!) merge all these "pixel clouds" (images) into one final image, where all the streching errors have been removed, and all the gray scanner artifact lines have been removed, and all pages have been cropped to their correct size (currently this is done by the 065 script) and all pages have also been deskewed by their contents (currently this is done by the 070 script) and all pages have been cropped (or expanded) to the correct page size (currently this is done by the 0662 and 072 scripts), .........
>
> and on top of all that complexity, it would be nice to run all this in debug mode, to write all the intermediary results to disk (this is why i started this project as a collection of separate scripts, one script per processing stage, but the problem now is that this task is (or at least seems to me) too complex to implement across multiple scripts.... (also because deskewing each page two times means an unnecessary loss of image quality)

<details><summary>11 previous messages</summary>

> I’ll trace the existing stages and scan-batch format first, then implement a combined path with debug outputs for checking alignment and artifact removal.
>
> <details><summary>Explored a file, a search, 2 lists, ran 7 commands</summary>
>
> - Ran `ls -a
> rg --files | head -100
> git status --short
> find .. -name AGENTS.md -print`
>
> - Ran `ls AGENTS.md ../AGENTS.md .agents
> rg -n '^(def |class |import |from |if __name__)' 045* 060*.py 065*.py 0662*.py trash/07*.py 075*.py _shared.py
> rg -n 'scan_top_edge|page_size|dpi|config.json|scans/' 040-scan-pages.py 000-config.py 045-find-best-scans.py`
>
> - Ran `sed -n '55,105p;289,335p' 045-find-best-scans.py
> sed -n '15,122p' 060-rotate-crop.py
> sed -n '2190,2280p' 065-remove-page-borders.py
> rg -n 'warpAffine|imread|save_image|return |config\.' 065-remove-page-borders.py | tail -95
> sed -n '15,76p' 075-level.py
> sed -n '15,123p' trash/072-deskew-fix-page-size.py
> rg -n 'page_width|page_height|resolution|level|scan_top_edge' _shared.py 040-scan-pages.py 000-config.py
> rg -n 'deskew|rotate' trash/070-deskew.py
> ls -d 040* 075*
> python -c 'import cv2,numpy,PIL,psutil,tqdm; print(cv2.__version__)'`
>
> - Ran `sed -n '120,150p;175,216p;265,300p' _shared.py
> sed -n '1,45p;155,178p' 040-scan-pages.py
> sed -n '1,40p;2860,2930p;3324,3385p;3530,3678p' 065-remove-page-borders.py
> sed -n '87,113p' 075-level.py
> which nix-shell uv
> ls /tmp | head -80`
>
> - Ran `sed -n '150,179p;3070,3305p' 065-remove-page-borders.py
> rg -n 'metadata =|config=' 040-scan-pages.py
> head -90 _shared.py
> ls -ld /tmp/hocr-065-python /tmp/hocr-score-env
> ls /tmp/hocr-score-env/bin /tmp/hocr-065-python
> rg -n '075-level|scan_format|pil_image_save_kwargs' 090-ocr.py 080-img2pdf.sh _shared.py
> rg -n 'def|warp' 065-remove-page-borders.py | grep -E 'warp|process'`
>
> - Ran `sed -n '143,158p' 040-scan-pages.py
> cat /tmp/hocr-065-python /tmp/hocr-score-env
> rg -n 'remove_inside_transparent_strip|ASPECT|cleanup_crop_offset' 065-remove-page-borders.py
> sed -n '1750,1802p' 065-remove-page-borders.py
> sed -n '125,215p' 045-find-best-scans.py
> rg -n 'deskew_|scan_format|pil_image' 000-config.py`
>
> - Ran `sed -n '2300,2400p;2482,2540p;2800,2863p;3304,3327p;3378,3436p' 065-remove-page-borders.py
> sed -n '220,268p' _shared.py
> sed -n '928,1034p' 0662-restore-page-size.py
> ls /tmp/hocr-065-check
> bash /tmp/hocr-065-python -c 'import cv2; print(cv2.__version__)'`
>
> <details><summary>Explored a file, a search, 2 lists</summary>
>
> - Listed files in `hocr-best-scans-test-dir`
> - Read `./000-config.py`
> - Searched for `045-find|075-level` in `readme.md`
> - Listed files in `060-rotate-crop`
>
> </details>
>
> </details>
>
> The batch metadata records feed orientation and DPI. I’ll use the across-feed X coordinates from top- or bottom-fed scans and the across-feed Y coordinates from side-fed scans. The pipeline will use matched page features to estimate the remaining stretch, then apply alignment and content deskew together when sampling the originals.
>
> <details><summary>Edited 3 files, ran 13 commands</summary>
>
> - Ran `sed -n '604,685p;154,174p;1636,1677p' 065-remove-page-borders.py
> sed -n '102,126p' 045-find-best-scans.py
> sed -n '125,155p' 060-rotate-crop.py
> ls -d /media/ZYDFB0M9_24TB/root/home/user/src/milahu/wolfgang-eggert-angriff-der-falken-2002/040* | head`
> - Wrote `./045-find-best-scans.py` (+14 -7)
> - Wrote `./060-rotate-crop.py` (+1 -1)
> - Ran `sed -n '2280,2315p;248,266p;1677,1712p;1920,1955p' 065-remove-page-borders.py
> sed -n '450,575p;824,840p' _shared.py
> rg -n 'def main|dst.mkdir' 060-rotate-crop.py
> git diff --stat`
> - Ran `cat > 055-process-scans.py <<'PY'
> #!/usr/bin/env python3
> """Register repeated scans and render the finished pages for PDF and OCR."""
>
> import argparse
> from dataclasses import dataclass
> import importlib
> import json
> from pathlib import Path
> from tempfile import NamedTemporaryFile
>
> import cv2
> import numpy as np
>
> from _shared import PageFilter, filename_of_page, load_config
>
>
> EDGES = ("top", "right", "bottom", "left")
> PREVIEW_LIMIT = 1800
>
>
> def gray8(image):
>     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
>     if gray.dtype == np.uint16:
>         return (gray / 257).astype(np.uint8)
>     return gray
>
>
> def orient(array, edge, page):
>     turns = {"top": 0, "bottom": 2, "inside": 1, "outside": -1}[edge]
>     if edge in ("inside", "outside") and page % 2 == 0:
>         turns = -turns
>     return np.ascontiguousarray(np.rot90(array, turns))
>
>
> @dataclass
> class Scan:
>     path: Path
>     image: np.ndarray
>     score: float
>     feed_axis: int
>     streaks: np.ndarray
>     preview: np.ndarray
>     valid: np.ndarray
>     to_image: np.ndarray
>     corners: np.ndarray
>
>
> def page_corners(gray, cropped_edge, dims, borders):
>     """Fit visible paper edges, using the scan boundary for clipped edges."""
>     h, w = gray.shape
>     edge_ids = [getattr(borders, f"EDGE_{edge.upper()}") for edge in EDGES]
>     boundaries = [(1, 0, 0, 0), (0, 1, w - 1, 0),
>                   (1, 0, 0, h - 1), (0, 1, 0, 0)]
>     _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
>     # A second mask allows dark full-bleed artwork against the gray backing.
>     masks = (bright, cv2.inRange(gray, 0, 79))
>     kernel = np.ones((5, 5), np.uint8)
>     masks = [cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) for mask in masks]
>     curves = {}
>     lines = []
>     for index, (edge, edge_id, boundary) in enumerate(zip(EDGES, edge_ids, boundaries)):
>         if edge == cropped_edge:
>             lines.append(boundary)
>             continue
>         horizontal = index % 2 == 0
>         depth, length = (h, w) if horizontal else (w, h)
>         expected = dims[1 if horizontal else 0]
>         search = min(depth // 3, max(round(depth * .08), round(depth - .94 * expected)))
>         axis = 0 if horizontal else 1
>         candidates = []
>         for mask in masks:
>             points = borders.detect_edge_points(gray, mask, edge_id, max(4, search))
>             points = points.reshape(-1, 2)
>             points = points[(points[:, axis] > .10 * length) &
>                             (points[:, axis] < .90 * length)]
>             line = borders.fit_line_ransac_or_none(points)
>             if line is None or abs(line[1 if horizontal else 0]) > .20:
>                 continue
>             vx, vy, x0, y0 = line
>             distances = abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx)
>             inliers = points[distances < max(5, depth * .003)]
>             if len(inliers) >= .25 * length:
>                 candidates.append((len(inliers), line, inliers))
>         if candidates:
>             _, line, points = max(candidates, key=lambda item: item[0])
>             lines.append(line)
>             curves[edge_id] = points
>         else:
>             lines.append(boundary)
>
>     corners = np.float32([borders.intersect_lines(lines[i - 1], lines[i])
>                           for i in range(4)])
>     width, height = (np.linalg.norm(corners[1] - corners[0]),
>                      np.linalg.norm(corners[3] - corners[0]))
>     if (not cv2.isContourConvex(corners) or
>             any(not .80 <= measured / expected <= 1.14
>                 for measured, expected in zip((width, height), dims))):
>         raise ValueError(f"edge detection found implausible paper size {width:.0f}×{height:.0f}"
>                          f" px (expected approximately {dims[0]:.0f}×{dims[1]:.0f})")
>     return corners, curves
>
>
> def prepare(path, page, metadata, config, size, ranking, borders, rotate_crop):
>     edge = metadata.get("scan_top_edge", config.scan_top_edge)
>     dpi = float(metadata.get("scan_resolution", config.scan_resolution))
>     if edge not in ("inside", "outside", "top", "bottom") or not np.isfinite(dpi) or dpi <= 0:
>         raise ValueError(f"invalid scan orientation or resolution in {path.parent}")
>     image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
>     if image is None or image.dtype not in (np.uint8, np.uint16):
>         raise ValueError("expected a readable 8-bit or 16-bit scan")
>     if image.ndim == 3 and image.shape[2] == 4:
>         max_value = np.iinfo(image.dtype).max
>         alpha = image[:, :, 3].astype(np.float32) / max_value
>         image = (image[:, :, :3] * alpha[:, :, None] +
>                  max_value * (1 - alpha[:, :, None])).astype(image.dtype)
>     image = rotate_crop.remove_bottom_white_rectangle(image)
>     raw_gray = gray8(image)
>     score = ranking.score_image(path, raw_gray)["score"]
>     strength = ranking.vertical_line_strength(raw_gray)
>     # Widen the mask to cover the interpolation footprint around a streak.
>     streaks = cv2.dilate(np.uint8(strength[None, :] >= 4), np.ones((1, 5), np.uint8))
>     feed_axis = 0 if edge in ("inside", "outside") else 1
>     streaks = orient(streaks, edge, page).ravel()
>     image = orient(image, edge, page)
>     if config.do_crop and edge == config.scan_top_edge and dpi == config.scan_resolution:
>         left, top, right, bottom = config.crop_odd_box if page % 2 else config.crop_even_box
>         image = image[top:bottom, left:right]
>         streaks = streaks[top:bottom] if feed_axis == 0 else streaks[left:right]
>     if image.size == 0 or min(image.shape[:2]) < 32:
>         raise ValueError("empty or undersized scan after cropping")
>
>     cropped_edge = edge
>     if edge in ("inside", "outside"):
>         cropped_edge = "left" if (edge == "inside") == bool(page % 2) else "right"
>     dims = (float(metadata.get("unbinded_page_width_mm", config.unbinded_page_width_mm)) * dpi / 25.4,
>             float(metadata.get("page_height_mm", config.page_height_mm)) * dpi / 25.4)
>     gray = gray8(image)
>     corners, edge_points = page_corners(gray, cropped_edge, dims, borders)
>     width, height = size
>     rectangle = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
>     matrix = cv2.getPerspectiveTransform(corners, rectangle)
>     scale = min(1., PREVIEW_LIMIT / max(size))
>     preview_size = tuple(max(2, round(value * scale)) for value in size)
>     preview_matrix = np.diag([(preview_size[0] - 1) / (width - 1),
>                               (preview_size[1] - 1) / (height - 1), 1.]) @ matrix
>     # The preview carries an alpha mask from the existing curved-edge cleanup.
>     preview = cv2.warpPerspective(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA),
>                                   preview_matrix, preview_size)
>     borders.remove_background_outside_page(
>         preview, edge_points, np.eye(2, 3), preview_matrix, bool(page % 2), edge,
>         transparent=True,
>     )
>     valid = preview[:, :, 3].copy()
>     preview = np.where(valid >= 250, preview[:, :, 0], 255).astype(np.uint8)
>     return Scan(path, image, score, feed_axis, streaks, preview, valid,
>                 np.linalg.inv(matrix), corners)
>
>
> def matched_points(first, second):
>     """Return mutually distinctive corresponding features in preview pixels."""
>     points_a, desc_a = first
>     points_b, desc_b = second
>     if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
>         raise ValueError("too few page features")
>     matcher = cv2.BFMatcher(cv2.NORM_L2)
>     forward, reverse = (matcher.knnMatch(desc_a, desc_b, k=2),
>                         matcher.knnMatch(desc_b, desc_a, k=2))
>     back = {best.queryIdx: best.trainIdx for best, other in reverse
>             if best.distance < .76 * other.distance}
>     pairs = [(best.queryIdx, best.trainIdx) for best, other in forward
>              if best.distance < .76 * other.distance and back.get(best.trainIdx) == best.queryIdx]
>     if len(pairs) < 16:
>         raise ValueError(f"only {len(pairs)} distinctive feature matches")
>     a, b = np.array(pairs).T
>     return points_a[a], points_b[b]
>
>
> def interpolate(values, knots, targets):
>     """Interpolate, extending the end segments outside the matched interval."""
>     clip = np.clip(values, knots[0], knots[-1])
>     result = np.interp(clip, knots, targets)
>     left = min(1.08, max(.92, (targets[1] - targets[0]) / (knots[1] - knots[0])))
>     right = min(1.08, max(.92, (targets[-1] - targets[-2]) / (knots[-1] - knots[-2])))
>     result += left * np.minimum(values - knots[0], 0)
>     result += right * np.maximum(values - knots[-1], 0)
>     return result
>
>
> def axis_map(source, target, length):
>     """Estimate a smooth, monotone displacement from distributed feature matches."""
>     knots, mapped = [], []
>     for indices in np.array_split(np.argsort(source), min(28, len(source) // 5)):
>         x = np.median(source[indices])
>         if knots and x - knots[-1] < 2:
>             continue
>         knots.append(x)
>         mapped.append(x + np.median((target - source)[indices]))
>     knots, mapped = np.array(knots), np.array(mapped)
>     if len(knots) < 3 or knots[-1] - knots[0] < .38 * length:
>         raise ValueError("features cover too little of one axis")
>     slopes = np.diff(mapped) / np.diff(knots)
>     if np.any((slopes < .80) | (slopes > 1.20)):
>         raise ValueError("feature matches imply implausible local stretch")
>     return knots, mapped
>
>
> def fit_maps(reference, moving, shape):
>     # Clip gross false matches before fitting local displacements.
>     nearby = np.all(abs(reference - moving) < .12 * np.array(shape), axis=1)
>     reference, moving = reference[nearby], moving[nearby]
>     if len(reference) < 16:
>         raise ValueError("too few features near their expected positions")
>     maps = tuple(axis_map(reference[:, axis], moving[:, axis], length)
>                  for axis, length in enumerate(shape))
>     residual = np.column_stack([
>         interpolate(reference[:, axis], *mapping) - moving[:, axis]
>         for axis, mapping in enumerate(maps)
>     ])
>     error = float(np.percentile(np.linalg.norm(residual, axis=1), 90))
>     if error > 2.0:
>         raise ValueError(f"90th percentile registration error is {error:.2f} preview pixels")
>     return maps, error
>
>
> def register(scans):
>     """Choose the canonical axes and register each accepted source to them."""
>     sift = cv2.SIFT_create(nfeatures=6500)
>     features = {}
>     for index, scan in enumerate(scans):
>         keys, descriptors = sift.detectAndCompute(scan.preview, scan.valid)
>         features[index] = np.float32([key.pt for key in keys]), descriptors
>     height, width = scans[0].preview.shape
>     shape = (width, height)
>     selected = {0: (None, None)}
>     details = {"x_source": 0, "y_source": 0, "orthogonal": False, "matches": [], "pair_trials": []}
>     anchors = [(0, selected[0])]
>     for i, vertical in enumerate(scans):
>         if vertical.feed_axis != 1:
>             continue
>         for j, horizontal in enumerate(scans):
>             if horizontal.feed_axis != 0:
>                 continue
>             try:
>                 a, b = matched_points(features[i], features[j])
>                 # The horizontal coordinate comes from the vertical-fed scan
>                 # and the vertical coordinate comes from the horizontal-fed scan.
>                 canonical = np.column_stack((a[:, 0], b[:, 1]))
>                 maps_a, error_a = fit_maps(canonical, a, shape)
>                 maps_b, error_b = fit_maps(canonical, b, shape)
>             except ValueError as exc:
>                 details["pair_trials"].append({"sources": [i, j], "rejected": str(exc)})
>                 continue
>             selected = {i: (None, maps_a[1]), j: (maps_b[0], None)}
>             anchors = list(selected.items())
>             details.update(x_source=i, y_source=j, orthogonal=True)
>             details["matches"].append({"sources": [i, j], "count": len(a),
>                                        "error_px": [error_a, error_b]})
>             break
>         if details["orthogonal"]:
>             break
>
>     for index in range(len(scans)):
>         if index in selected:
>             continue
>         for anchor, mappings in anchors:
>             try:
>                 a, b = matched_points(features[anchor], features[index])
>                 for axis, mapping in enumerate(mappings):
>                     if mapping is not None:
>                         a[:, axis] = interpolate(a[:, axis], *mapping[::-1])
>                 maps, error = fit_maps(a, b, shape)
>             except ValueError as exc:
>                 details["matches"].append({"sources": [anchor, index], "rejected": str(exc)})
>                 continue
>             selected[index] = maps
>             details["matches"].append({"sources": [anchor, index], "count": len(a),
>                                        "error_px": error})
>             break
>     details["maps"] = {
>         index: [None if axis is None else [part.tolist() for part in axis] for axis in mapping]
>         for index, mapping in selected.items()
>     }
>     return selected, details
> PY`
> - Ran `cat >> 055-process-scans.py <<'PY'
>
>
> def render(scans, mappings, size, output_size, translation, angle, preview=False):
>     """Sample each original through the composed inverse map, in row strips."""
>     width, height = size
>     out_w, out_h = output_size
>     first = scans[min(mappings)].image
>     dtype = np.uint8 if preview else max((scans[i].image.dtype for i in mappings),
>                                         key=lambda value: value.itemsize)
>     channels = 1 if preview or all(scans[i].image.ndim == 2 for i in mappings) else 3
>     maximum = np.iinfo(dtype).max
>     shape = (out_h, out_w) if channels == 1 else (out_h, out_w, channels)
>     output = np.full(shape, maximum, dtype=dtype)
>     picks = np.zeros((out_h, out_w), np.uint16)
>     unresolved = 0
>     affine = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
>     inverse = cv2.invertAffineTransform(affine)
>     x = np.arange(out_w, dtype=np.float32)[None, :] - translation[0]
>     for start in range(0, out_h, 256):
>         stop = min(out_h, start + 256)
>         y = np.arange(start, stop, dtype=np.float32)[:, None] - translation[1]
>         xx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
>         yy = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
>         inside = (xx >= -.001) & (xx <= width - .999) & (yy >= -.001) & (yy <= height - .999)
>         tile = output[start:stop]
>         picked = picks[start:stop]
>         clean = np.zeros(xx.shape, dtype=bool)
>         for index in sorted(mappings):
>             scan = scans[index]
>             hp, wp = scan.preview.shape
>             px, py = xx * ((wp - 1) / (width - 1)), yy * ((hp - 1) / (height - 1))
>             coords = [
>                 np.float32(interpolate(values, *mapping)) if mapping is not None else values
>                 for values, mapping in zip((px, py), mappings[index])
>             ]
>             map_x, map_y = coords
>             valid = inside & (cv2.remap(scan.valid, map_x, map_y, cv2.INTER_NEAREST) >= 250)
>             matrix = scan.to_image
>             u, v = map_x * ((width - 1) / (wp - 1)), map_y * ((height - 1) / (hp - 1))
>             norm = matrix[2, 0] * u + matrix[2, 1] * v + matrix[2, 2]
>             sx = np.float32((matrix[0, 0] * u + matrix[0, 1] * v + matrix[0, 2]) / norm)
>             sy = np.float32((matrix[1, 0] * u + matrix[1, 1] * v + matrix[1, 2]) / norm)
>             h, w = scan.image.shape[:2]
>             valid &= (sx >= -.001) & (sx <= w - .999) & (sy >= -.001) & (sy <= h - .999)
>             transverse = sy if scan.feed_axis == 0 else sx
>             streak = scan.streaks[np.clip(np.rint(transverse).astype(int), 0, len(scan.streaks) - 1)] > 0
>             take = valid & ~clean & (~streak | (picked == 0))
>             if not take.any():
>                 continue
>             if preview:
>                 samples = cv2.remap(scan.preview, map_x, map_y, cv2.INTER_LINEAR)
>             else:
>                 samples = cv2.remap(scan.image, sx, sy, cv2.INTER_LINEAR,
>                                     borderMode=cv2.BORDER_REPLICATE)
>                 if channels == 3 and samples.ndim == 2:
>                     samples = cv2.cvtColor(samples, cv2.COLOR_GRAY2BGR)
>                 if samples.dtype != dtype:
>                     samples = samples.astype(dtype) * 257
>             tile[take] = samples[take]
>             picked[take] = index + 1
>             clean[take] = ~streak[take]
>         unresolved += int(np.count_nonzero((picked > 0) & ~clean))
>     return output, picks, unresolved
>
>
> def content_angle(gray, config, page):
>     lightness = gray.mean() / 255
>     if (page in config.deskew_ignore_pages or
>             lightness >= config.deskew_white_lightness_threshold or
>             lightness <= config.deskew_black_lightness_threshold):
>         return 0.
>     h, w = gray.shape
>     border_y, border_x = max(1, h // 20), max(1, w // 20)
>     inner = gray[border_y:-border_y, border_x:-border_x]
>     if lightness < config.deskew_dark_lightness_threshold:
>         inner = 255 - inner
>     _, ink = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
>     ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, max(3, w // 120)), np.uint8))
>     lines = cv2.HoughLinesP(ink, 1, np.pi / 1800, threshold=max(25, w // 16),
>                            minLineLength=max(25, w // 10), maxLineGap=max(2, w // 80))
>     if lines is None:
>         return 0.
>     dx, dy = (lines[:, 0, 2:] - lines[:, 0, :2]).T
>     angles = np.degrees(np.arctan2(dy, dx))
>     angles = (angles + 90) % 180 - 90
>     keep = abs(angles) <= 6
>     if np.count_nonzero(keep) < 4:
>         return 0.
>     order = np.argsort(angles[keep])
>     angle, weights = angles[keep][order], np.hypot(dx, dy)[keep][order]
>     median = angle[np.searchsorted(np.cumsum(weights), weights.sum() / 2)]
>     if weights[abs(angle - median) < .5].sum() < .65 * weights.sum():
>         return 0.
>     return float(median) if abs(median) >= .05 else 0.
>
>
> def write_image(path, image, params=()):
>     # An interrupted run leaves any previous completed page intact.
>     with NamedTemporaryFile(dir=path.parent, suffix=path.suffix) as temp:
>         if not cv2.imwrite(temp.name, image, params):
>             raise RuntimeError(f"cannot write {path}")
>         Path(temp.name).replace(path)
>
>
> def process_page(page, candidates, metadata, config, output, debug, modules):
>     ranking, borders, rotate_crop, level = modules
>     target = (round(config.page_width_px), round(config.page_height_px))
>     size = (min(target[0], round(config.unbinded_page_width_mm * config.scan_resolution / 25.4)),
>             target[1])
>     if min(size) < 32:
>         raise ValueError("configured paper dimensions are too small")
>     scans, rejected = [], {}
>     for path in candidates:
>         try:
>             scans.append(prepare(path, page, metadata[path.parent], config, size,
>                                  ranking, borders, rotate_crop))
>         except (ValueError, RuntimeError, cv2.error) as exc:
>             rejected[str(path)] = str(exc)
>     if not scans:
>         raise ValueError(f"no usable scans: {rejected}")
>     scans.sort(key=lambda scan: (scan.score, scan.path))
>     mappings, details = register(scans) if len(scans) > 1 else (
>         {0: (None, None)}, {"orthogonal": False, "x_source": 0, "y_source": 0, "maps": {0: [None, None]}}
>     )
>     preview_size = scans[0].preview.shape[::-1]
>     merge, _, _ = render(scans, mappings, size, preview_size, (0, 0), 0, preview=True) if size == preview_size else (
>         render_preview(scans, mappings)
>     )
>     angle = content_angle(merge, config, page)
>     if config.deskew_fix_page_size_keep_small_pages:
>         target = size
>     translation = (target[0] - size[0] if page % 2 else 0, (target[1] - size[1]) // 2)
>     image, picks, unresolved = render(scans, mappings, size, target, translation, angle)
>     details.update(
>         page=page, rejected=rejected, angle_degrees=angle, unresolved_streak_pixels=unresolved,
>         sources=[{"path": str(scan.path), "score": scan.score, "feed_axis": "xy"[scan.feed_axis],
>                   "masked_columns": int(scan.streaks.sum()), "corners": scan.corners.tolist(),
>                   "pixels_used": int(np.count_nonzero(picks == index + 1))}
>                  for index, scan in enumerate(scans)],
>     )
>     if debug:
>         debug.mkdir(parents=True, exist_ok=True)
>         for index, scan in enumerate(scans):
>             write_image(debug / f"{index:02d}-rectified.png", scan.preview)
>             write_image(debug / f"{index:02d}-valid.png", scan.valid)
>             write_image(debug / f"{index:02d}-streaks.png", scan.streaks[None, :] * 255)
>         write_image(debug / "merged-preview.png", merge)
>         write_image(debug / "source-index.png", picks)
>         write_image(debug / "deskewed-unleveled.png", image)
>         (debug / "registration.json").write_text(json.dumps(details, indent=2) + "\n")
>     if config.do_level:
>         artwork = config.image_pages == "all" or (
>             isinstance(config.image_pages, list) and page in config.image_pages
>         )
>         low, high = ((config.images_lowthresh, config.images_highthresh) if artwork
>                      else (config.text_lowthresh, config.text_highthresh))
>         image = level.apply_level(image, low, high)
>     write_image(output, image, config.cv2_imwrite_params)
>     mode = "orthogonal" if details["orthogonal"] else "reference geometry"
>     print(f"{output.name}: {len(mappings)}/{len(candidates)} scans, {mode}, "
>           f"deskew {angle:+.2f}°, {unresolved} pixels with no clean streak replacement", flush=True)
>     for path, reason in rejected.items():
>         print(f"  skipped {path}: {reason}", flush=True)
>
>
> def render_preview(scans, mappings):
>     # Use the same source priority and validity rules on the reduced images.
>     size = scans[0].preview.shape[::-1]
>     return render(scans, mappings, size, size, (0, 0), 0, preview=True)
>
>
> def main():
>     parser = argparse.ArgumentParser(description=__doc__)
>     parser.add_argument("src", nargs="?", type=Path, default=Path("040-scan-pages"))
>     parser.add_argument("--batch", action="append", type=Path, default=[],
>                         help="include an additional scan batch (repeatable)")
>     parser.add_argument("--dst", type=Path, default=Path("075-level"))
>     parser.add_argument("--pages", type=PageFilter, default=PageFilter("all"),
>                         help="page selection, e.g. 3,8-12")
>     parser.add_argument("--debug", action="store_true", help="write intermediate files under DST/debug")
>     args = parser.parse_args()
>
>     modules = tuple(importlib.import_module(name) for name in
>                     ("045-find-best-scans", "065-remove-page-borders",
>                      "060-rotate-crop", "075-level"))
>     ranking = modules[0]
>     config = load_config()
>     pages = ranking.discover_sources(args.src)
>     for batch in args.batch:
>         for page, path in ranking.page_images(batch):
>             pages.setdefault(page, []).append(path)
>     pages = {page: sorted({path.resolve() for path in paths})
>              for page, paths in sorted(pages.items()) if args.pages(page)}
>     if not pages:
>         parser.error("no scans found for the selected pages")
>     directories = {path.parent for paths in pages.values() for path in paths}
>     if args.dst.resolve() in directories:
>         parser.error("output directory must differ from the scan batches")
>     metadata = {}
>     for directory in sorted(directories):
>         path = directory / "config.json"
>         if path.exists():
>             metadata[directory] = json.loads(path.read_text(encoding="utf-8"))
>             if not isinstance(metadata[directory], dict):
>                 parser.error(f"expected an object in {path}")
>         else:
>             print(f"{directory}: config.json missing, using the book's orientation and DPI", flush=True)
>             metadata[directory] = {}
>     args.dst.mkdir(parents=True, exist_ok=True)
>     failed = False
>     for page, candidates in pages.items():
>         output = args.dst / filename_of_page(page, config)
>         debug = args.dst / "debug" / output.stem if args.debug else None
>         try:
>             process_page(page, candidates, metadata, config, output, debug, modules)
>         except (ValueError, RuntimeError, cv2.error, OSError) as exc:
>             print(f"page {page}: {exc}", flush=True)
>             failed = True
>     return int(failed)
>
>
> if __name__ == "__main__":
>     raise SystemExit(main())
> PY
> chmod +x 055-process-scans.py
> bash /tmp/hocr-065-python 055-process-scans.py --help`
> - Wrote `./055-process-scans.py` (+11 -10)
> - Ran `base=../wolfgang-eggert-angriff-der-falken-2002/040-scan-pages
> ls "$base" | head -20
> for d in "$base" "$base".tmp.*; do ls "$d/config.json"; done
> sed -n '1,28p' 000-config.py
> git status --short -- 000-config.py 045-find-best-scans.py 060-rotate-crop.py 055-process-scans.py`
> - Ran `check=$(mktemp -d /tmp/hocr-fusion.XXXXXX)
> printf '%s\n' "$check" > /tmp/hocr-fusion-latest
> cp 000-config.py "$check/000-config.py"
> cat >> "$check/000-config.py" <<'PY'
> scan_resolution = 127
> page_width_mm = 124
> unbinded_page_width_mm = 120
> page_height_mm = 180
> do_level = False
> PY
> cat > "$check/generate.py" <<'PY'
> import cv2, json, numpy as np
> from pathlib import Path
> rng=np.random.default_rng(73)
> h,w=900,600
> base=np.full((h,w),246,np.uint8)
> for y in range(38,h-15,27):
>     sentence=' '.join(''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz'),size=int(rng.integers(2,8)))) for _ in range(9))
>     cv2.putText(base,sentence,(24+int(rng.integers(0,18)),y),cv2.FONT_HERSHEY_SIMPLEX,.58,20,1,cv2.LINE_AA)
> M=cv2.getRotationMatrix2D((300,450),-1.5,1)
> base=cv2.warpAffine(base,M,(w,h),borderMode=cv2.BORDER_REPLICATE)
> cv2.imwrite('truth.png',base)
> yy,xx=np.indices((h,w),dtype=np.float32)
> for name,edge,axes in [('main','top',(0,1)),('side','inside',(1,0)),('repeat','bottom',(0,1))]:
>     px=xx+axes[0]*4.5*np.sin(xx/w*2*np.pi)
>     py=yy+axes[1]*6.5*np.sin(yy/h*2*np.pi+(.6 if name=='repeat' else 0))
>     if name=='repeat':
>         py-=axes[1]*6.5*np.sin(.6)
>     page=cv2.remap(base,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
>     if edge=='top':
>         raw=cv2.copyMakeBorder(page,0,29,22,27,cv2.BORDER_CONSTANT,value=125)
>     elif edge=='inside':
>         raw=np.rot90(cv2.copyMakeBorder(page,24,19,0,32,cv2.BORDER_CONSTANT,value=125),-1).copy()
>     else:
>         raw=np.rot90(cv2.copyMakeBorder(page,22,0,23,18,cv2.BORDER_CONSTANT,value=125),2).copy()
>     column={'main':200,'side':250,'repeat':387}[name]
>     raw[:,column:column+2]=np.minimum(raw[:,column:column+2],175)
>     path=Path(name)
>     path.mkdir()
>     (path/'config.json').write_text(json.dumps({'scan_top_edge':edge,'scan_resolution':127}))
>     cv2.imwrite(str(path/'001.tiff'),raw)
> PY
> repo=$PWD
> cd "$check"
> bash /tmp/hocr-065-python generate.py && bash /tmp/hocr-065-python "$repo/055-process-scans.py" main --batch side --batch repeat --debug`
> - Ran `repo=$PWD
> check=$(mktemp -d /tmp/hocr-fusion-real.XXXXXX)
> book=$(realpath ../wolfgang-eggert-angriff-der-falken-2002)
> cp "$book/000-config.py" "$check/"
> cd "$check"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" "$book/040-scan-pages" --pages 20,22 --debug`
> - Wrote `./055-process-scans.py` (+2 -2)
> - Ran `repo=$PWD
> cd "$(cat /tmp/hocr-fusion-latest)"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" main --batch side --batch repeat --debug
> bash /tmp/hocr-065-python -c 'import json; d=json.load(open("075-level/debug/001/registration.json")); print({k:v for k,v in d.items() if k!="maps"})'`
> - Ran `rg -n 'deskew_|do_level|do_crop|image_pages' 000-config.py ../wolfgang-eggert-angriff-der-falken-2002/000-config.py
> git diff -- 000-config.py | head -100
> sed -n '280,324p' _shared.py
> rg -n '045|060|065|OCR|ocr' readme.md | head -30`
> - Ran `python - <<'PY'
> from pathlib import Path
> p=Path('055-process-scans.py')
> s=p.read_text()
> for before,after in {
> 'config.do_crop and':'getattr(config, "do_crop", False) and',
> 'except (ValueError, RuntimeError, cv2.error)':'except (TypeError, ValueError, RuntimeError, cv2.error)',
> 'config.deskew_ignore_pages':'getattr(config, "deskew_ignore_pages", ())',
> 'config.deskew_white_lightness_threshold':'getattr(config, "deskew_white_lightness_threshold", .9995)',
> 'config.deskew_black_lightness_threshold':'getattr(config, "deskew_black_lightness_threshold", .0005)',
> 'config.deskew_dark_lightness_threshold':'getattr(config, "deskew_dark_lightness_threshold", .25)',
> }.items():
>     s=s.replace(before,after)
> p.write_text(s)
> PY
> repo=$PWD
> cd "$(cat /tmp/hocr-fusion-latest)"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" main --batch side --batch repeat --debug
> bash /tmp/hocr-065-python -c 'import json; d=json.load(open("075-level/debug/001/registration.json")); print({k:v for k,v in d.items() if k!="maps"})'`
> - Ran `python - <<'PY'
> from pathlib import Path
> p=Path('055-process-scans.py')
> s=p.read_text()
> start=s.index('    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE')
> stop=s.index('\n\ndef write_image',start)
> s=s[:start]+'''    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(3, w // 3)), np.uint8))
>     yy, xx = np.nonzero(ink & ~rules)
>     if len(xx) < 100 or len(xx) > inner.size * .35:
>         return 0.
>     stride = max(1, len(xx) // 70000)
>     yy, xx = yy[::stride], xx[::stride] - inner.shape[1] / 2
>
>     # Text rows form peaks in the horizontal projection at the right angle.
>     # Measure the profile contrast after light smoothing to reduce binning noise.
>     def contrast(angle):
>         projection = yy - np.tan(np.radians(angle)) * xx
>         profile = np.bincount(np.rint(projection + w).astype(int))
>         smoothed = np.convolve(profile, [.25, .5, .25], mode="same")
>         return float(smoothed @ smoothed)
>
>     coarse = np.linspace(-6, 6, 49)
>     scores = np.array([contrast(angle) for angle in coarse])
>     index = int(scores.argmax())
>     if index in (0, len(coarse) - 1) or scores[index] < 1.025 * scores[24]:
>         return 0.
>     distant = abs(coarse - coarse[index]) >= .75
>     if scores[index] < 1.015 * scores[distant].max():
>         return 0.
>     refined = np.linspace(coarse[index - 1], coarse[index + 1], 11)
>     return float(max(refined, key=contrast))
> '''+s[stop:]
> p.write_text(s)
> PY
> repo=$PWD
> cd "$(cat /tmp/hocr-fusion-latest)"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" main --batch side --batch repeat --debug`
> - Ran `repo=$PWD
> check=$(mktemp -d /tmp/hocr-fusion-real.XXXXXX)
> book=$(realpath ../wolfgang-eggert-angriff-der-falken-2002)
> cp "$book/000-config.py" "$check/"
> cd "$check"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" "$book/040-scan-pages" --pages 20,22 --debug`
> - Ran `sed -n '60,172p;781,864p' 0662-restore-page-size.py
> cat readme.md | head -100
> sed -n '36,60p' 045-find-best-scans.py
> ls -d /tmp/hocr-fusion-real.*`
>
> </details>
>
> The synthetic test combined three scans with different feed directions, stretch, and streak locations. It recovered +1.55° of a known 1.5° skew and found clean replacements for all flagged streak pixels. I’m checking the fallback on real repeat scans that lack batch metadata.
>
> <details><summary>Edited 2 files, ran a command</summary>
>
> - Wrote `./055-process-scans.py` (+24 -1)
> - Wrote `./055-process-scans.py` (+12 -19)
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> from pathlib import Path
> import json
> for path in sorted(Path('/tmp').glob('hocr-fusion-real.*/075-level/debug/*/registration.json')):
>  d=json.loads(path.read_text())
>  print(path, d['matches'])
>  print([(Path(s['path']).parent.name,s['masked_columns'],s['pixels_used']) for s in d['sources']])
> PY
> repo=$PWD
> cd "$(cat /tmp/hocr-fusion-latest)"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" main --batch side --batch repeat --debug`
> - Wrote `./055-process-scans.py` (+16 -8)
> - Wrote `./readme.md` (+32 -0)
>
> </details>
>
> instead of the old "../wolfgang-eggert-angriff-der-falken-2002/" you should use the new "../gary-allen-die-insider-band-2/" as source of example input files
>
> I’ll switch the real-scan check to `../gary-allen-die-insider-band-2/` and look for pages with both feed directions.
>
> <details><summary>Ran 5 commands</summary>
>
> - Ran `book=../gary-allen-die-insider-band-2
> ls -d "$book"/040*
> rg -n 'scan_top_edge|scan_resolution|page_width_mm|page_height_mm|do_crop' "$book/000-config.py"
> for f in "$book"/040*/config.json; do rg -H 'scan_top_edge|scan_resolution|scanned_file_count|first_page' "$f"; done`
> - Ran `repo=$PWD
> book=$(realpath ../gary-allen-die-insider-band-2)
> check=$(mktemp -d /tmp/hocr-gary-allen.XXXXXX)
> printf '%s\n' "$check" > /tmp/hocr-gary-allen-latest
> cp "$book/000-config.py" "$check/"
> cd "$check"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" "$book/040-scan-pages" --pages 3,4,20,100 --debug`
> - Ran `git diff --check
> bash /tmp/hocr-065-python - <<'PY'
> import ast
> from pathlib import Path
> for file in ('055-process-scans.py','045-find-best-scans.py','060-rotate-crop.py'):
>     ast.parse(Path(file).read_text(),filename=file)
> PY
> repo=$PWD
> cd "$(cat /tmp/hocr-fusion-latest)"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" main --batch side --batch repeat --debug && bash /tmp/hocr-065-python - <<'PY'
> import cv2, json, numpy as np
> from pathlib import Path
> d=json.loads(Path('075-level/debug/001/registration.json').read_text())
> assert d['orthogonal'] and len(d['maps']) == 3
> assert d['unresolved_streak_pixels'] == 0
> assert abs(d['angle_degrees'] - 1.5) <= .15
> result=cv2.imread('075-level/001.tiff',0)
> assert result.shape == (900,620)
> truth=cv2.imread('truth.png',0)
> reference=cv2.warpAffine(truth,cv2.getRotationMatrix2D((299.5,449.5), d['angle_degrees'],1),(600,900),borderValue=255)
> core=np.s_[20:-20,20:-20]
> error=lambda a,b:np.mean(abs(a[core].astype(float)-b[core]))
> base=cv2.imread('075-level/debug/001/00-rectified.png',0)
> uncorrected=cv2.warpAffine(base,cv2.getRotationMatrix2D((299.5,449.5),d['angle_degrees'],1),(600,900),borderValue=255)
> print('mean absolute error against known geometry:',error(result[:,20:],reference), 'uncorrected:',error(uncorrected,reference))
> assert error(result[:,20:],reference) < .7*error(uncorrected,reference)
> PY`
> - Ran `check=$(cat /tmp/hocr-gary-allen-latest)
> bash /tmp/hocr-065-python - "$check" <<'PY'
> import sys, json
> from pathlib import Path
> for path in sorted(Path(sys.argv[1]).glob('075-level/debug/*/registration.json')):
>  d=json.loads(path.read_text())
>  print(path.parent.name,d['pair_trials'],d['matches'])
>  for s in d['sources']:
>   print(Path(s['path']).parent.name,s['corners'],s['masked_columns'],s['pixels_used'])
> PY`
> - Ran `check=$(cat /tmp/hocr-gary-allen-latest)
> ls "$check"/075-level
> bash /tmp/hocr-065-python - "$check" <<'PY'
> import cv2,sys
> from pathlib import Path
> p=Path(sys.argv[1])
> out=[]
> for f in sorted((p/'075-level/debug').glob('*/merged-preview.png')):
>  img=cv2.imread(str(f),0)
>  img=cv2.resize(img,(260,365),interpolation=cv2.INTER_AREA)
>  cv2.putText(img,f.parent.name,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.6,130,1)
>  out.append(img)
> if out:
>  cv2.imwrite(str(p/'overview.png'),cv2.hconcat(out))
> PY
> printf '%s/overview.png\n' "$check"`
>
> </details>
>
> Viewed an image
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `sed -n '592,630p;730,781p;1032,1047p' 0662-restore-page-size.py
> rg -n 'cv2\.setNumThreads|075-level' 080-img2pdf.sh
> git status --short -- 055-process-scans.py 045-find-best-scans.py 060-rotate-crop.py readme.md`
> - Ran `check=$(cat /tmp/hocr-gary-allen-latest)
> bash /tmp/hocr-065-python - "$check" <<'PY'
> import cv2, json, sys
> from pathlib import Path
> root = Path(sys.argv[1]) / '075-level'
> assert len(list(root.glob('*.tiff'))) == 4
> for p in sorted(root.glob('*.tiff')):
>     image = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
>     assert image.shape[:2] == (4122,2929)
>     report = json.loads((root/'debug'/p.stem/'registration.json').read_text())
>     assert len(report['sources']) == 5
>     assert all('gary-allen-die-insider-band-2' in source['path'] for source in report['sources'])
>     print(p.name, image.shape, 'registered:', len(report['maps']),
>           'orthogonal:', report['orthogonal'], 'unresolved:', report['unresolved_streak_pixels'])
> PY
> git diff --check
> git status --short -- 055-process-scans.py 045-find-best-scans.py 060-rotate-crop.py readme.md`
>
> </details>
</details>

Implemented [055-process-scans.py](./055-process-scans.py). It reads each batch’s feed orientation and DPI, estimates nonlinear stretch from matched page features, and replaces flagged streaks with pixels from registered scans. It combines alignment, paper cropping, and content deskew into one full-resolution resampling pass, then pads the binding edge with white and applies the configured levels.

I tested all five batches from `../gary-allen-die-insider-band-2/` on pages 3, 4, 20, and 100. All four outputs measured **2929 × 4122 px**. Pages 3, 20, and 100 used both feed axes. Page 4 had too few features spread across the page and fell back to one scan. Some flagged streak pixels remained on all four real pages. [Outputs and debug reports](/tmp/hocr-gary-allen.wnVIjQ/075-level)

A synthetic test with known stretch and skew reduced mean pixel error from **19.83 to 1.87** on an 8-bit scale and found clean replacements for every flagged streak pixel.

Run from the book directory, using the script’s path in the template repo:

```sh
../hocr-files-template-repo/055-process-scans.py --pages 3,4,20,100 --dst /tmp/scan-review --debug
```

The default destination is `075-level`, which the existing PDF and OCR stages already use.

> ok, this seems to work quite good so far! : )
>
> small change requests:
>
> - the script 055-process-scans.py should write its output files to the directory 055-process-scans (to make it consistent with all other scripts)
> - the 055 script produces too little CPU load. most of the time, all my 6 CPU cores are loaded at only about 5% and only in short bursts all my 6 CPU cores are loaded 100%. ideally, the script should run 6 CPU workers in parallel, and each CPU worker should load only one CPU core at 100%. so all the parallel processing is organized at a high level by our python script (600% CPU load with 6 CPU cores), and all the low level workers use serial processing (100% CPU load). like most other scripts in this repo, also the 055 script should use `num_workers = psutil.cpu_count(logical=False) or 1` as the number of parallel workers.
> - like most other scripts in this repo, the 055 script should show a live progress bar with the tqdm library, and only with the "--debug" CLI flag, it should show a more verbose terminal output (also the current output like "025.tiff: 4/5 scans, orthogonal, deskew +0.00°, 9126 pixels with no clean streak replacement" is not very helpful/intuitive/easy-to-understand to my human eyes)

<details><summary>2 previous messages</summary>

> I’ll make page processing parallel, limit OpenCV to one thread per worker, and use tqdm for steady progress. I’ll also update the default output path and check how PDF and OCR find those files.
>
> <details><summary>Edited 2 files, explored a file, 2 searches, ran 8 commands</summary>
>
> - Ran `sed -n '1,35p;409,570p' 055-process-scans.py
> rg -n '075-level|055-process-scans' 080-img2pdf.sh 090-ocr.py readme.md
> sed -n '165,205p' 075-level.py
> git status --short -- 055-process-scans.py 090-ocr.py 080-img2pdf.sh readme.md
> head -25 /tmp/hocr-065-python`
>
> - Ran `head -100 080-img2pdf.sh
> rg -n 'argparse|src_dir|--src|sys.argv' 090-ocr.py
> bash /tmp/hocr-065-python -c 'import importlib.util,numpy as np,psutil; print(importlib.util.find_spec("threadpoolctl"), psutil.cpu_count(logical=False)); np.show_config()'
> rg -n 'DEBUG|print\(' 045-find-best-scans.py 065-remove-page-borders.py | tail -12`
>
> <details><summary>Explored a file, 2 searches</summary>
>
> - Searched for `075-level|055-process-scans|^src` in `062-compress.py`
> - Read `./090-ocr.py`
> - Searched for `075-level`
>
> </details>
>
> - Wrote `./055-process-scans.py` (+69 -27)
>
> - Wrote `./readme.md` (+5 -4)
>
> - Ran `repo=$PWD
> check=$(cat /tmp/hocr-fusion-latest)
> cd "$check"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" main --batch side --batch repeat --debug && test -f 055-process-scans/debug/001/registration.json`
>
> - Ran `git diff --check
> bash /tmp/hocr-065-python 055-process-scans.py --help`
>
> - Ran `repo=$PWD
> book=$(realpath ../gary-allen-die-insider-band-2)
> check=$(mktemp -d /tmp/hocr-parallel-real.XXXXXX)
> cp "$book/000-config.py" "$check/"
> cd "$check"
> bash /tmp/hocr-065-python "$repo/055-process-scans.py" "$book/040-scan-pages" --pages 3,4,20,21,22,100 2>progress.log
> result=$?
> cat progress.log
> ls 055-process-scans
> test "$result" = 0 && test "$(find 055-process-scans -maxdepth 1 -name '*.tiff' | wc -l)" = 6 && ! rg -q 'Page [0-9]|Aligned|failed' progress.log
> printf 'Results at %s\n' "$check"`
>
> - Ran `ps -eo pid,ppid,nlwp,pcpu,args | rg '055-process-scans.py|spawn_main' | cut -c1-220
> git status --short -- 055-process-scans.py readme.md`
>
> - Ran `ls -td /tmp/hocr-parallel-real.*
> rg -n 'Failed|failed|Error|Processing scans' /tmp/hocr-parallel-real.*/progress.log
> git diff -- readme.md | tail -25`
>
> - Wrote `./readme.md` (+4 -3)
>
> - Ran `bash /tmp/hocr-065-python - "$PWD/055-process-scans.py" "$(cat /tmp/hocr-fusion-latest)" <<'PY'
> from pathlib import Path
> from tempfile import TemporaryDirectory
> import os, psutil, shutil, subprocess, sys, time
> script, fixture = sys.argv[1:]
> with TemporaryDirectory(prefix="hocr-worker-test-") as directory:
>     cwd = Path(directory)
>     fixture = Path(fixture)
>     shutil.copy(fixture / '000-config.py', cwd)
>     for name in ('main', 'side', 'repeat'):
>         batch = cwd / name
>         batch.mkdir()
>         shutil.copy(fixture / name / 'config.json', batch)
>         for page in (1, 3, 5, 7, 9, 11):
>             shutil.copy(fixture / name / '001.tiff', batch / f'{page:03}.tiff')
>     with subprocess.Popen([sys.executable, script, 'main', '--batch', 'side', '--batch', 'repeat'],
>                           cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as run:
>         parent = psutil.Process(run.pid)
>         thread_counts = {}
>         while run.poll() is None:
>             for child in parent.children():
>                 try:
>                     if any('spawn_main' in arg for arg in child.cmdline()):
>                         thread_counts[child.pid] = max(thread_counts.get(child.pid, 0), child.num_threads())
>                 except psutil.NoSuchProcess:
>                     pass
>             time.sleep(.15)
>         stdout, stderr = run.communicate()
>     assert run.returncode == 0, stderr.decode()
>     assert not stdout and b'6/6' in stderr and b'Aligned' not in stderr
>     assert len(list((cwd / '055-process-scans').glob('*.tiff'))) == 6
>     assert len(thread_counts) == 6 and set(thread_counts.values()) == {1}, thread_counts
>     print(f'Observed {len(thread_counts)} worker processes, each with one OS thread.')
> PY`
>
> </details>
</details>

Updated `055-process-scans.py` to write to `055-process-scans/` by default and process pages in parallel with one single-threaded worker per physical CPU core.

Normal runs show a live tqdm progress bar and report errors. `--debug` adds plain-language per-page summaries and saves the intermediate images and registration reports.

Verified that six pages from `gary-allen-die-insider-band-2` completed in the new directory. A separate check observed six worker processes with one OS thread each.

Use `--dst 075-level` to write directly to the existing OCR input directory.

> the 055 script (i have renamed the file to `055-merge-scans.py`) produces multiple errors on page 51
>
> apparently, the script failed to correctly align the 5 scans, and then copied pixels between images which were not aligned correctly, so the copied pixels ended up in wrong positions, which is causing visible errors (broken text characters, jagged characters)
>
> ```
> $ ./055-merge-scans.py --debug --pages 51
> Page 051. Aligned 5 of 5 scans. Corrected stretch in both directions. Kept the text angle. No clean scan covered 1,803 pixels flagged as streaks.
> 100%|███████████████████████████████████████████| 1/1 [00:20<00:00, 20.05s/page]
> ```
>
> for inspection, in GIMP, i have loaded the "merged" debug image (`055-merge-scans/debug/051/merged-preview.png`) and all the "aligned" debug images (`055-merge-scans/debug/051/*-aligned.png`) as layers into one image, so i can compare images by toggling the layer visibilities.
>
> for example, in the rectangle from x1=315 to x2=350 and from y1=460 to y2=495, there should be the letter "X". the "aligned" images 1,2,3,4 mostly agree on the position of this letter, but in the "aligned" image 0, the same letter is shifted to the right by about 3 pixels.
>
> now the problem is, the script is using the "aligned" image 0 as the base image, tries to detect scanner artifacts in that base image, and tries to replace broken pixels in the base image with good pixels from other "aligned" images. but since the images are not correctly aligned, the good pixels from the other images are copied to wrong positions, which causes the (many) visual errors i see in the output for page 51.
>
> when i overlay the "aligned" image 0  (with opacity 100%) with the half-transparent "aligned" image 1 (opacity 50%), then it looks like parts of the images have been rotated... these are the "non-linear stretching errors" i tried to describe in my first prompt.
>
> since we are dealing with "images of text", ideally this script should be somewhat "content-aware", so it should try to align the images "character by character", and also when replacing bad pixels, it should copy the good pixels of whole characters, to avoid producing broken characters as it is doing now, because now the "replace pixels" strategy is trying to replace the bad pixels of scanner artifacts, so currently the strategy operates "artifact by artifact", but the "replace pixels" strategy should operate "character by character".

<details><summary>7 previous messages</summary>

> I’ll reproduce page 51 and check the letter “X” area. Then I’ll change the merge so a streak crossing a character triggers a whole-character replacement, with a local alignment check before the donor is used.
>
> <details><summary>Ran 3 commands</summary>
>
> - Ran `ls 055*
> ls ../gary-allen-die-insider-band-2/055*
> rg -n '^def |^class ' 055-*.py
> git status --short | head -55`
> - Ran `sed -n '215,380p;426,493p' 055-merge-scans.py
> ls -l 040-scan-pages* | head -12
> ls 055-merge-scans/debug/051
> python - <<'PY'
> import json
> d=json.load(open('055-merge-scans/debug/051/registration.json'))
> print({k:v for k,v in d.items() if k!='maps'})
> PY`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2 as c,numpy as n
> from pathlib import Path
> p=Path('055-merge-scans/debug/051')
> ims=[]
> for f in [*sorted(p.glob('*-aligned.png')),p/'merged-preview.png']:
>  a=c.imread(str(f),0)
>  print(f.name,a.shape)
>  ims.append(c.resize(a[450:510,300:375],(300,240),interpolation=c.INTER_NEAREST))
> c.imwrite('/tmp/051-old-x.png',c.hconcat(ims))
> PY
> sed -n '1,55p' 055-merge-scans.py
> rg -n '055-process-scans' readme.md`
>
> </details>
>
> Viewed an image
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `cat > /tmp/hocr-local-functions.txt <<'PY'
> def scan_coordinates(scan, mapping, px, py):
>     map_x, map_y = [
>         np.float32(interpolate(values, *axis)) if axis is not None else values
>         for values, axis in zip((px, py), mapping)
>     ]
>     matrix = scan.preview_to_image
>     norm = matrix[2, 0] * map_x + matrix[2, 1] * map_y + matrix[2, 2]
>     sx = np.float32((matrix[0, 0] * map_x + matrix[0, 1] * map_y + matrix[0, 2]) / norm)
>     sy = np.float32((matrix[1, 0] * map_x + matrix[1, 1] * map_y + matrix[1, 2]) / norm)
>     h, w = scan.image.shape[:2]
>     valid = cv2.remap(scan.valid, map_x, map_y, cv2.INTER_NEAREST) >= 250
>     valid &= (sx >= -.001) & (sx <= w - .999) & (sy >= -.001) & (sy <= h - .999)
>     transverse = sy if scan.feed_axis == 0 else sx
>     column = np.clip(np.rint(transverse).astype(int), 0, len(scan.streaks) - 1)
>     return map_x, map_y, sx, sy, valid, scan.streaks[column] > 0
>
>
> def aligned_preview(scan, mapping, xx, yy):
>     x, y, _, _, valid, streak = scan_coordinates(scan, mapping, xx, yy)
>     gray = cv2.remap(scan.preview, x, y, cv2.INTER_LINEAR, borderValue=255)
>     gray[~valid] = 255
>     return gray, valid, streak
>
>
> def text_contrast(gray):
>     # Reduce differences in paper color and weak scanner streaks.
>     return cv2.subtract(cv2.GaussianBlur(gray, (0, 0), 4), gray)
>
>
> def local_offsets(reference, moving, usable, xx, yy):
>     """Find residual shifts in overlapping text patches and blend nearby measurements."""
>     h, w = reference.shape
>     step, radius, search = 24, 23, 6
>     weights = np.zeros(((h - 1) // step + 2, (w - 1) // step + 2), np.float32)
>     shifts = np.zeros((*weights.shape, 2), np.float32)
>     for row, col in np.ndindex(weights.shape):
>         y, x = row * step, col * step
>         margin = radius + search
>         if not (margin <= y < h - margin and margin <= x < w - margin):
>             continue
>         window = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
>         template = reference[window]
>         mask = usable[window]
>         if np.count_nonzero((template > 30) & mask) < 28:
>             continue
>         area = moving[y-margin:y+margin+1, x-margin:x+margin+1]
>         scores = cv2.matchTemplate(area, template, cv2.TM_CCORR_NORMED, mask=np.uint8(mask))
>         scores[~np.isfinite(scores)] = -1
>         _, score, _, (mx, my) = cv2.minMaxLoc(scores)
>         if score < .84 or not (0 < mx < 2 * search and 0 < my < 2 * search):
>             continue
>         others = scores.copy()
>         others[max(0, my-2):my+3, max(0, mx-2):mx+3] = -1
>         if score - others.max() < .025:
>             continue
>
>         def peak(left, center, right):
>             curvature = 2 * (2 * center - left - right)
>             return np.clip((right - left) / max(.0001, curvature), -.5, .5)
>
>         offset_x = mx - search + peak(*scores[my, mx-1:mx+2])
>         offset_y = my - search + peak(*scores[my-1:my+2, mx])
>         weight = (score - .8) ** 2
>         weights[row, col] = weight
>         shifts[row, col] = (offset_x * weight, offset_y * weight)
>     weights = cv2.GaussianBlur(weights, (5, 5), .95)
>     shifts = cv2.GaussianBlur(shifts, (5, 5), .95)
>     # Keep the small grid for full-resolution rendering. Its coordinates
>     # are measured in canonical preview pixels.
>     offsets = shifts / np.maximum(weights[:, :, None], .00001)
>     return offsets, step
>
>
> def shifted(offsets, px, py):
>     grid, step = offsets
>     delta = cv2.remap(grid, px / step, py / step, cv2.INTER_LINEAR,
>                       borderMode=cv2.BORDER_REPLICATE)
>     return px + delta[:, :, 0], py + delta[:, :, 1]
>
>
> def plan_replacements(scans, mappings):
>     """Assign each streak-crossed character region to one validated scan."""
>     primary = min(mappings)
>     yy, xx = np.indices(scans[primary].preview.shape, dtype=np.float32)
>     aligned, offsets, clean, ink = {}, {}, {}, {}
>     footprint = np.ones((3, 3), np.uint8)
>     for index in sorted(mappings):
>         scan, mapping = scans[index], mappings[index]
>         gray, valid, streak = aligned_preview(scan, mapping, xx, yy)
>         contrast = text_contrast(gray)
>         if index == primary:
>             reference = contrast
>             reference_clean = valid & ~streak
>         else:
>             offsets[index] = local_offsets(reference, contrast, reference_clean, xx, yy)
>             gray, valid, streak = aligned_preview(scan, mapping, *shifted(offsets[index], xx, yy))
>             contrast = text_contrast(gray)
>         aligned[index] = gray
>         clean[index] = cv2.erode(np.uint8(valid & ~streak), footprint,
>                                  borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
>         ink[index] = (contrast > 24) & (gray < 206) & valid
>
>     # Include all scans' foreground in the region boundaries so a shifted
>     # donor stroke cannot straddle a seam. A small halo covers antialiasing.
>     union = np.logical_or.reduce(list(ink.values()))
>     count, labels, boxes, _ = cv2.connectedComponentsWithStats(
>         cv2.dilate(np.uint8(union), footprint), connectivity=8,
>     )
>     choices = np.full(count, primary + 1, np.uint16)
>     choices[0] = 0
>     replaced, kept = 0, 0
>     for label, (x, y, w, h, _) in enumerate(boxes[1:], start=1):
>         box = np.s_[y:y+h, x:x+w]
>         region = labels[box] == label
>         if np.all(clean[primary][box][region]):
>             continue
>         # Large connected illustrations stay on one source as well, but
>         # there is no reliable character match for such a region.
>         if w > 130 or h > 95:
>             kept += 1
>             continue
>         trusted = region & clean[primary][box]
>         base_text = ink[primary][box]
>         # Compare shapes only where the reference has no streak. Allow a
>         # one-pixel sampling difference, but reject a misplaced stroke.
>         base_halo = cv2.dilate(np.uint8(base_text), footprint) > 0
>         candidates = []
>         for index in sorted(offsets):
>             if not np.all(clean[index][box][region]):
>                 continue
>             donor_text = ink[index][box] & region
>             known_ink = base_text & trusted
>             if np.count_nonzero(donor_text) < 3:
>                 continue
>             donor_halo = cv2.dilate(np.uint8(donor_text), footprint) > 0
>             misses = np.count_nonzero(known_ink & ~donor_halo)
>             extras = np.count_nonzero(donor_text & trusted & ~base_halo)
>             support = np.count_nonzero(known_ink)
>             if support >= 5 and misses + extras <= max(1, .13 * support):
>                 # Prefer the best photometric agreement on trusted pixels.
>                 compare = trusted & (base_halo | donor_halo)
>                 error = np.mean(cv2.absdiff(aligned[primary][box], aligned[index][box])[compare])
>                 candidates.append((error, index))
>         if candidates:
>             choices[label] = min(candidates)[1] + 1
>             replaced += 1
>         else:
>             kept += 1
>     return choices[labels], offsets, aligned, {"replaced": replaced, "kept": kept}
>
>
> PY
> python - <<'PY'
> from pathlib import Path
> p=Path('055-merge-scans.py')
> s=p.read_text()
> i=s.index('def render(')
> s=s[:i]+Path('/tmp/hocr-local-functions.txt').read_text()+s[i:]
> s=s.replace('def local_offsets(reference, moving, usable, xx, yy):','def local_offsets(reference, moving, usable):')
> s=s.replace('local_offsets(reference, contrast, reference_clean, xx, yy)','local_offsets(reference, contrast, reference_clean)')
> s=s.replace('def render(scans, mappings, size, output_size, translation, angle, preview=False):',
> '''def render(scans, mappings, size, output_size, translation, angle, preview=False,
>            choices=None, offsets=None):''')
> i=s.index('        for index in sorted(mappings):',s.index('def render('))
> j=s.index('            if not take.any():',i)
> s=s[:i]+'''        hp, wp = scans[min(mappings)].preview.shape
>         px = xx * ((wp - 1) / (width - 1))
>         py = yy * ((hp - 1) / (height - 1))
>         owners = cv2.remap(choices, px, py, cv2.INTER_NEAREST) if choices is not None else 0
>         for index in sorted(mappings):
>             scan = scans[index]
>             coords = shifted(offsets[index], px, py) if offsets and index in offsets else (px, py)
>             map_x, map_y, sx, sy, valid, streak = scan_coordinates(scan, mappings[index], *coords)
>             automatic = (owners == 0) & ~clean & (~streak | (picked == 0))
>             take = inside & valid & (automatic | (owners == index + 1))
> '''+s[j:]
> s=s.replace('    merge, _, _ = render_preview(scans, mappings)',
> '''    choices, offsets, aligned, glyphs = plan_replacements(scans, mappings)
>     merge, _, _ = render_preview(scans, mappings, choices, offsets)''')
> s=s.replace('    image, picks, unresolved = render(scans, mappings, size, target, translation, angle)',
> '''    image, picks, unresolved = render(scans, mappings, size, target, translation, angle,
>                                       choices=choices, offsets=offsets)''')
> s=s.replace('page=page, rejected=rejected, angle_degrees=angle, unresolved_streak_pixels=unresolved,',
> '''page=page, rejected=rejected, angle_degrees=angle, unresolved_streak_pixels=unresolved,
>             character_regions=glyphs,''')
> s=s.replace('                aligned, _, _ = render_preview(scans, {index: mappings[index]})\n                write_image(debug / f"{index:02d}-aligned.png", aligned)',
> '''                write_image(debug / f"{index:02d}-aligned.png", aligned[index])''')
> s=s.replace('        write_image(debug / "merged-preview.png", merge)', '''        write_image(debug / "merged-preview.png", merge)
>         write_image(debug / "character-sources.png", choices)''')
> s=s.replace('f"{geometry} {deskew} {streaks}",','f"{geometry} {deskew} {streaks}",\n            f"  Replaced {glyphs[\'replaced\']} whole character regions. "\n            f"Kept {glyphs[\'kept\']} streak-crossed regions on the reference scan.",')
> s=s.replace('f"No clean scan covered {unresolved:,} pixels flagged as streaks."','f"{unresolved:,} flagged streak pixels remain after safe replacements."')
> s=s.replace('def render_preview(scans, mappings):','def render_preview(scans, mappings, choices, offsets):')
> s=s.replace('return render(scans, mappings, size, size, (0, 0), 0, preview=True)',
> '''return render(scans, mappings, size, size, (0, 0), 0, preview=True,
>                   choices=choices, offsets=offsets)''')
> p.write_text(s)
> PY
> bash /tmp/hocr-065-python 055-merge-scans.py --pages 51 --debug --dst /tmp/hocr-glyph-review`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2 as c,numpy as n
> from pathlib import Path
> p=Path('/tmp/hocr-glyph-review/debug/051')
> ims=[]
> for f in [*sorted(p.glob('*-aligned.png')),p/'merged-preview.png']:
>  a=c.imread(str(f),0)
>  ims.append(c.resize(a[450:510,300:375],(300,240),interpolation=c.INTER_NEAREST))
> c.imwrite('/tmp/051-new-x.png',c.hconcat(ims))
> owners=c.imread(str(p/'character-sources.png'),-1)
> for coords in [(315,460,350,495),(318,464,342,492)]:
>  x,y,z,w=coords
>  print(n.unique(owners[y:w,x:z],return_counts=True))
> PY`
>
> </details>
>
> Viewed an image
>
> I reproduced the broken “X” in the old merge. The revised merge takes the entire “X” from one locally aligned scan. I’m checking that questionable donor matches leave the original character intact.
>
> <details><summary>Edited 2 files, ran 4 commands</summary>
>
> - Wrote `./055-merge-scans.py` (+7 -4)
> - Wrote `./readme.md` (+11 -6)
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py --pages 50-52 --debug --dst /tmp/hocr-glyph-final`
> - Ran `ls -d tests 2>/dev/null
> bash /tmp/hocr-065-python - <<'PY'
> import cv2
> import numpy as np
> a=np.zeros((32,32),np.uint8)
> c,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
> cv2.drawContours(a,c,-1,1,cv2.FILLED)
> print(cv2.connectedComponentsWithStats(a,connectivity=8)[0])
> PY
> git diff --check
> git status --short -- 055-merge-scans.py readme.md`
> - Ran `cat > /tmp/check-055-glyph.py <<'PY'
> import importlib
> from pathlib import Path
>
> import cv2
> import numpy as np
>
> merge = importlib.import_module("055-merge-scans")
> height, width = 160, 240
> size = (width, height)
> clean = np.full((height, width), 248, np.uint8)
> for y, line in ((50, "Clear group 7"), (88, "a X h 4 open"), (128, "Check shape")):
>     cv2.putText(clean, line, (38, y), cv2.FONT_HERSHEY_SIMPLEX, .75, 12, 2, cv2.LINE_AA)
> reference = clean.copy()
> reference[77:80] = np.minimum(reference[77:80], 177)
> dirty = np.zeros(height, np.uint8)
> dirty[77:80] = 1
> clear = np.zeros_like(dirty)
> valid = np.full(reference.shape, 255, np.uint8)
>
> def scan(image, streak):
>     return merge.Scan(Path("scan"), image, 0., 0, streak, image, valid, np.eye(3), np.empty((0, 2)))
>
> def shifted(image):
>     return cv2.warpAffine(image, np.float32([[1, 0, -3], [0, 1, 0]]), size, borderValue=248)
>
> mapping = {0: (None, None), 1: (None, None)}
> scans = [scan(reference, dirty), scan(shifted(clean), clear)]
> owners, offsets, aligned, counts = merge.plan_replacements(scans, mapping)
> x_box = np.s_[69:92, 56:74]
> x_ink = clean[x_box] < 90
> assert np.count_nonzero(x_ink) > 35
> assert np.all(owners[x_box][x_ink] == 2), np.unique(owners[x_box][x_ink])
> image, picks, remaining = merge.render(scans, mapping, size, size, (0, 0), 0,
>                                        choices=owners, offsets=offsets)
> assert np.all(picks[x_box][x_ink] == 2)
> assert counts["replaced"] > 0
> bad = clean.copy()
> bad[66:93, 54:75] = 248
> scans = [scan(reference, dirty), scan(shifted(bad), clear)]
> owners, offsets, _, counts = merge.plan_replacements(scans, mapping)
> image, picks, remaining = merge.render(scans, mapping, size, size, (0, 0), 0,
>                                        choices=owners, offsets=offsets)
> assert np.all(picks[x_box][x_ink] == 1), np.unique(picks[x_box][x_ink])
> assert counts["kept"] > 0
> assert np.array_equal(image[x_box][x_ink], reference[x_box][x_ink])
> print("A displaced donor supplied the whole X. A donor missing the X left the reference glyph intact.")
> PY
> PYTHONPATH="$PWD" bash /tmp/hocr-065-python /tmp/check-055-glyph.py
> git diff --stat -- 055-merge-scans.py readme.md`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> from pathlib import Path
> import cv2 as cv
> import numpy as np
> root=Path('/tmp/hocr-glyph-final')
> debug=root/'debug/051'
> old=Path('055-merge-scans/debug/051')
> box=np.s_[460:495,315:350]
> merged=cv.imread(str(debug/'merged-preview.png'),0)[box]
> owners=cv.imread(str(debug/'character-sources.png'),-1)[box]
> foreground=merged<115
> owner_ids=np.unique(owners[foreground])
> assert len(owner_ids)==1 and owner_ids[0] > 1, owner_ids
> owner=int(owner_ids[0])
> donor=cv.imread(str(debug/f'{owner-1:02d}-aligned.png'),0)[box]
> assert np.array_equal(merged[foreground],donor[foreground])
> old_merged=cv.imread(str(old/'merged-preview.png'),0)[box]
> assert not np.array_equal(old_merged[foreground],donor[foreground])
> assert all(cv.imread(str(root/f'{i:03}.tiff'),-1).shape[:2]==(4122,2929) for i in (50,51,52))
> old_picks=cv.imread(str(old/'source-index.png'),-1)
> new_picks=cv.imread(str(debug/'source-index.png'),-1)
> x,y=np.meshgrid(np.arange(315,350),np.arange(460,495))
> full_x=np.rint(x* (2905-1)/(1269-1)+24).astype(int)
> full_y=np.rint(y* (4122-1)/(1800-1)).astype(int)
> print('X foreground sources before:',np.unique(old_picks[full_y[foreground],full_x[foreground]]))
> print('X foreground sources after:',np.unique(new_picks[full_y[foreground],full_x[foreground]]))
> assert np.all(new_picks[full_y[foreground],full_x[foreground]]==owner)
> print('Verified X and neighboring-page dimensions.')
> PY
> git diff --check`
>
> </details>
</details>

Updated `055-merge-scans.py` to refine alignment using nearby text and replace whole character regions when a scanner streak crosses them. A donor must agree with the visible strokes in the reference scan. When no donor passes that check, the script keeps the reference character intact.

I reproduced the broken “X” on page 51 and verified that the old output mixed its strokes from two scans. The revised output takes the entire “X” from one scan. Page 51 replaced 323 character regions and kept 41 streak-crossed regions on the reference scan, so some streaks remain.

I also ran pages 50–52 and checked with a synthetic case that a donor missing the “X” is rejected. [Page 51 output](/tmp/hocr-glyph-final/051.tiff) · [Debug images](/tmp/hocr-glyph-final/debug/051)

> ok, the result is somewhat better, because now the "X" character is no longer broken... but apparently, the script selects a bad donor for good pixels for the "X" character, because (as you already noticed) "some streaks remain"...
> apparently, for the "X" character, the script selects the "aligned" image 3 as donor, where the "X" character also has a "streak" (gray scanner artifact lines) just in a different position.
> in this example, the best donors would be the "aligned" images 1 or 4, where the "X" character has no "streaks" at all, so we could copy the whole "X" character from there and avoid any stitching.
> in other cases, the situation will be more difficult, because a character can have streaks in all aligned images, so we are forced to stitch the character back together from multiple donors...

<details><summary>6 previous messages</summary>

> I’ll compare the donors around the “X” to see why scan 3 passed the streak check. I’ll also add a fallback for characters where every donor has a streak, with extra checks before stitching across a stroke.
>
> <details><summary>Explored 2 files, a list, ran a command</summary>
>
> <details><summary>Explored 2 files, a list</summary>
>
> - Read `./055-merge-scans.py`
> - Read `./045-find-best-scans.py`
> - Listed files in `051`
>
> </details>
>
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2 as c, numpy as n
> from pathlib import Path
> p=Path('/tmp/hocr-glyph-final/debug/051')
> out=[]
> for f in sorted(p.glob('*-aligned.png')):
>  a=c.imread(str(f),0)[435:515,290:385]
>  b=c.convertScaleAbs(n.clip((a.astype(float)-185)*3.6,0,255))
>  out.append(c.resize(b,None,fx=5,fy=5,interpolation=c.INTER_NEAREST))
>  print(f.name,'rows',[(i+435,round(v,1)) for i,v in enumerate(n.median(a[:,:25],axis=1)) if 460<=i+435<495])
> c.imwrite('/tmp/hocr-donor-enhanced.png',c.hconcat(out))
> PY
> sed -n '41,53p;108,168p;317,344p' 055-merge-scans.py`
>
> </details>
>
> Viewed an image
>
> <details><summary>Edited 2 files, ran 7 commands</summary>
>
> - Ran `cat > /tmp/055-local-streaks.txt <<'PY'
> def local_streak_strength(gray, feed_axis):
>     """Measure narrow dark lines on nearby paper at original column resolution."""
>     rows = gray.T if feed_axis == 0 else gray
>     h, w = rows.shape
>     step = max(12, round(h / 96))
>     distance = max(3, round(w * .0018))
>     strength = np.zeros(((h - 1) // step + 1, w), np.float32)
>     for block in range(len(strength)):
>         center = block * step
>         sample = rows[max(0, center - 2 * step):center + 2 * step + 1:2].astype(np.int16)
>         left, middle, right = sample[:, :-2*distance], sample[:, distance:-distance], sample[:, 2*distance:]
>         paper = (middle >= 190) & (left >= 205) & (right >= 205)
>         count = np.count_nonzero(paper, axis=0)
>         dark = np.minimum(left, right) - middle
>         # A weak but persistent line can be absent from the page-wide mask.
>         # Clip outliers so dirt and dither on a few rows carry little weight.
>         mean = np.sum(np.where(paper, np.clip(dark, -12, 24), 0), axis=0) / np.maximum(count, 1)
>         strength[block, distance:-distance] = np.where(count >= max(8, len(sample) // 4), mean, 0)
>     return cv2.dilate(strength, np.ones((1, 5), np.uint8)), step
>
>
> def sampled_streak_strength(scan, sx, sy):
>     if scan.local_streaks is None:
>         return np.zeros(sx.shape, np.float32)
>     field, step = scan.local_streaks
>     along, across = (sx, sy) if scan.feed_axis == 0 else (sy, sx)
>     return cv2.remap(field, across, along / step, cv2.INTER_LINEAR,
>                      borderMode=cv2.BORDER_REPLICATE)
>
>
> PY
> python - <<'PY'
> from pathlib import Path
> p=Path('055-merge-scans.py')
> s=p.read_text().replace('    corners: np.ndarray\n','    corners: np.ndarray\n    local_streaks: tuple[np.ndarray, int] | None = None\n')
> i=s.index('def scan_coordinates')
> s=s[:i]+Path('/tmp/055-local-streaks.txt').read_text()+s[i:]
> s=s.replace('np.linalg.inv(preview_matrix), corners)', 'np.linalg.inv(preview_matrix), corners, local_streak_strength(gray, feed_axis))')
> s=s.replace('def scan_coordinates(scan, mapping, px, py):','def scan_coordinates(scan, mapping, px, py, include_local=False):')
> s=s.replace('    return map_x, map_y, sx, sy, valid, scan.streaks[column] > 0',
> '''    streak = scan.streaks[column] > 0
>     if include_local:
>         strength = sampled_streak_strength(scan, sx, sy)
>         streak |= strength >= LOCAL_STREAK_THRESHOLD
>         return map_x, map_y, sx, sy, valid, streak, strength
>     return map_x, map_y, sx, sy, valid, streak''')
> s=s.replace('PREVIEW_LIMIT = 1800','PREVIEW_LIMIT = 1800\nLOCAL_STREAK_THRESHOLD = 3.0')
> s=s.replace('    x, y, _, _, valid, streak = scan_coordinates(scan, mapping, xx, yy)',
> '''    x, y, _, _, valid, streak, strength = scan_coordinates(scan, mapping, xx, yy, include_local=True)''')
> s=s.replace('    return gray, valid, streak','    return gray, valid, streak, strength')
> s=s.replace('aligned, offsets, clean, ink = {}, {}, {}, {}','aligned, offsets, clean, ink, strengths = {}, {}, {}, {}, {}')
> s=s.replace('gray, valid, streak = aligned_preview','gray, valid, streak, strength = aligned_preview')
> s=s.replace('        aligned[index] = gray','        aligned[index] = gray\n        strengths[index] = strength')
> s=s.replace('candidates.append((error, index))','''risk = float(np.percentile(strengths[index][box][region], 95))
>                 candidates.append((risk, error, index))''')
> s=s.replace('min(candidates)[1] + 1','min(candidates)[2] + 1')
> s=s.replace('return choices[labels], offsets, aligned, {"replaced": replaced, "kept": kept}', 'return choices[labels], offsets, aligned, strengths, {"replaced": replaced, "kept": kept}')
> s=s.replace('choices, offsets, aligned, glyphs = plan_replacements', 'choices, offsets, aligned, strengths, glyphs = plan_replacements')
> s=s.replace('                write_image(debug / f"{index:02d}-aligned.png", aligned[index])',
> '''                write_image(debug / f"{index:02d}-aligned.png", aligned[index])
>                 risk = np.uint8(np.clip(strengths[index] * 16, 0, 255))
>                 write_image(debug / f"{index:02d}-local-streak-strength.png", risk)''')
> s=s.replace('map_x, map_y, sx, sy, valid, streak = scan_coordinates(scan, mappings[index], *coords)',
> '''map_x, map_y, sx, sy, valid, streak, _ = scan_coordinates(
>                 scan, mappings[index], *coords, include_local=True,
>             )''')
> p.write_text(s)
> PY
> bash /tmp/hocr-065-python 055-merge-scans.py --debug --pages 51 --dst /tmp/hocr-streak-probe`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2 as c,numpy as n
> from pathlib import Path
> p=Path('/tmp/hocr-streak-probe/debug/051')
> q=c.imread(str(p/'character-sources.png'),-1)
> g=c.imread(str(p/'merged-preview.png'),0)
> box=n.s_[460:495,315:350]
> fg = g[box]<110
> print('x ownership', n.unique(q[box][fg],return_counts=True))
> r=q[box]>0
> for f in sorted(p.glob('*local-streak*')):
>  a=c.imread(str(f),0)[box]/16
>  print(f.name,n.percentile(a[r],[50,85,90,95,99,100]),n.unravel_index(a.argmax(),a.shape))
> PY`
> - Ran `cat > /tmp/055-stitch-helper.txt <<'PY'
> def stitch_character(region, primary, candidates, clean, ink, aligned, footprint):
>     """Fill dirty portions only where nearby shared strokes support the seam."""
>     owners = np.full(region.shape, primary + 1, np.uint16)
>     missing = region & ~clean[primary]
>     neighborhood = np.ones((7, 7), np.uint8)
>     for _, _, _, index in candidates:
>         offered = missing & clean[index]
>         count, parts = cv2.connectedComponents(np.uint8(offered), connectivity=8)
>         for part in range(1, count):
>             patch = parts == part
>             edge = (cv2.dilate(np.uint8(patch), footprint) > 0) & region & ~patch
>             safe = True
>             for previous_owner in np.unique(owners[edge]):
>                 previous = int(previous_owner) - 1
>                 seam = edge & (owners == previous_owner)
>                 foreground = cv2.dilate(np.uint8(ink[previous] | ink[index]), footprint) > 0
>                 across_ink = seam & foreground
>                 if not across_ink.any():
>                     continue
>                 shared = region & clean[previous] & clean[index] & foreground
>                 delta = cv2.absdiff(aligned[previous], aligned[index])
>                 agrees = shared & (delta <= 30)
>                 disagrees = shared & ((delta > 60) | (ink[previous] != ink[index]))
>                 supported = cv2.dilate(np.uint8(agrees), neighborhood) > 0
>                 conflicts = cv2.dilate(np.uint8(disagrees), footprint) > 0
>                 if np.any(across_ink & (~supported | conflicts)):
>                     safe = False
>                     break
>             if safe:
>                 owners[patch] = index + 1
>                 missing[patch] = False
>     return owners, bool(np.any(region & (owners != primary + 1))), bool(missing.any())
>
>
> PY
> python - <<'PY'
> from pathlib import Path
> p=Path('055-merge-scans.py')
> s=p.read_text()
> i=s.index('def plan_replacements')
> s=s[:i]+Path('/tmp/055-stitch-helper.txt').read_text()+s[i:]
> s=s.replace('"""Assign each streak-crossed character region to one validated scan."""','"""Prefer a clean whole character; validate each seam when patching is needed."""')
> s=s.replace('    replaced, kept = 0, 0','    stitched_regions = []\n    replaced = stitched = kept = remaining = 0')
> i=s.index('        trusted = region & clean[primary][box]')
> j=s.index('\n\ndef render(',i)
> s=s[:i]+'''        clean_region = {index: mask[box] for index, mask in clean.items()}
>         ink_region = {index: mask[box] & region for index, mask in ink.items()}
>         gray_region = {index: gray[box] for index, gray in aligned.items()}
>         base_text = ink_region[primary]
>         base_halo = cv2.dilate(np.uint8(base_text), footprint) > 0
>         whole, partial = [], []
>         for index in sorted(offsets):
>             trusted = region & clean_region[primary] & clean_region[index]
>             donor_text = ink_region[index]
>             known_ink = base_text & trusted
>             if np.count_nonzero(donor_text & clean_region[index]) < 3:
>                 continue
>             # The common clean area must include enough matching strokes to
>             # identify the character, even if both scans have a streak.
>             donor_halo = cv2.dilate(np.uint8(donor_text & clean_region[index]), footprint) > 0
>             misses = np.count_nonzero(known_ink & ~donor_halo)
>             extras = np.count_nonzero(donor_text & trusted & ~base_halo)
>             support = np.count_nonzero(known_ink)
>             if support < 5 or misses + extras > max(1, .13 * support):
>                 continue
>             compare = trusted & (base_halo | donor_halo)
>             error = np.mean(cv2.absdiff(gray_region[primary], gray_region[index])[compare])
>             risk = float(np.percentile(strengths[index][box][region], 95))
>             missing = np.count_nonzero(region & ~clean_region[index])
>             if missing:
>                 repair = np.count_nonzero(region & ~clean_region[primary] & clean_region[index])
>                 if repair:
>                     partial.append((-repair, risk, error, index))
>             else:
>                 whole.append((risk, error, index))
>         if whole:
>             choices[label] = min(whole)[2] + 1
>             replaced += 1
>         else:
>             owners, changed, incomplete = stitch_character(
>                 region, primary, sorted(partial), clean_region, ink_region, gray_region, footprint,
>             )
>             if changed:
>                 stitched_regions.append((box, label, owners))
>                 stitched += 1
>                 remaining += int(incomplete)
>             else:
>                 kept += 1
>     owner_map = choices[labels]
>     for box, label, owners in stitched_regions:
>         region = labels[box] == label
>         owner_map[box][region] = owners[region]
>     return owner_map, offsets, aligned, strengths, {
>         "replaced": replaced, "stitched": stitched, "stitched_with_streaks_remaining": remaining,
>         "kept": kept,
>     }
> '''+s[j:]
> s=s.replace('f"Kept {glyphs[\'kept\']} streak-crossed regions on the reference scan.",','''f"Stitched {glyphs['stitched']} with compatible donors. "
>             f"Kept {glyphs['kept']} streak-crossed regions on the reference scan.",''')
> p.write_text(s)
> PY
> bash /tmp/hocr-065-python 055-merge-scans.py --pages 51,52 --debug --dst /tmp/hocr-streak-final`
> - Ran `sed 's/owners, offsets, aligned, counts/owners, offsets, aligned, _, counts/;s/owners, offsets, _, counts/owners, offsets, _, _, counts/' /tmp/check-055-glyph.py > /tmp/check-055-donor.py
> cat >> /tmp/check-055-donor.py <<'PY'
> # Every scan has a streak. Two donors cover complementary parts of the reference's
> # broad streak, with overlapping clean stroke samples for checking the seam.
> region = np.ones((30, 28), bool)
> glyph = np.full(region.shape, 248, np.uint8)
> cv2.line(glyph, (5, 3), (22, 26), 20, 2)
> cv2.line(glyph, (22, 3), (5, 26), 20, 2)
> clear_masks = {i: region.copy() for i in range(3)}
> clear_masks[0][10:20] = False
> clear_masks[1][17:24] = False
> clear_masks[2][6:13] = False
> images = {i: glyph.copy() for i in range(3)}
> inks = {i: image < 100 for i, image in images.items()}
> candidates = [(-7, 0, 0, 1), (-7, 0, 0, 2)]
> kernel = np.ones((3, 3), np.uint8)
> owners, changed, incomplete = merge.stitch_character(
>     region, 0, candidates, clear_masks, inks, images, kernel)
> assert changed and not incomplete and set(np.unique(owners)) == {1, 2, 3}
> bad = np.roll(glyph, 3, axis=1)
> images[1] = bad
> inks[1] = bad < 100
> owners, changed, incomplete = merge.stitch_character(
>     region, 0, candidates[:1], clear_masks, inks, images, kernel)
> assert not changed and incomplete and np.all(owners == 1)
> # Verify the faint line test works when the artifact is too localized for 045.
> gray = np.full((550, 350), 250, np.uint8)
> gray[135:235, 130] = 243
> rank = importlib.import_module("045-find-best-scans")
> assert rank.vertical_line_strength(gray)[130] < 4
> risk, interval = merge.local_streak_strength(gray, 1)
> assert risk[180//interval, 130] > merge.LOCAL_STREAK_THRESHOLD
> assert risk[180//interval, 143] < merge.LOCAL_STREAK_THRESHOLD
> print("A locally faint line was detected; two partial donors restored an X, and a shifted seam was rejected.")
> PY
> PYTHONPATH="$PWD" bash /tmp/hocr-065-python /tmp/check-055-donor.py
> git diff --check`
> - Ran `sed 's/assert changed and not incomplete and set(np.unique(owners)) == {1, 2, 3}/print(changed,incomplete,np.unique(owners,return_counts=True))/' /tmp/check-055-donor.py >/tmp/check-055-probe.py
> PYTHONPATH="$PWD" bash /tmp/hocr-065-python /tmp/check-055-probe.py`
> - Ran `python - <<'PY'
> from pathlib import Path
> p=Path('055-merge-scans.py')
> s=p.read_text()
> start=s.index('    neighborhood =',s.index('def stitch_character'))
> end=s.index('\n\ndef plan_replacements',start)
> s=s[:start]+'''    neighborhood = np.ones((7, 7), np.uint8)
>     patches = []
>     for _, _, _, index in candidates:
>         offered = missing & clean[index]
>         count, parts = cv2.connectedComponents(np.uint8(offered), connectivity=8)
>         for part in range(1, count):
>             patch = parts == part
>             owners[patch] = index + 1
>             patches.append((index, patch))
>         missing[offered] = False
>
>     def seams_match(index, patch):
>         edge = (cv2.dilate(np.uint8(patch), footprint) > 0) & region & ~patch
>         for previous_owner in np.unique(owners[edge]):
>             previous = int(previous_owner) - 1
>             seam = edge & (owners == previous_owner)
>             foreground = cv2.dilate(np.uint8(ink[previous] | ink[index]), footprint) > 0
>             across_ink = seam & foreground
>             if not across_ink.any():
>                 continue
>             shared = region & clean[previous] & clean[index] & foreground
>             delta = cv2.absdiff(aligned[previous], aligned[index])
>             agrees = shared & (delta <= 30)
>             disagrees = shared & ((delta > 60) | (ink[previous] != ink[index]))
>             supported = cv2.dilate(np.uint8(agrees), neighborhood) > 0
>             conflicts = cv2.dilate(np.uint8(disagrees), footprint) > 0
>             if np.any(across_ink & (~supported | conflicts)):
>                 return False
>         return True
>
>     # Complementary patches can validate one another. After removing an
>     # unsafe patch, recheck the new seams against the reference.
>     while patches:
>         retained = []
>         for index, patch in patches:
>             if seams_match(index, patch):
>                 retained.append((index, patch))
>             else:
>                 owners[patch] = primary + 1
>                 missing[patch] = True
>         if len(retained) == len(patches):
>             break
>         patches = retained
>     return owners, bool(patches), bool(missing.any())
> '''+s[end:]
> p.write_text(s)
> PY
> PYTHONPATH="$PWD" bash /tmp/hocr-065-python /tmp/check-055-donor.py
> bash /tmp/hocr-065-python 055-merge-scans.py --pages 51,52 --debug --dst /tmp/hocr-streak-verified`
> - Ran `rg -n 'scan_coordinates\(|aligned_preview\(|character' 055-merge-scans.py readme.md
> git diff --check
> git status --short -- 055-merge-scans.py readme.md
> ls -d /tmp/hocr-streak*`
> - Wrote `./055-merge-scans.py` (+6 -11)
> - Wrote `./readme.md` (+9 -5)
>
> </details>
>
> The local streak check found the faint line that scan 3’s page-wide mask missed. Page 51’s “X” now comes entirely from aligned scan 1. A synthetic test also confirmed that two partially clean donors can restore a character when their strokes agree at the seam.
>
> <details><summary>Ran a command</summary>
>
> - Ran `PYTHONPATH="$PWD" bash /tmp/hocr-065-python /tmp/check-055-donor.py
> bash /tmp/hocr-065-python - <<'PY'
> from pathlib import Path
> import cv2 as cv
> import json
> import numpy as np
> p=Path('/tmp/hocr-streak-verified/debug/051')
> box=np.s_[460:495,315:350]
> g=cv.imread(str(p/'merged-preview.png'),0)[box]
> candidate=cv.imread(str(p/'01-aligned.png'),0)[box]
> owners=cv.imread(str(p/'character-sources.png'),-1)[box]
> fg=g<110
> assert np.all(owners[fg]==2) and np.array_equal(g[fg],candidate[fg])
> assert cv.imread(str(p/'03-local-streak-strength.png'),0)[box][owners==2].max() >= 48
> assert cv.imread(str(p/'01-local-streak-strength.png'),0)[box][owners==2].max() < 48
> print(json.loads((p/'registration.json').read_text())['character_regions'])
> PY
> git diff --check`
>
> </details>
</details>

Page 51’s “X” now comes entirely from aligned image 1. The script detects the faint local streak in image 3 that the page-wide check missed.

When every scan has a streak across a character, the script can combine clean patches from multiple donors. It checks that the visible strokes agree at each seam and keeps the reference pixels where the check fails. A synthetic test verified both a successful two-donor repair and rejection of a shifted seam.

On page 51, the revised merge replaced 555 whole character regions and stitched 31. Some streaks remain where the scans lacked clean coverage or the seams couldn’t be verified. [Page 51 output](/tmp/hocr-streak-verified/051.tiff) · [Debug images and streak maps](/tmp/hocr-streak-verified/debug/051)

> ok, now the "X" character looks good.
>
> but now another character is broken:
> in the image `055-merge-scans/debug/051/merged-preview.png`, the "N" character has the center x=500, y=480 and the size width=34, height=30
> the "N" character has a horizontal streak at the absolute position Y=483 and Y=484 (only one pixel high).
> this is the same streak as in the aligned image 0.
> donors for the "N" character: aligned images 1, 2, 4
> broken "N" character in: aligned images 0, 3
>
> generally, i dont understand why the aligned image 0 is selected as the base image.
> if i were to implement this algorithm, i would first select the best scan (what was previously done by the 045 script) with a minimum amount of bad pixels from scanner artifacts (gray lines parallel to the scanner feed direction), and then if that "best scan" has no artifacts at all, we can completely skip the "repair broken pixels" drama.... and only if the best scan actually contains artifacts, then we should try to repair these broken pixels with good pixels from other scans.
> in this example, the best scans are the aligned images 1, 2, 4 because they contain only light artifacts which dont break text characters (the artifacts are visible only on the white page background, they dont cross into black text characters). i would select image 4 as the best scan, and skip the "repair characters" part.
> only one curiosity i noticed in the aligned image 4: the "V" character at center x=146, y=403 with a size of width=30, height=30 has an ugly distortion which is not visible in any of the scanned images. so probably this is some "failure in alignment".

<details><summary>7 previous messages</summary>

> I’ll inspect the “N” and “V,” then change base-scan selection to prioritize damage to text. I’ll also check whether the “V” distortion is already present after page-wide alignment or appears during local alignment.
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `sed -n '240,305p;480,527p;684,755p' 055-merge-scans.py
> ls -ld /tmp/hocr-streak-verified 055-merge-scans/debug/051
> git status --short -- 055-merge-scans.py readme.md`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> from pathlib import Path
> import cv2 as c,numpy as n
> p=Path('/tmp/hocr-streak-verified/debug/051')
> for name,(x,y) in {'N':(500,480),'V':(146,403)}.items():
>  matrix=[]
>  for kind in ('rectified','aligned','local-streak-strength'):
>   cs=[]
>   for f in sorted(p.glob('*-'+kind+'.png')):
>    a=c.imread(str(f),0)
>    ar=a[y-35:y+35,x-40:x+40]
>    cs.append(c.resize(ar,None,fx=4,fy=4,interpolation=c.INTER_NEAREST))
>   matrix.append(c.hconcat(cs))
>  c.imwrite('/tmp/hocr-NV-'+name+'.png',c.vconcat(matrix))
> PY`
>
> </details>
>
> Viewed 2 images
>
> <details><summary>Edited 2 files, ran 9 commands</summary>
>
> - Ran `python - <<'PY'
> import json
> d=json.load(open('/tmp/hocr-streak-verified/debug/051/registration.json'))
> for i,m in d['maps'].items():
>  print(i)
>  for ax,k in enumerate(m):
>   if k:
>    q=(146,403)[ax]
>    print([(round(a,1),round(b-a,2)) for a,b in zip(*k) if abs(a-q)<100])
> PY
> rg -n 'scan_coordinates|streak' 055-merge-scans.py | tail -40`
> - Ran `cat > /tmp/ink-score-code <<'PY'
> def local_ink_streak_strength(gray, feed_axis):
>     """Find lines that lighten ink, using strokes on either side as evidence."""
>     rows = gray.T if feed_axis == 0 else gray
>     h, w = rows.shape
>     step = max(12, round(h / 96))
>     distance = max(2, round(w * .001))
>     strength = np.zeros(((h - 1) // step + 1, w), np.float32)
>     for block in range(len(strength)):
>         center = block * step
>         sample = rows[max(0, center - 3 * step):center + 3 * step + 1].astype(np.int16)
>         left, middle, right = sample[:, :-2*distance], sample[:, distance:-distance], sample[:, 2*distance:]
>         dark_between_strokes = (left < 115) & (right < 115)
>         count = np.count_nonzero(dark_between_strokes, axis=0)
>         lift = np.clip(middle - np.maximum(left, right), -22, 66)
>         mean = np.sum(np.where(dark_between_strokes, lift, 0), axis=0) / np.maximum(count, 1)
>         strength[block, distance:-distance] = np.where(count >= 10, mean, 0)
>     return cv2.dilate(strength, np.ones((1, 3), np.uint8)), step
>
>
> def scan_damage(scan):
>     """Rank text damage first and use the total area flagged by streaks second."""
>     yy, xx = np.indices(scan.preview.shape, dtype=np.float32)
>     _, _, sx, sy, valid, streak, _ = scan_coordinates(scan, (None, None), xx, yy)
>     ink_strength = sample_streak_field(scan, scan.ink_streaks, sx, sy)
>     gray = scan.preview
>     ink = cv2.dilate(np.uint8(gray < 130), np.ones((3, 3), np.uint8)) > 0
>     affected = valid & ink & (ink_strength >= INK_STREAK_THRESHOLD)
>     return int(np.count_nonzero(affected)), int(np.count_nonzero(valid & streak))
>
>
> PY
> python - <<'PY'
> from pathlib import Path
> p=Path('055-merge-scans.py')
> s=p.read_text()
> s=s.replace('LOCAL_STREAK_THRESHOLD = 3.0','LOCAL_STREAK_THRESHOLD = 3.0\nINK_STREAK_THRESHOLD = 8.0')
> s=s.replace('    local_streaks: tuple[np.ndarray, int] | None = None','    local_streaks: tuple[np.ndarray, int] | None = None\n    ink_streaks: tuple[np.ndarray, int] | None = None')
> s=s.replace('np.linalg.inv(preview_matrix), corners, local_streak_strength(gray, feed_axis))','''np.linalg.inv(preview_matrix), corners, local_streak_strength(gray, feed_axis),
>                 local_ink_streak_strength(gray, feed_axis))''')
> i=s.index('def sampled_streak_strength')
> s=s[:i]+Path('/tmp/ink-score-code').read_text()+s[i:]
> s=s.replace('def sampled_streak_strength(scan, sx, sy):\n    if scan.local_streaks is None:', 'def sample_streak_field(scan, streak_field, sx, sy):\n    if streak_field is None:')
> s=s.replace('field, step = scan.local_streaks','field, step = streak_field')
> s=s.replace('strength = sampled_streak_strength(scan, sx, sy)','strength = sample_streak_field(scan, scan.local_streaks, sx, sy)')
> s=s.replace('    streak = (scan.streaks[column] > 0) | (strength >= LOCAL_STREAK_THRESHOLD)', '''    ink_strength = sample_streak_field(scan, scan.ink_streaks, sx, sy)
>     streak = ((scan.streaks[column] > 0) | (strength >= LOCAL_STREAK_THRESHOLD)
>               | (ink_strength >= INK_STREAK_THRESHOLD))''')
> s=s.replace('def register(scans):','def register(scans, primary=0):')
> s=s.replace('    selected = {0: (None, None)}\n    details = {"x_source": 0, "y_source": 0, "orthogonal": False, "matches": [], "pair_trials": []}\n    anchors = [(0, selected[0])]\n    for i, vertical in enumerate(scans):','''    selected = {primary: (None, None)}
>     details = {"x_source": primary, "y_source": primary, "orthogonal": False,
>                "matches": [], "pair_trials": []}
>     anchors = list(selected.items())
>     order = sorted(range(len(scans)), key=lambda index: index != primary)
>     for i in order:
>         vertical = scans[i]''')
> s=s.replace('        for j, horizontal in enumerate(scans):','        for j in order:\n            horizontal = scans[j]')
> # Try a pair containing the best source before a pair of other sources.
> a=s.index('    for i in order:')
> b=s.index('\n    for index in range(len(scans)):',a)
> segment=s[a:b]
> a1=segment.index('            try:')
> b1=segment.index('            break\n        if details["orthogonal"]:')
> inner=segment[a1:b1]
> inner='\n'.join(line[4:] if line.startswith('    ') else line for line in inner.split('\n'))
> s=s[:a]+'''    pairs = [(i, j) for i in order if scans[i].feed_axis == 1
>              for j in order if scans[j].feed_axis == 0]
>     for i, j in sorted(pairs, key=lambda pair: primary not in pair):
> '''+inner+'''        break
> '''+s[b:]
> s=s.replace('def plan_replacements(scans, mappings):','def plan_replacements(scans, mappings, primary=None, skip_repair=False):')
> s=s.replace('    primary = min(mappings)\n    yy, xx','    primary = min(mappings) if primary is None else primary\n    yy, xx',1)
> # Run reference first, without a local warp. Donors are optional.
> idx=s.index('def plan_replacements')
> s=s[:idx]+s[idx:].replace('    for index in sorted(mappings):','    for index in (primary, *(index for index in sorted(mappings) if index != primary)):',1)
> s=s.replace('        else:\n            offsets[index] = local_offsets(reference, contrast, reference_clean)','        elif not skip_repair:\n            offsets[index] = local_offsets(reference, contrast, reference_clean)')
> s=s.replace('    # Include all scans\' foreground','''    if skip_repair:
>         return np.full(xx.shape, primary + 1, np.uint16), offsets, aligned, strengths, {
>             "replaced": 0, "stitched": 0, "stitched_with_streaks_remaining": 0, "kept": 0,
>         }
>
>     # Include all scans' foreground''')
> s=s.replace('           choices=None, offsets=None):','           choices=None, offsets=None, primary=None):')
> s=s.replace('    width, height = size\n    out_w','    primary = min(mappings) if primary is None else primary\n    source_order = sorted(mappings, key=lambda index: index != primary)\n    width, height = size\n    out_w',1)
> s=s.replace('        for index in sorted(mappings):\n            scan = scans[index]','        for index in source_order:\n            scan = scans[index]')
> s=s.replace('    mappings, details = register(scans) if len(scans) > 1 else (','''    damage = [scan_damage(scan) for scan in scans]
>     primary = min(range(len(scans)), key=lambda index: (damage[index], scans[index].score))
>     mappings, details = register(scans, primary) if len(scans) > 1 else (''')
> s=s.replace('    choices, offsets, aligned, strengths, glyphs = plan_replacements(scans, mappings)\n    merge, _, _ = render_preview(scans, mappings, choices, offsets)', '''    if primary not in mappings:
>         primary = min(mappings, key=lambda index: (damage[index], scans[index].score))
>     skip_repair = damage[primary] == (0, 0)
>     choices, offsets, aligned, strengths, glyphs = plan_replacements(scans, mappings, primary, skip_repair)
>     render_maps = {primary: mappings[primary]} if skip_repair else mappings
>     merge, _, _ = render_preview(scans, render_maps, choices, offsets, primary)''')
> s=s.replace('image, picks, unresolved = render(scans, mappings, size, target, translation, angle,\n                                      choices=choices, offsets=offsets)', '''image, picks, unresolved = render(scans, render_maps, size, target, translation, angle,
>                                       choices=choices, offsets=offsets, primary=primary)''')
> s=s.replace('            character_regions=glyphs,','''            character_regions=glyphs, primary_source=primary, repair_skipped=skip_repair,''')
> s=s.replace('                      "masked_columns": int(scan.streaks.sum()), "corners": scan.corners.tolist(),','''                      "ink_streak_pixels": damage[index][0], "streak_pixels": damage[index][1],
>                       "masked_columns": int(scan.streaks.sum()), "corners": scan.corners.tolist(),''')
> s=s.replace('            f"  Replaced {glyphs', '''            f"  Base scan {primary:02d} had {damage[primary][0]:,} preview pixels flagged for ink damage.",
>             f"  Replaced {glyphs''')
> s=s.replace('def render_preview(scans, mappings, choices, offsets):','def render_preview(scans, mappings, choices, offsets, primary):')
> s=s.replace('                  choices=choices, offsets=offsets)','                  choices=choices, offsets=offsets, primary=primary)')
> p.write_text(s)
> PY
> bash /tmp/hocr-065-python 055-merge-scans.py --pages 51 --debug --dst /tmp/hocr-base-probe`
> - Ran `sed -n '250,302p;445,486p;610,655p;726,755p' 055-merge-scans.py
> ls /tmp/hocr-base-probe/debug/051 2>/dev/null | head`
> - Ran `python - <<'PY'
> import json
> d=json.load(open('/tmp/hocr-base-probe/debug/051/registration.json'))
> for s in d['sources']: print(s['ink_streak_pixels'],s['streak_pixels'],s['score'])
> PY`
> - Ran `cat > /tmp/055-base-metrics.py <<'PY'
> import importlib as il
> import sys
> from pathlib import Path
> import json
> import numpy as np
> import cv2
> m=il.import_module('055-merge-scans')
> r,b,rot=map(il.import_module,('045-find-best-scans','065-remove-page-borders','060-rotate-crop'))
> cfg=m.load_config()
> p=Path(json.load(open('/tmp/hocr-streak-verified/debug/051/registration.json'))['sources'][int(sys.argv[1])]['path'])
> scan=m.prepare(p,51,json.loads((p.parent/'config.json').read_text()),cfg,(2906,4122),r,b,rot)
> yy,xx=np.indices(scan.preview.shape,dtype=np.float32)
> _,_,sx,sy,v,_,paper=m.scan_coordinates(scan,(None,None),xx,yy)
> ink=m.sample_streak_field(scan,scan.ink_streaks,sx,sy)
> glyph=cv2.dilate(np.uint8(scan.preview < 130),np.ones((3,3),np.uint8))>0
> masks = {
> 'paper': [(p,np.count_nonzero(v&(paper>=p))) for p in (3,5,8,11,15)],
> 'ink': [(i,np.count_nonzero(v&glyph&(ink>=i))) for i in (8,12,15,19,23,27)],
> 'mixed': [(p,i,np.count_nonzero(v&glyph&(paper>=p)&(ink>=i))) for p in (2,3,4,5,6,8) for i in (6,8,12)],
> 'background': np.count_nonzero(v & (paper>=3) & ~glyph),
> }
> print(sys.argv[1], masks, flush=True)
> PY
> for i in 0 1 2 3 4; do PYTHONPATH="$PWD" bash /tmp/hocr-065-python /tmp/055-base-metrics.py "$i" & done
> wait`
> - Ran `python - <<'PY'
> from pathlib import Path
> p=Path('055-merge-scans.py')
> s=p.read_text()
> a=s.index('def aligned_preview')
> b=s.index('\n\ndef text_contrast',a)
> s=s[:a]+'''def aligned_preview(scan, mapping, xx, yy):
>     _, _, sx, sy, valid, streak, strength = scan_coordinates(scan, mapping, xx, yy)
>     gray = cv2.remap(gray8(scan.image), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
>     gray[~valid] = 255
>     return gray, valid, streak, strength
> '''+s[b:]
> s=s.replace('    offsets = shifts / np.maximum(weights[:, :, None], .00001)\n    return offsets, step',
> '''    offsets = shifts / np.maximum(weights[:, :, None], .00001)
>     # A sparse or conflicting patch match must not bend individual strokes.
>     # Bound adjacent grid offsets before bilinear sampling of the field.
>     for axis in (0, 1):
>         values = np.moveaxis(offsets, axis, 0)
>         ramp = np.arange(len(values), dtype=np.float32)[:, None, None] * (step * .04)
>
>         def lower_envelope(grid):
>             forward = np.minimum.accumulate(grid - ramp, axis=0) + ramp
>             backward = (np.minimum.accumulate((grid + ramp)[::-1], axis=0)[::-1] - ramp)
>             return np.minimum(forward, backward)
>
>         values[:] = .5 * (lower_envelope(values) - lower_envelope(-values))
>     return offsets, step''')
> s=s.replace('    source_order = sorted(mappings, key=lambda index: index != primary)','''    source_order = sorted(mappings, key=lambda index: index != primary)
>     preview_inputs = {index: gray8(scans[index].image) for index in mappings} if preview else {}''')
> s=s.replace('samples = cv2.remap(scan.preview, map_x, map_y, cv2.INTER_LINEAR)',
> '''samples = cv2.remap(preview_inputs[index], sx, sy, cv2.INTER_LINEAR,
>                                     borderMode=cv2.BORDER_REPLICATE)''')
> p.write_text(s)
> PY
> git diff --check`
> - Ran `python - <<'PY'
> from pathlib import Path
> p=Path('055-merge-scans.py')
> s=p.read_text().replace('    _, _, sx, sy, valid, streak, _ = scan_coordinates(scan, (None, None), xx, yy)\n    ink_strength = sample_streak_field(scan, scan.ink_streaks, sx, sy)','    _, _, valid, streak, _, ink_damage = scan_coordinates(scan, (None, None), xx, yy)')
> s=s.replace('affected = valid & ink & (ink_strength >= INK_STREAK_THRESHOLD)','affected = valid & ink & ink_damage')
> s=s.replace('    streak = ((scan.streaks[column] > 0) | (strength >= LOCAL_STREAK_THRESHOLD)\n              | (ink_strength >= INK_STREAK_THRESHOLD))\n    return map_x, map_y, sx, sy, valid, streak, strength',
> '''    # A light gap between strokes is common in print. Require a nearby
>     # dark line on paper at the same scanner column to corroborate it.
>     ink_damage = (ink_strength >= INK_STREAK_THRESHOLD) & (strength >= 2.)
>     streak = (scan.streaks[column] > 0) | (strength >= LOCAL_STREAK_THRESHOLD) | ink_damage
>     return sx, sy, valid, streak, strength, ink_damage''')
> s=s.replace('_, _, sx, sy, valid, streak, strength = scan_coordinates(scan, mapping, xx, yy)','sx, sy, valid, streak, strength, ink_damage = scan_coordinates(scan, mapping, xx, yy)')
> s=s.replace('return gray, valid, streak, strength','return gray, valid, streak, strength, ink_damage')
> s=s.replace('gray, valid, streak, strength = aligned_preview','gray, valid, streak, strength, ink_damage = aligned_preview')
> s=s.replace('            reference_clean = valid & ~streak','            reference_clean = valid & ~streak\n            reference_ink_damage = ink_damage')
> s=s.replace('        if np.all(clean[primary][box][region]):\n            continue','''        # Weak paper-only marks can be cleaned in the background without
>         # trading entire glyphs or cutting seams through sound ink.
>         if not np.any(region & reference_ink_damage[box]):
>             continue''')
> s=s.replace('map_x, map_y, sx, sy, valid, streak, _ = scan_coordinates','sx, sy, valid, streak, _, _ = scan_coordinates')
> # The conservative ink gate assumes real local fields. Direct artificial masks
> # used by callers without measurements retain the original repair behavior.
> s=s.replace('            reference_ink_damage = ink_damage','            reference_ink_damage = ink_damage if scan.ink_streaks is not None else streak')
> p.write_text(s)
> PY
> bash /tmp/hocr-065-python 055-merge-scans.py --pages 51,52 --debug --dst /tmp/hocr-base-final`
> - Wrote `./055-merge-scans.py` (+7 -7)
> - Wrote `./readme.md` (+4 -1)
> - Ran `PYTHONPATH="$PWD" bash /tmp/hocr-065-python /tmp/check-055-donor.py
> git diff --check`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> from pathlib import Path
> import cv2 as c, numpy as n, json
> old=Path('/tmp/hocr-streak-verified/debug/051')
> p=Path('/tmp/hocr-base-final/debug/051')
> d=json.loads((p/'registration.json').read_text())
> print('Base', d['primary_source'])
> print([(s['ink_streak_pixels'],s['streak_pixels']) for s in d['sources']])
> owner=c.imread(str(p/'character-sources.png'),-1)
> merged=c.imread(str(p/'merged-preview.png'),0)
> base=c.imread(str(p/'01-aligned.png'),0)
> out=[]
> for name,x,y in [('N',500,480),('V',146,403),('X',332,478)]:
>  box=n.s_[y-22:y+22,x-23:x+23]
>  print(name, n.unique(owner[box][merged[box]<105],return_counts=True),
>        n.max(c.absdiff(merged[box],base[box])[merged[box]<105]))
>  imgs=[c.imread(str(f),0)[box] for f in [old/'merged-preview.png',p/'merged-preview.png',old/'04-aligned.png',p/'04-aligned.png',p/'01-aligned.png']]
>  out.append(c.resize(c.hconcat(imgs),None,fx=5,fy=5,interpolation=c.INTER_NEAREST))
> c.imwrite('/tmp/hocr-NVX-before-after.png',c.vconcat(out))
> PY`
>
> </details>
>
> Viewed an image
>
> On page 51, aligned image 1 had the fewest pixels flagged for ink damage and the smallest flagged streak area. The merged “N,” “V,” and “X” all match that base scan’s strokes. The new alignment limit also reduces how much a local correction can bend a donor glyph.
>
> <details><summary>Ran 4 commands</summary>
>
> - Ran `repo=$PWD
> fixture=$(cat /tmp/hocr-fusion-latest)
> check=$(mktemp -d /tmp/hocr-clean-base.XXXXXX)
> cp "$fixture/000-config.py" "$check/"
> cd "$check"
> mkdir main
> printf '{"scan_top_edge":"top","scan_resolution":127}\n' > main/config.json
> bash /tmp/hocr-065-python - <<'PY'
> import cv2 as cv
> import numpy as np
> page=np.full((900,600),252,np.uint8)
> cv.putText(page,"CLEAN X N V",(110,440),cv.FONT_HERSHEY_SIMPLEX,1.5,0,3,cv.LINE_8)
> assert cv.imwrite("main/001.tiff",page)
> PY
> bash /tmp/hocr-065-python "$repo/055-merge-scans.py" main --pages 1 --debug && bash /tmp/hocr-065-python - <<'PY'
> from pathlib import Path
> import cv2, json, numpy as np
> r=Path('055-merge-scans/debug/001')
> d=json.loads((r/'registration.json').read_text())
> assert d['repair_skipped'], d['sources']
> assert not any(d['character_regions'].values())
> assert set(np.unique(cv2.imread(str(r/'source-index.png'),-1))) == {0,1}
> print('Clean base used exclusively; repair skipped.')
> PY`
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py --pages 51 --debug --dst /tmp/hocr-page51-base`
> - Ran `git diff --check
> git status --short -- 055-merge-scans.py readme.md
> rg -n 'def scan_damage|def local_offsets|primary_source|skip_repair' 055-merge-scans.py`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> from pathlib import Path
> import json
> import cv2 as cv
> import numpy as np
> p=Path('/tmp/hocr-page51-base/debug/051')
> d=json.loads((p/'registration.json').read_text())
> assert d['primary_source'] == 1
> assert d['sources'][1]['ink_streak_pixels'] == min(s['ink_streak_pixels'] for s in d['sources'])
> merged=cv.imread(str(p/'merged-preview.png'),0)
> base=cv.imread(str(p/'01-aligned.png'),0)
> owners=cv.imread(str(p/'character-sources.png'),-1)
> for x,y in [(500,480),(146,403),(332,478)]:
>     box=np.s_[y-20:y+20,x-21:x+21]
>     strokes=merged[box] < 105
>     assert strokes.any()
>     assert np.all(owners[box][strokes] == 2)
>     assert np.array_equal(merged[box][strokes],base[box][strokes])
> print("Verified that the N, V, and X use base scan 01 for all dark stroke pixels.")
> PY`
>
> </details>
</details>

`055-merge-scans.py` now picks the base scan by the amount of detected ink damage, using total streak area to break ties. If the base has no detected streaks, the script skips all pixel replacement. Faint streaks confined to the paper can still be cleaned without replacing intact letters.

On page 51, the new ranking selected **aligned image 1**. I verified that the “N,” “V,” and “X” all take their strokes directly from that scan. I also limited how sharply local alignment can vary across a letter to reduce distortions like the “V” you spotted in image 4.

Some streaks remain elsewhere on the page. [Updated page 51](/tmp/hocr-page51-base/051.tiff) · [Merged preview](/tmp/hocr-page51-base/debug/051/merged-preview.png) · [Scan scores](/tmp/hocr-page51-base/debug/051/registration.json)

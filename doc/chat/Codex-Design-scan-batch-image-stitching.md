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

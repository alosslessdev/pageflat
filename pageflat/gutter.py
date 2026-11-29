"""Coarse-to-fine gutter location.

Annotating a spread as two walks puts the gutter wherever the model thinks the fold is
on a ~1400 px view, and on several pages it landed on a diagonal: the gutter of an open
magazine is a *line* with its own slant, and a model reading a whole spread at once often
traces a seam of the print instead. Both walks then inherit that error, because it is
their shared edge.

The fix is to locate the gutter twice. First on the whole spread with a labelled grid
overlaid, so the answer is a cell plus a line rather than a guess; then on a narrow,
upscaled band centred on that line, where a few pixels of the model's error cost far less.
`gutter_band` and `band_to_image` are the coordinate plumbing; the model calls are made
by the annotation agents, not here.
"""

from __future__ import annotations

import numpy as np
import cv2


def overlay_grid(image, cols: int = 4, rows: int = 4, colour=(0, 140, 255)):
    """Draw a labelled coarse grid so a model can name a region instead of estimating one."""
    out = image.copy()
    h, w = out.shape[:2]
    for c in range(1, cols):
        x = int(w * c / cols)
        cv2.line(out, (x, 0), (x, h), colour, 2)
    for r in range(1, rows):
        y = int(h * r / rows)
        cv2.line(out, (0, y), (w, y), colour, 2)
    for c in range(cols):
        for r in range(rows):
            label = f"{chr(ord('A') + c)}{r + 1}"
            cv2.putText(out, label, (int(w * (c + 0.5) / cols) - 10, int(h * (r + 0.5) / rows)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, colour, 4)
    return out


def gutter_band(image, p0, p1, half_width: float = 0.10, target_side: int = 1100):
    """Crop a band centred on the segment p0-p1 and upscale it.

    Returns (band, mapping) where mapping lets `band_to_image` put the model's refined
    points back into image-normalised coordinates.
    """
    h, w = image.shape[:2]
    a = np.array([p0[0] * w, p0[1] * h], np.float64)
    b = np.array([p1[0] * w, p1[1] * h], np.float64)
    direction = b - a
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        direction = np.array([0.0, h], np.float64)
        length = float(h)
    normal = np.array([-direction[1], direction[0]], np.float64) / length
    pad = half_width * w
    corners = np.stack([a + normal * pad, b + normal * pad,
                        b - normal * pad, a - normal * pad])
    x0 = int(np.floor(corners[:, 0].min())); x1 = int(np.ceil(corners[:, 0].max()))
    y0 = int(np.floor(corners[:, 1].min())); y1 = int(np.ceil(corners[:, 1].max()))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("degenerate gutter band")
    band = image[y0:y1, x0:x1]
    scale = target_side / max(band.shape[:2])
    band_up = cv2.resize(band, (int(band.shape[1] * scale), int(band.shape[0] * scale)),
                         interpolation=cv2.INTER_CUBIC)
    mapping = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "size": [w, h]}
    return band_up, mapping


def band_to_image(points, mapping) -> np.ndarray:
    """Band-normalised points -> image-normalised points."""
    w, h = mapping["size"]
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    xs = (mapping["x0"] + pts[:, 0] * (mapping["x1"] - mapping["x0"])) / w
    ys = (mapping["y0"] + pts[:, 1] * (mapping["y1"] - mapping["y0"])) / h
    return np.stack([xs, ys], axis=1)


def quad_to_walk(corners, n: int = 24) -> np.ndarray:
    """Sample a closed walk around a quadrilateral, evenly by perimeter length.

    Four corners constrained to a known gutter are a cleaner annotation than a freehand
    walk: the shared edge is exact by construction, the rotational order is unambiguous,
    and there is nothing to post-edit. `dewarp_with_control_points` builds its reference
    from the point count, so sampling the same corner set at `n` points along the
    perimeter is all the density it needs.
    """
    pts = np.asarray(corners, np.float64).reshape(4, 2)
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return pts
    cum = np.concatenate([[0.0], np.cumsum(seg)]) / total
    want = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.stack([np.interp(want, cum, closed[:, 0]),
                     np.interp(want, cum, closed[:, 1])], axis=1)

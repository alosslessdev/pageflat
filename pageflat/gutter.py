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


def replace_shared_edge(walk_left, walk_right, gutter_p0, gutter_p1):
    """Rebuild two page walks so their shared edge is exactly the gutter line.

    Works for either orientation: these spreads are sometimes photographed with the fold
    vertical (pages side by side) and sometimes horizontal (pages stacked), and a model
    given the grid reports whichever it actually sees. Points are split by which side of
    the gutter's normal they fall on, so the mistaken seam, being on the shared side, is
    the only thing replaced.
    """
    left = np.asarray(walk_left, np.float64)
    right = np.asarray(walk_right, np.float64)
    g0 = np.asarray(gutter_p0, np.float64)
    g1 = np.asarray(gutter_p1, np.float64)

    direction = g1 - g0
    if float(np.linalg.norm(direction)) < 1e-6:
        return left.tolist(), right.tolist()
    normal = np.array([-direction[1], direction[0]], np.float64)
    normal /= float(np.linalg.norm(normal))
    mid = (g0 + g1) / 2.0

    def side(points):
        return (points - mid) @ normal

    keep_l = left[side(left) <= 0]
    keep_r = right[side(right) >= 0]
    if len(keep_l) < 4 or len(keep_r) < 4:
        return left.tolist(), right.tolist()
    t = np.linspace(0.0, 1.0, 12)[:, None]
    gutter = g0[None, :] * (1 - t) + g1[None, :] * t
    # order the gutter so each walk stays continuous with its own side
    if side(np.array([keep_l[-1]]))[0] > side(np.array([keep_r[0]]))[0]:
        gutter = gutter[::-1]
    new_left = np.vstack([keep_l, gutter])
    new_right = np.vstack([gutter[::-1], keep_r])
    return new_left.tolist(), new_right.tolist()

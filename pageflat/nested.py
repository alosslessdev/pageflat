"""Model-directed nested grids for page-edge annotation.

The reason every annotation route has stalled at the same place is precision: a walk
estimated on a ~1100 px view is off by roughly a character's height, and the
control-point warp turns that into lost text. Tiling fixed the geometry (the merge is
exact to 0.0 px on a synthetic page) but used a fixed grid, so the model was handed nine
views of which four were mostly blank.

Here the model drives the recursion. Level 1 is the page with a 3×3 grid drawn on it; the
model names the cells its edge crosses. Level 2 renders only those cells, magnified, and
the model marks the edge inside them. `merge_marks` puts everything back into page
coordinates. Both levels are just files, so the model's decision is the only thing that
selects where the detail comes from.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def make_level1(image_path, out_dir, cells: int = 3, side: int = 1100) -> dict:
    """The whole page with a labelled cell grid, plus the manifest for level 2."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]
    stem = Path(image_path).stem
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    grid = img.copy()
    colour = (0, 140, 255)
    for c in range(1, cells):
        x = int(w * c / cells)
        cv2.line(grid, (x, 0), (x, h), colour, 3)
    for r in range(1, cells):
        y = int(h * r / cells)
        cv2.line(grid, (0, y), (w, y), colour, 3)
    for c in range(cells):
        for r in range(cells):
            label = f"{chr(ord('A') + c)}{r + 1}"
            cv2.putText(grid, label, (int(w * (c + 0.5) / cells) - 14, int(h * (r + 0.5) / cells)),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, colour, 5)
    scale = side / max(h, w)
    grid_small = cv2.resize(grid, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    name = f"{stem}__L1.jpg"
    cv2.imwrite(str(out / name), grid_small, [cv2.IMWRITE_JPEG_QUALITY, 92])

    manifest = {"source": str(image_path), "size": [w, h], "cells": cells,
                "level1": name, "level2": {}}
    for c in range(cells):
        for r in range(cells):
            x0, x1 = int(w * c / cells), int(w * (c + 1) / cells)
            y0, y1 = int(h * r / cells), int(h * (r + 1) / cells)
            manifest["level2"][f"{chr(ord('A') + c)}{r + 1}"] = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
    return manifest


def make_level2(image_path, manifest, chosen_cells, out_dir, side: int = 1000, pad: float = 0.06) -> dict:
    """Render only the cells the model asked for, magnified, with a small overlap."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]
    stem = Path(image_path).stem
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for cell in chosen_cells:
        box = manifest["level2"].get(cell)
        if not box:
            continue
        px, py = int(w * pad), int(h * pad)
        x0, y0 = max(0, box["x0"] - px), max(0, box["y0"] - py)
        x1, y1 = min(w, box["x1"] + px), min(h, box["y1"] + py)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        scale = side / max(crop.shape[:2])
        big = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                         interpolation=cv2.INTER_CUBIC)
        name = f"{stem}__{cell}.jpg"
        cv2.imwrite(str(out / name), big, [cv2.IMWRITE_JPEG_QUALITY, 93])
        made[name] = {"cell": cell, "x0": x0, "y0": y0, "x1": x1, "y1": y1}
    return made


def merge_marks(marks: dict, made: dict, size, samples: int = 32) -> list:
    """Cell-local points -> one ordered walk in page coordinates.

    `marks` maps the level-2 file name to a list of points in that file's coordinates.
    Ordering is restored the same way `edges.merge_tiles` does it: assign each point to
    its nearest side of the coarse bounding box, sort each side along its own direction,
    then resample evenly.
    """
    w, h = size
    pts = []
    for name, local in marks.items():
        box = made.get(name)
        if not box or not local:
            continue
        arr = np.asarray(local, np.float64).reshape(-1, 2)
        xs = (box["x0"] + arr[:, 0] * (box["x1"] - box["x0"])) / w
        ys = (box["y0"] + arr[:, 1] * (box["y1"] - box["y0"])) / h
        pts.append(np.stack([xs, ys], axis=1))
    if not pts:
        raise ValueError("no marks to merge")
    pts = np.vstack(pts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    groups = {k: [] for k in ("top", "right", "bottom", "left")}
    for x, y in pts:
        d = {"top": abs(y - lo[1]), "bottom": abs(y - hi[1]),
             "left": abs(x - lo[0]), "right": abs(x - hi[0])}
        groups[min(d, key=d.get)].append((x, y))
    order = (("top", lambda p: p[0]), ("right", lambda p: p[1]),
             ("bottom", lambda p: -p[0]), ("left", lambda p: -p[1]))
    walk = []
    for side, key in order:
        walk.extend(sorted(groups[side], key=key))
    if len(walk) < 8:
        raise ValueError(f"only {len(walk)} points survived")
    arr = np.asarray(walk, np.float64)
    closed = np.vstack([arr, arr[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(seg.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg)]) / max(total, 1e-9)
    want = np.linspace(0.0, 1.0, samples, endpoint=False)
    return [[round(float(np.interp(t, cum, closed[:, 0])), 5),
             round(float(np.interp(t, cum, closed[:, 1])), 5)] for t in want]


def dump_manifest(manifest, path) -> None:
    Path(path).write_text(json.dumps(manifest, indent=1))


def render_box(image_path, box, out_path, cells: int = 3, side: int = 1000,
               grid: bool = True) -> dict:
    """Render an arbitrary box of the original, magnified, with a `cells`×`cells` grid.

    Returns the child boxes **in original-image pixel coordinates**, so a model can zoom
    as deep as it likes: each level's output names the boxes for the next one, and the
    coordinates never leave the original's frame.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise ValueError("box too small")
    crop = img[y0:y1, x0:x1].copy()

    bw, bh = x1 - x0, y1 - y0
    child = {}
    if grid:
        colour = (0, 140, 255)
        for c in range(1, cells):
            cv2.line(crop, (int(bw * c / cells), 0), (int(bw * c / cells), bh), colour, 3)
        for r in range(1, cells):
            cv2.line(crop, (0, int(bh * r / cells)), (bw, int(bh * r / cells)), colour, 3)
        for c in range(cells):
            for r in range(cells):
                label = f"{chr(ord('A') + c)}{r + 1}"
                cv2.putText(crop, label, (int(bw * (c + 0.5) / cells) - 14,
                                          int(bh * (r + 0.5) / cells)),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, colour, 5)
                child[label] = [x0 + bw * c // cells, y0 + bh * r // cells,
                                x0 + bw * (c + 1) // cells, y0 + bh * (r + 1) // cells]
    scale = side / max(bh, bw)
    up = cv2.resize(crop, (max(1, int(bw * scale)), max(1, int(bh * scale))),
                    interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), up, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return {"box": [x0, y0, x1, y1], "size": [w, h], "children": child, "file": str(out_path)}


def _main(argv=None):
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Nested-grid page annotation helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="crop a box of the original, magnified and gridded")
    r.add_argument("image")
    r.add_argument("out")
    r.add_argument("--box", required=True, help="x0,y0,x1,y1 in original pixels")
    r.add_argument("--cells", type=int, default=3)
    r.add_argument("--side", type=int, default=1000)
    r.add_argument("--no-grid", action="store_true")

    m = sub.add_parser("merge", help="merge cell-local points into one walk")
    m.add_argument("--spec", help="JSON file: {rendered_file: {points, box}}")
    m.add_argument("--out")

    args = ap.parse_args(argv)
    if args.cmd == "render":
        box = [float(v) for v in args.box.split(",")]
        info = render_box(args.image, box, args.out, cells=args.cells,
                          side=args.side, grid=not args.no_grid)
        print(json.dumps(info, indent=1))
        return 0
    if args.cmd == "merge":
        spec = json.loads(Path(args.spec).read_text())
        marks, boxes, size = {}, {}, None
        for name, entry in spec.items():
            boxes[name] = {"x0": entry["box"][0], "y0": entry["box"][1],
                           "x1": entry["box"][2], "y1": entry["box"][3]}
            marks[name] = entry["points"]
            size = entry.get("size", size)
        walk = merge_marks(marks, boxes, size)
        payload = json.dumps({"walk": walk}, indent=1)
        if args.out:
            Path(args.out).write_text(payload)
        print(payload)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())

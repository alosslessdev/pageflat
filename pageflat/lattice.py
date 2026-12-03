"""Rectify a photographed sheet with an annotated 4 x 4 lattice and split it into its pages.

A spread is one sheet of paper carrying two pages. The lattice's outer ring is the paper edge, so the
warp returns the whole sheet; `split_spread` then cuts it at the fold so each page gets its own image,
which is what the mask quad produces as `_p1` / `_p2`. Measured on 27 spreads, splitting this way is the
difference between losing 34 % of the text and gaining 5 %: one wide image gives each page half the
pixels and one OCR pass over two columns.

Usage:
    python -m pageflat.lattice IMG.jpg OUTDIR --lattice points.json [--stem NAME] [--no-split]

`points.json` is either `{stem: {printed, points}}` or `{stem: [16 [x, y] pairs]}`, points as fractions
of the image or in pixels (anything with a coordinate above 1.5 is taken as pixels).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .edges import (find_gutter, fold_columns, dst_fracs_from_ring, lattice_with_fold,
                    split_spread, tps_from_grid)


def load_lattice(path: Path, stem: str) -> np.ndarray:
    """Read one page's lattice points as fractions of the image (16 for 4x4, 20 for 4x5)."""
    data = json.loads(Path(path).read_text())
    entry = data.get(stem) if isinstance(data, dict) else None
    if entry is None:
        raise SystemExit(f"no lattice for {stem} in {path}")
    pts = entry["points"] if isinstance(entry, dict) else entry
    arr = np.asarray(pts, np.float64).reshape(-1, 2)
    if arr.size not in (32, 40, 90, 162):
        raise SystemExit(f"{stem}: expected 16, 20, 45 or 81 points, got {arr.size // 2}")
    return arr


_SHAPES = {16: (4, 4), 20: (4, 5), 45: (5, 9), 81: (9, 9), 117: (9, 13)}


def grid_shape(n: int) -> tuple[int, int]:
    """Rows, columns for a lattice of n points.

    Density is what lets the warp follow a curved edge: with 4 points a side the edge between them is
    a straight line, so a bowed paper edge wanders inside the frame. 9 points a side tracks it.
    """
    if n not in _SHAPES:
        raise SystemExit(f"no lattice shape for {n} points (known: {sorted(_SHAPES)})")
    return _SHAPES[n]


def rectified_sheet(img: np.ndarray, frac: np.ndarray, max_side: int = 3600,
                    fold: float | None = None) -> tuple[np.ndarray, float]:
    """Warp the sheet flat. `frac` holds 16, 20 or 81 points as fractions of `img`.

    Returns the sheet and the fraction of its width at which the crease sits, so the caller can split there.
    The destination columns must follow the annotation: a 4x5 lattice puts column 3 on the crease, and if that
    column is mapped to the middle of the output regardless, a crease at 0.49 is stretched to 0.5 and the pages
    with it (`fold_columns`). A 9x9 lattice is handled by arc length (`dst_fracs_from_ring`), which also copes
    with knots bunched at a fold notch.
    """
    h, w = img.shape[:2]
    if frac.max() > 1.5:                       # pixels, not fractions
        frac = frac / np.array([w, h], np.float64)
    rows, cols = grid_shape(frac.shape[0] if frac.ndim > 1 else frac.size // 2)
    pts = frac.reshape(rows, cols, 2) * np.array([w, h], np.float64).reshape(1, 1, 2)
    kw = {}
    if cols == 5:                              # 4 rows x 5 cols: crease is column 3
        f = fold if fold is not None else float(np.median(np.linspace(0, 1, 5)[2:3]))
        kw['dst_cols'] = fold_columns(f)
        at = f
    elif rows == 9:                            # 9x9: crease is column 5, placed by arc length
        cf, rf = dst_fracs_from_ring(pts, rows, cols)
        kw['dst_cols'], kw['dst_rows'] = cf, rf
        at = float(cf[4])
    else:
        at = 0.5
    return tps_from_grid(img, pts, rows, cols, max_side=max_side, **kw), float(at)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--lattice", type=Path, required=True)
    ap.add_argument("--stem", default=None, help="defaults to the image's file name")
    ap.add_argument("--no-split", action="store_true", help="write the whole sheet only")
    ap.add_argument("--split-at", type=float, default=None,
                    help="fold position as a fraction of the width; prefer an annotated value")
    ap.add_argument("--fold", type=float, default=None,
                    help="annotated fold position as a fraction of the sheet width; used with a 4x4 "
                         "lattice to build the 4x5 whose middle column sits on the crease, which "
                         "straightens it (+2.1 %% on 26 spreads, winning 17)")
    ap.add_argument("--detect-fold", action="store_true",
                    help="locate the crease instead of splitting at the centre. Measured on 27 spreads "
                         "this gains 1058 characters in total, but it clips content on individual pages "
                         "(it cut 4.5 %% into one page and severed a headline), so it is not the default")
    args = ap.parse_args(argv)

    stem = args.stem or args.image.stem
    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    pts = load_lattice(args.lattice, stem)
    if args.fold is not None:
        if pts.size != 32:
            raise SystemExit("--fold needs a 4x4 lattice to expand")
        pts = lattice_with_fold(pts.reshape(-1, 2), args.fold, (img.shape[1], img.shape[0]))
    sheet, crease = rectified_sheet(img, pts, fold=args.fold)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.no_split:
        out = args.outdir / f"{stem}_sheet.png"
        cv2.imwrite(str(out), sheet)
        print(out)
        return 0
    if args.split_at is not None:
        at = args.split_at
    elif args.detect_fold:
        at = find_gutter(sheet)
    else:
        at = crease
    left, right = split_spread(sheet, at)
    for i, page in enumerate((left, right), start=1):
        out = args.outdir / f"{stem}_p{i}.png"
        cv2.imwrite(str(out), page)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

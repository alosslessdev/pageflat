"""Compare lattices at equal source scale, so a tighter ring cannot win by upscaling.

tps_from_grid caps the render at `max_side`; that makes the scale `max_side / span`. A ring that is 10 %
tighter shrinks the span and therefore renders all text ~10 % larger -- and larger text OCRs better. Every
text comparison at a fixed cap is biased toward cropping, which is the opposite of the goal here.

This renders at a fixed fraction of the lattice's span instead, so text size depends on the source, not on
how tightly the ring was drawn.
"""
import sys, json, glob
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, split_spread, fold_columns, dst_fracs_from_ring
from pageflat.pipeline import ocr_text

K = 0.5   # output pixels per source pixel, identical for every lattice


def render(im, pts, fold, shape):
    h, w = im.shape[:2]
    rows, cols = shape
    g = np.asarray(pts, float).reshape(-1, 2)
    if g.max() > 1.5:
        g = g / np.array([w, h])
    g = g.reshape(rows, cols, 2) * np.array([w, h])
    if rows == 9:
        cf, rf = dst_fracs_from_ring(g, rows, cols)
        span = max(np.ptp(g[..., 0]), np.ptp(g[..., 1]))
        o = tps_from_grid(im, g, rows, cols, max_side=int(span * K), inset=0.0,
                          dst_cols=cf, dst_rows=rf)
        at = float(cf[4])
    else:
        cf = fold_columns(fold)
        span = max(np.ptp(g[..., 0]), np.ptp(g[..., 1]))
        o = tps_from_grid(im, g, rows, cols, max_side=int(span * K), inset=0.0, dst_cols=cf)
        at = fold
    return o, at


def score(path, shape):
    data = json.load(open(path))
    tot = 0
    rows = []
    for stem, rec in sorted(data.items()):
        im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
        if im is None: continue
        pts = rec['points'] if isinstance(rec, dict) else rec
        fold = rec.get('fold', 0.5) if isinstance(rec, dict) else 0.5
        o, at = render(im, pts, fold, shape)
        l, r = split_spread(o, at)
        c = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
        tot += c
        rows.append(f"{stem:24} {o.shape[1]}x{o.shape[0]}  chars {c:5}")
    return tot, rows


if __name__ == '__main__':
    path, sh = sys.argv[1], sys.argv[2]
    shape = tuple(int(v) for v in sh.split('x'))
    tot, rows = score(path, sh and shape)
    print("\n".join(rows)); print(f"TOTAL {tot}  ({path})")

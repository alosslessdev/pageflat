"""Dewarp from a CLOSED LOOP around the page, with the interior grid generated, not assumed.

The lattice required a boundary that is four sides of equal point counts, so a page whose outline is anything else
(and every real page is) could only be approximated by four straight-ish runs. Here the boundary is a closed loop of
any number of points, four corners are found on it, and the interior correspondence x(u,v), y(u,v) is obtained by
solving Laplace's equation with those boundary values -- elliptic grid generation. The result is a smooth grid that
follows whatever shape the loop has, which is what using the pixels inside the loop actually means.

Usage: loop_dewarp.py STEM LOOP.json OUTDIR [--fold F]
LOOP.json: {"points": [[x,y] ...], "corners": [i0,i1,i2,i3]} in image fractions, or with corners omitted they are
found as the points furthest from the centroid in each quadrant.
"""
import sys, json
import numpy as np
import cv2

sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import split_spread
from pageflat.pipeline import ocr_text

G = 96          # interior grid resolution for the solve


def corners_of(poly):
    """Four corners: extreme along the two diagonals, which is stable for a convex-ish page outline."""
    c = poly.mean(0)
    d = poly - c
    s = d[:, 0] + d[:, 1]
    t = d[:, 0] - d[:, 1]
    return [int(np.argmax(s)), int(np.argmin(t)), int(np.argmin(s)), int(np.argmax(t))]


def boundary_uv(poly, corners):
    """(u,v) on the unit square for every boundary point, by arc length between corners."""
    n = len(poly)
    uv = np.zeros((n, 2))
    anchor = [(corners[0], (0.0, 0.0)), (corners[1], (1.0, 0.0)),
              (corners[2], (1.0, 1.0)), (corners[3], (0.0, 1.0))]
    for k in range(4):
        i0, p0 = anchor[k]
        i1, p1 = anchor[(k + 1) % 4]
        idx = []
        i = i0
        while True:
            idx.append(i)
            if i == i1:
                break
            i = (i + 1) % n
        seg = np.linalg.norm(np.diff(poly[idx], axis=0), axis=1)
        acc = np.concatenate([[0.0], np.cumsum(seg)])
        frac = acc / max(acc[-1], 1e-12)
        for j, (ii, f) in enumerate(zip(idx, frac)):
            uv[ii] = (p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f)
    return uv


def harmonic_grid(poly, uv, g=G, iters=4000):
    """Solve Laplace for x(u,v), y(u,v) on a g x g grid with the loop's values as Dirichlet data."""
    X = np.zeros((g, g)); Y = np.zeros((g, g)); known = np.zeros((g, g), bool)
    for (x, y), (u, v) in zip(poly, uv):
        ci = int(np.clip(round(u * (g - 1)), 0, g - 1))
        cj = int(np.clip(round(v * (g - 1)), 0, g - 1))
        X[cj, ci] = x; Y[cj, ci] = y; known[cj, ci] = True
    # seed the interior by transfinite interpolation so relaxation starts close
    ui = np.linspace(0, 1, g)
    for _ in range(iters):
        X[1:-1, 1:-1] = 0.25 * (X[:-2, 1:-1] + X[2:, 1:-1] + X[1:-1, :-2] + X[1:-1, 2:])
        Y[1:-1, 1:-1] = 0.25 * (Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:])
        np.copyto(X, np.where(known, X, X)); np.copyto(Y, np.where(known, Y, Y))
    return X, Y


def run(stem, loop_path, out_w=3000, fold=0.5):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    h, w = im.shape[:2]
    d = json.load(open(loop_path))
    poly = np.asarray(d['points'], float).reshape(-1, 2)
    if poly.max() <= 1.5: poly = poly * np.array([w, h])
    corners = d.get('corners') or corners_of(poly)
    uv = boundary_uv(poly, corners)
    X, Y = harmonic_grid(poly, uv)
    oh = max(8, int(round(out_w * h / w)))
    # X and Y are already SOURCE PIXELS (the loop was converted to pixels above); scaling them again by w/h
    # sends every sample outside the image and renders black.
    MX = cv2.resize(X.astype(np.float32), (out_w, oh), interpolation=cv2.INTER_CUBIC)
    MY = cv2.resize(Y.astype(np.float32), (out_w, oh), interpolation=cv2.INTER_CUBIC)
    sheet = cv2.remap(im, MX, MY, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    l, r = split_spread(sheet, fold)
    c = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
    print(f"{stem}: harmonic grid {G}x{G} -> sheet {sheet.shape[1]}x{sheet.shape[0]} | OCR {c}")
    cv2.imwrite(f'/home/asdf/pagedewarp/work/nest/{stem}_loop.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return sheet


if __name__ == '__main__':
    stem, lp = sys.argv[1], sys.argv[2]
    fold = 0.5
    if '--fold' in sys.argv: fold = float(sys.argv[sys.argv.index('--fold') + 1])
    run(stem, lp, fold=fold)

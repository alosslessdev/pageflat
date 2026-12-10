"""Is the frame actually on the paper edge?

For each point of the output frame, the warp says which source pixel it samples. If the annotated ring is on
the paper boundary, those samples sit on a strong brightness gradient. If the ring is inside the paper, or
outside it on the table, the samples sit in flat paper or flat board and the gradient collapses.

This needs no background model and no colour classification: it measures the one thing the annotation is
supposed to be true about.
"""
import sys, json
import numpy as np
import cv2

sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import (coons_grid, ring_from_lattice, dewarp_by_edges,
                            dst_fracs_from_ring, _tps_fit, _tps_eval)


def grad_mag(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def side_scores(map_x, map_y, grad):
    h, w = map_x.shape
    mx = np.clip(map_x, 0, grad.shape[1] - 1)
    my = np.clip(map_y, 0, grad.shape[0] - 1)
    def sample(xs, ys):
        v = cv2.remap(grad, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
        return v.ravel()
    return {
        'top': sample(mx[0, :], my[0, :]),
        'bottom': sample(mx[-1, :], my[-1, :]),
        'left': sample(mx[:, 0], my[:, 0]),
        'right': sample(mx[:, -1], my[:, -1]),
    }


if __name__ == '__main__':
    sheet_pts, stem = sys.argv[1], sys.argv[2]
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    h, w = im.shape[:2]
    lat = json.load(open(sheet_pts))
    rec = lat[stem]
    rec = rec['points'] if isinstance(rec, dict) else rec
    p = np.asarray(rec, float).reshape(-1, 2)
    if p.max() > 1.5:
        p = p / np.array([w, h])
    n = len(p)
    rows, cols = (4, 5) if n == 20 else (9, 9)
    grid = p.reshape(rows, cols, 2) * np.array([w, h]).reshape(1, 1, 2)
    grad = grad_mag(im)
    if rows == 9:
        cf, rf = dst_fracs_from_ring(grid, rows, cols)
    else:
        cf, rf = np.linspace(0, 1, cols), np.linspace(0, 1, rows)
    s_n = grid.reshape(-1, 2) / np.array([w, h])
    d_n = np.stack([np.tile(cf, rows), np.repeat(rf, cols)], 1)
    cx, cy = _tps_fit(d_n, s_n[:, 0], s_n[:, 1], reg=0.0)
    gx, gy = np.meshgrid(np.linspace(0, 1, 900), np.linspace(0, 1, 900))
    mx, my = _tps_eval(d_n, np.stack([gx.ravel(), gy.ravel()], 1), cx, cy)
    sc = side_scores((mx * w).reshape(900, 900), (my * h).reshape(900, 900), grad)
    print("edge gradient medians: " + "  ".join(
        f"{k} {np.median(v):5.1f}" for k, v in sc.items()))
    print("edge gradient p10:     " + "  ".join(
        f"{k} {np.percentile(v,10):5.1f}" for k, v in sc.items()))

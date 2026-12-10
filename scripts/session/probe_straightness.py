"""How straight does a traced printed line come out after the warp?

The footer band on 225038 is printed straight on the paper. If the warp follows the paper's curl, the band's
printed edge becomes straight in the output; if the warp chords across the curl, it stays wavy. So tracing that
printed edge in the source and mapping it through the warped coordinates measures exactly what "fixed the curl"
means, in pixels.

Usage: probe_straightness.py POINTS.json STEM PROBE.json
PROBE.json: {"points": [[x,y], ...]} as image fractions along the printed edge.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import dst_fracs_from_ring, _tps_fit, _tps_eval


def build_map(pts, rows, cols, w, h):
    p = np.asarray(pts, float).reshape(-1, 2)
    if p.max() > 1.5:
        p = p / np.array([w, h])
    g = p.reshape(rows, cols, 2) * np.array([w, h])
    cf, rf = dst_fracs_from_ring(g, rows, cols)
    d_n = np.stack([np.tile(cf, rows), np.repeat(rf, cols)], 1)
    s_n = g.reshape(-1, 2) / np.array([w, h])
    cx, cy = _tps_fit(d_n, s_n[:, 0], s_n[:, 1], reg=0.0)
    return (d_n, cx, cy), g


def _dst_of(probe, d_n, cx, cy, iters: int = 40):
    """Where the warp sends each source point.

    `_tps_fit(d_n, s_n)` is the *inverse* correspondence -- destination fraction -> source
    fraction -- because that is what a remap needs. The probe is in source fractions, so the
    destination position is the preimage under that map: solve G(p) = q numerically. Evaluating
    G at q directly (an earlier version) answers a different question and reports nonsense: it
    scores a straight source line at 138 px.
    """
    q = np.asarray(probe, float)
    # affine start from three well-spread samples of G
    grid = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    gx, gy = _tps_eval(d_n, grid, cx, cy)
    A = np.array([[grid[i, 0] - grid[0, 0], grid[i, 1] - grid[0, 1]] for i in (1, 2)]).T
    Bx = np.array([gx[i] - gx[0] for i in (1, 2)])
    By = np.array([gy[i] - gy[0] for i in (1, 2)])
    M = np.column_stack([np.linalg.solve(A, Bx), np.linalg.solve(A, By)])   # dG/dp
    p = np.linalg.solve(M, (q - np.array([gx[0], gy[0]])).T).T
    for _ in range(iters):
        ex, ey = _tps_eval(d_n, p, cx, cy)
        r = q - np.stack([ex, ey], 1)
        if np.abs(r).max() < 1e-9:
            break
        eps = 1e-5
        j11 = (_tps_eval(d_n, p + [eps, 0], cx, cy)[0] - ex) / eps
        j21 = (_tps_eval(d_n, p + [eps, 0], cx, cy)[1] - ey) / eps
        j12 = (_tps_eval(d_n, p + [0, eps], cx, cy)[0] - ex) / eps
        j22 = (_tps_eval(d_n, p + [0, eps], cx, cy)[1] - ey) / eps
        det = j11 * j22 - j12 * j21
        dp = np.stack([(j22 * r[:, 0] - j12 * r[:, 1]) / det,
                       (-j21 * r[:, 0] + j11 * r[:, 1]) / det], 1)
        p = p + dp
    ex, ey = _tps_eval(d_n, p, cx, cy)
    res = np.hypot(*(q - np.stack([ex, ey], 1)).T).max()
    if res > 1e-6:
        print(f"  (warning: inverse solve residual {res:.2e} of image)")
    return p


def main():
    path, stem, probe_path = sys.argv[1], sys.argv[2], sys.argv[3]
    data = json.load(open(path))
    rec = data[stem]
    pts = rec['points'] if isinstance(rec, dict) else rec
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    h, w = im.shape[:2]
    n = len(pts)
    rows, cols = (9, 9) if n == 81 else ((5, 17) if n == 85 else ((4, 5) if n == 20 else (4, 4)))
    (d_n, cx, cy), g = build_map(pts, rows, cols, w, h)
    probe = np.asarray(json.load(open(probe_path))['points'], float).reshape(-1, 2)
    if probe.max() > 1.5:
        probe = probe / np.array([w, h])
    p = _dst_of(probe, d_n, cx, cy)                 # destination coords (fractions)
    mx, my = p[:, 0], p[:, 1]
    # deviation of the mapped probe from the straight line through its endpoints, in output fractions,
    # reported in pixels of a 3000-wide output
    a, b = np.array([mx[0], my[0]]), np.array([mx[-1], my[-1]])
    v = b - a
    dev = np.abs(v[0] * (my - a[1]) - v[1] * (mx - a[0])) / max(np.linalg.norm(v), 1e-12)
    scale = 3000.0
    print(f"{stem} probe {len(probe)} pts: deviation from straight -> median {np.median(dev)*scale:5.1f}px  "
          f"max {dev.max()*scale:5.1f}px  (output 3000 px wide)")


if __name__ == '__main__':
    main()

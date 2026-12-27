"""Developable-surface check on an annotated loop (Ishikawa lab 2013, BFS-Solo idea).

Paper is a developable surface; the dominant deformation in this corpus is curl into the
gutter, i.e. a generalized cylinder whose rulings are parallel to the fold chord. For a
cylinder all cross-sections are the same curve, and under projection the cross-section's
out-of-plane profile appears as the in-image sag of any edge that crosses the rulings.
Therefore the readable-top and readable-bottom edge sag profiles (deviation along the fold
direction, versus position across it) must match pointwise up to a constant offset.
A mis-traced edge breaks the match; a blown-out hidden stretch can be PREDICTED from the
visible opposite edge; a double pivot / kink near the gutter shows as a localised spike.

Loop points are stored as fractions of the ORIGINAL image with readable point ORDER, so the
script first rotates into the readable frame (the rotation whose top/bottom segments are
horizontal).

Usage: python scripts/session/developable_check.py <loop.json> [...]
Prints rms/max of (top sag - bottom sag) after offset removal, in fraction-of-height.
"""
import json
import sys

import numpy as np


def rot_k(pts, k):
    p = pts.copy()
    for _ in range(k):
        p = np.stack([p[:, 1], 1.0 - p[:, 0]], axis=1)
    return p


def to_readable(pts, corners):
    c = [int(i) % len(pts) for i in corners]
    best = None
    for k in range(4):
        p = rot_k(pts, k)
        segs = []
        for a, b in zip(c, c[1:] + [c[0]]):
            idx = list(range(a, b)) if a < b else list(range(a, len(p))) + list(range(0, b))
            segs.append(p[idx])
        top, right, bottom, left = segs
        score = (np.ptp(top[:, 1]) + np.ptp(bottom[:, 1])) / (np.ptp(top[:, 0]) + np.ptp(bottom[:, 0]) + 1e-9) \
            + (np.ptp(left[:, 0]) + np.ptp(right[:, 0])) / (np.ptp(left[:, 1]) + np.ptp(right[:, 1]) + 1e-9)
        if best is None or score < best[0]:
            best = (score, k, segs)
    return best[1], best[2]


def sag_profile(side, n=60):
    x, y = side[:, 0], side[:, 1]
    if x[-1] < x[0]:
        x, y = x[::-1], y[::-1]
    xs = np.linspace(x.min(), x.max(), n)
    ys = np.interp(xs, x, y)
    A = np.vstack([xs, np.ones(n)]).T
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    return xs, ys - A @ coef


def main():
    for path in sys.argv[1:]:
        rec = json.load(open(path))
        pts = np.asarray(rec["points"], float).reshape(-1, 2)
        if pts.max() > 1.5:
            pts = pts / pts.max()
        corners = rec.get("corners") or [0, len(pts) // 4, len(pts) // 2, 3 * len(pts) // 4]
        k, (top, right, bottom, left) = to_readable(pts, corners)
        xt, st = sag_profile(top)
        xb, sb = sag_profile(bottom)
        lo, hi = max(xt.min(), xb.min()), min(xt.max(), xb.max())
        xs = np.linspace(lo, hi, 60)
        d = np.interp(xs, xt, st) - np.interp(xs, xb, sb)
        d -= d.mean()
        print(f"{path.split('/')[-1]:44s} rot{k} rms {np.sqrt((d ** 2).mean()):.5f} "
              f"max {np.abs(d).max():.5f} (fraction of readable height)")


if __name__ == "__main__":
    main()

"""Developable-surface predictor for hidden edge stretches (Ishikawa lab 2013 idea).

For a page curled into the gutter (generalized cylinder, rulings parallel to the fold), the
readable-top and readable-bottom sag profiles of the SAME HALF match pointwise up to an
offset, because both are projections of one cross-section curve. Where one edge is hidden
(blown-out bag, white-on-white), its sag over the hidden stretch can therefore be PREDICTED
from the visible opposite edge - curvature included, not a straight extrapolation.

Self-check: the prediction is offered only if the two edges' sag profiles match over the
VISIBLE overlap of that half below --tol (fraction of readable height); otherwise the
cylinder hypothesis is rejected for that half (perspective-dominated or non-cylindrical
deformation) and the script says so instead of predicting.

Usage:
  python scripts/session/developable_fix.py <loop.json> --check
      per-half top/bottom sag-match rms (left half, right half; singles: whole width)
  python scripts/session/developable_fix.py <loop.json> --predict top|bottom LO HI [--write OUT]
      predict the named side's y over [LO,HI] (readable u) from the opposite side; print the
      delta in source px at the loop points inside the range; with --write, emit a corrected
      loop copy (points moved only inside the range, x kept).
"""
import argparse
import json

import numpy as np

from developable_check import rot_k, sag_profile


def sides_of(rec):
    pts = np.asarray(rec["points"], float).reshape(-1, 2)
    c = [int(i) % len(pts) for i in (rec.get("corners") or [0, len(pts) // 4, len(pts) // 2, 3 * len(pts) // 4])]
    best = None
    for k in range(4):
        p = rot_k(pts, k)
        segs = []
        for a, b in zip(c, c[1:] + [c[0]]):
            idx = list(range(a, b)) if a < b else list(range(a, len(p))) + list(range(0, b))
            segs.append(p[idx])
        t, r, bo, l = segs
        score = (np.ptp(t[:, 1]) + np.ptp(bo[:, 1])) / (np.ptp(t[:, 0]) + np.ptp(bo[:, 0]) + 1e-9) \
            + (np.ptp(l[:, 0]) + np.ptp(r[:, 0])) / (np.ptp(l[:, 1]) + np.ptp(r[:, 1]) + 1e-9)
        if best is None or score < best[0]:
            best = (score, k, segs)
    return best[2], best[1]


def profile(side, n=80):
    return sag_profile(side, n)


def half_match(t, b, lo, hi, n=60):
    xt, st = profile(t, n)
    xb, sb = profile(b, n)
    lo = max(lo, xt.min(), xb.min())
    hi = min(hi, xt.max(), xb.max())
    if hi - lo < 0.05:
        return None, None, None
    xs = np.linspace(lo, hi, n)
    a = np.interp(xs, xt, st)
    bb = np.interp(xs, xb, sb)
    d = a - bb
    return float(np.sqrt((d - d.mean()) ** 2).mean()), d.mean(), (xs, a, bb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loop")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--predict", choices=["top", "bottom"])
    ap.add_argument("lo", nargs="?", type=float, default=0.0)
    ap.add_argument("hi", nargs="?", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=0.002)
    ap.add_argument("--write")
    args = ap.parse_args()

    rec = json.load(open(args.loop))
    (top, right, bottom, left), k = sides_of(rec)
    piv = rec.get("pivot")
    pu = piv[0] if isinstance(piv, (list, tuple)) else (piv or {}).get("x", 0.5)
    halves = [("left", 0.0, pu), ("right", pu, 1.0)] if 0.05 < pu < 0.95 else [("whole", 0.0, 1.0)]

    if args.check:
        for name, lo, hi in halves:
            rms, off, _ = half_match(top, bottom, lo, hi)
            print(f"{name:6s} rms {'nan' if rms is None else round(rms, 5)} offset {'nan' if off is None else round(off, 5)}")
        return

    # predict
    lo, hi = args.lo, args.hi
    side = top if args.predict == "top" else bottom
    opp = bottom if args.predict == "top" else top
    # validate on the visible overlap: the part of the half outside [lo,hi]
    for name, hlo, hhi in halves:
        vis = [(hlo, min(lo, hhi)), (max(lo, hlo), hlo)]  # placeholder, replaced below
    vis_ranges = []
    for name, hlo, hhi in halves:
        if hi <= hlo or lo >= hhi:
            continue
        a, b = hlo, hhi
        for vlo, vhi in ((a, lo), (hi, b)):
            if vhi - vlo > 0.05:
                vis_ranges.append((name, vlo, vhi))
    ok = False
    for name, vlo, vhi in vis_ranges:
        rms, off, _ = half_match(top, bottom, vlo, vhi)
        if rms is None:
            continue
        print(f"visible overlap {name} [{vlo:.2f},{vhi:.2f}] rms {round(rms, 5)} (tol {args.tol})")
        if rms <= args.tol:
            ok = True
        else:
            print(f"  overlap {name} exceeds tol")
            return
    if not ok:
        print("REJECTED: no measurable visible overlap validated the cylinder hypothesis; no prediction")
        return
    # predict: opposite profile over [lo,hi], offset-aligned on the visible overlap
    xs_t, s_t = profile(top)
    xs_b, s_b = profile(bottom)
    vox = np.concatenate([np.linspace(vlo, vhi, 40) for _, vlo, vhi in vis_ranges]) if vis_ranges else np.linspace(lo, hi, 40)
    off = np.mean(np.interp(vox, xs_t, s_t) - np.interp(vox, xs_b, s_b))
    tgt = side
    ox, os_ = (xs_t, s_t) if args.predict == "top" else (xs_b, s_b)
    px, ps_ = (xs_b, s_b) if args.predict == "top" else (xs_t, s_t)
    pred_sag = np.interp(np.linspace(lo, hi, 60), px, ps_) + (off if args.predict == "top" else -off)
    # convert sag back to y: y = trend(x) + sag; recompute the side's own linear trend
    x, y = tgt[:, 0], tgt[:, 1]
    if x[-1] < x[0]:
        x, y = x[::-1], y[::-1]
    A = np.vstack([x, np.ones(len(x))]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    xsq = np.linspace(lo, hi, 60)
    pred_y = np.polyval(coef, xsq) * 0 + (np.polyval(coef, xsq) - 0)  # trend at xsq
    trend = A[:0]  # placeholder
    trend_y = coef[0] * xsq + coef[1]
    pred_y = trend_y + pred_sag
    # deltas at loop points inside range (readable frame)
    rot_pts = rot_k(np.asarray(rec["points"], float).reshape(-1, 2), k)
    c = [int(i) % len(rot_pts) for i in (rec.get("corners") or [0, len(rot_pts) // 4, len(rot_pts) // 2, 3 * len(rot_pts) // 4])]
    idxs = list(range(c[0], c[1])) if args.predict == "top" else list(range(c[2], c[3]))
    moved = 0
    out_pts = rot_pts.copy()
    for i in idxs:
        u, v = out_pts[i]
        if lo <= u <= hi:
            newv = float(np.interp(u, xsq, pred_y))
            delta_px = (newv - v)
            print(f"  idx {i:3d} u {u:.4f} v {v:.4f} -> {newv:.4f}  delta {delta_px:+.5f} frac")
            if args.write:
                out_pts[i, 1] = newv
                moved += 1
    if args.write:
        # rotate back
        inv = (4 - k) % 4
        back = rot_k(out_pts, inv)
        new = dict(rec)
        new["points"] = [[float(a), float(b)] for a, b in back]
        json.dump(new, open(args.write, "w"), indent=1)
        print(f"wrote {args.write} ({moved} points moved)")


if __name__ == "__main__":
    main()

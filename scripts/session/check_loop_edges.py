"""Is every loop point actually ON a paper edge, or harmlessly inside the paper margin?

A loop point is supposed to sit on the boundary of the sheet, so there must be a
strong edge within a few pixels of it. A point placed in the middle of a flat
region -- a blown-out plastic bag, a table, a white margin -- has no edge
nearby, and the warp then drags that foreign material into the frame.

225339 is the reference case: the pivot sat on a blown-out plastic bag
(BGR 255,255,255) about 200 px above the real paper edge, and the rectified
sheet carried a grey band above the gutter. A loop deliberately placed a few px
INSIDE the paper edge, on a featureless blank margin, is acceptable and is not
that defect.

For each point the strongest gradient is measured on BOTH sides along the local
perpendicular (inside the loop vs outside, using the signed polygon area to
orient the loop from its point order) within +-R px, and the colour of the
point, the inside sample band and the outside sample band is compared in Lab
with the page's paper colour (median of the brighter pixels inside the loop):

  ok           - strong edge present near the point (g >= --min on either side);
                 current behaviour, the point sits on the paper edge.
  inside-margin- featureless on both sides (g < --min inside and outside) but
                 the point/inside samples are continuous with interior paper
                 colour and the outside is not a foreign background: the loop
                 runs a few px inside a blank paper margin. Acceptable; reported
                 separately and NOT counted as weak.
  defect       - featureless and the point/inside/outside samples match a
                 background material (wood/table/bag/shadow: much darker,
                 hue-shifted, or a blown-out white patch distinguishable from
                 the paper deeper inside the loop). Counted as weak.

Usage:
  check_loop_edges.py LOOPDIR [--radius 40] [--min 12] [--json OUT.json]
  check_loop_edges.py LOOP.json [--radius 40] [--min 12] [--json OUT.json]
Prints per stem: points judged, defect count, inside-margin count, weakest
gradient, worst point and its class. `worst` is the most severe point:
defect before inside-margin before ok, then lowest gradient.
"""
import sys, json, glob, os
import numpy as np
import cv2

T_BG = 30.0          # Lab distance from page paper that means "foreign material"


def loop_points(path):
    d = json.load(open(path))
    if isinstance(d, dict) and 'points' in d:
        return d
    k = next(iter(d))
    return d[k]


def patch_lab(im, q, r=4):
    """Median Lab of a small BGR patch (converted lazily: only featureless points pay for it)."""
    x, y = int(round(q[0])), int(round(q[1]))
    h, w = im.shape[:2]
    if x < r or y < r or x >= w - r or y >= h - r:
        return None
    blk = im[y - r:y + r + 1, x - r:x + r + 1].reshape(1, -1, 3)
    lab = cv2.cvtColor(blk, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return np.median(lab, axis=0)


def med(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return np.median(np.asarray(vals, float), axis=0)


def dist(a, b):
    if a is None or b is None:
        return 0.0
    return float(np.linalg.norm(a - b))


def audit_loop(stem, path, radius, thresh):
    rec = loop_points(path)
    pts = np.asarray(rec['points'], float).reshape(-1, 2)
    src = f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg'
    im = cv2.imread(src)
    if im is None:
        return None
    h, w = im.shape[:2]
    if pts.max() <= 1.5:
        pts = pts * np.array([w, h])
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    # polygon orientation: signed shoelace area in image coords (y down);
    # positive = clockwise visually, interior normal = (-tan_y, tan_x)
    area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1)
                              - np.roll(pts[:, 0], -1) * pts[:, 1]))
    sgn = 1.0 if area > 0 else -1.0
    nxt = np.roll(pts, -1, axis=0)
    prv = np.roll(pts, 1, axis=0)
    tan = nxt - prv
    tn = np.linalg.norm(tan, axis=1)
    tn[tn < 1e-6] = 1.0
    tan = tan / tn[:, None]
    perp = np.stack([-tan[:, 1], tan[:, 0]], axis=1) * sgn   # points into the loop

    # global paper fallback, computed lazily only if a local reference is unavailable
    gpaper_cache = {}

    def gpaper():
        if 'v' not in gpaper_cache:
            xs = pts[:, 0]
            ys = pts[:, 1]
            x0, x1 = max(0, int(xs.min())), min(w, int(xs.max()) + 1)
            y0, y1 = max(0, int(ys.min())), min(h, int(ys.max()) + 1)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
            step = max(8, int(np.sqrt((x1 - x0) * (y1 - y0) / 40000.0)))
            ysamp, xsamp = np.mgrid[y0:y1:step, x0:x1:step]
            keep = m[ysamp, xsamp] > 0
            if keep.sum() < 10:
                gpaper_cache['v'] = np.array([200.0, 128.0, 128.0])
            else:
                px = im[ysamp[keep], xsamp[keep]].reshape(1, -1, 3)
                pl = cv2.cvtColor(px, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                L = pl[:, 0]
                bright = pl[L >= np.percentile(L, 60)]
                gpaper_cache['v'] = np.median(bright, axis=0)
        return gpaper_cache['v']

    grads, classes = [], []
    details = []
    for i, (p, pe) in enumerate(zip(pts, perp)):
        gi = 0.0
        for d in range(0, radius + 1, 2):
            x = int(p[0] + pe[0] * d); y = int(p[1] + pe[1] * d)
            if 0 <= x < w and 0 <= y < h:
                gi = max(gi, float(mag[y, x]))
        go = 0.0
        for d in range(0, radius + 1, 2):
            x = int(p[0] - pe[0] * d); y = int(p[1] - pe[1] * d)
            if 0 <= x < w and 0 <= y < h:
                go = max(go, float(mag[y, x]))
        gmax = max(gi, go)
        grads.append(gmax)

        if gmax >= thresh:
            cls = 'ok'
            bgd = 0.0
        else:
            c0 = patch_lab(im, p)
            cin = med([patch_lab(im, p + pe * d) for d in (8, 16, 24)])
            cout = med([patch_lab(im, p - pe * d) for d in (8, 16, 24)])
            cref = gpaper()
            # foreign background: point, inside or outside samples differ from paper
            d0 = dist(c0, cref)
            din = dist(cin, cref)
            dout = dist(cout, cref)
            bg_point = d0 > T_BG
            bg_in = din > T_BG
            bg_out = dout > T_BG
            if bg_point or bg_in or bg_out:
                cls = 'defect'
                bgd = max(d0, din if bg_in else 0.0, dout if bg_out else 0.0)
            else:
                cls = 'inside-margin'
                bgd = 0.0
        classes.append(cls)
        details.append({'idx': i, 'x': float(p[0]), 'y': float(p[1]),
                        'grad': float(gmax), 'grad_in': float(gi), 'grad_out': float(go),
                        'class': cls})

    defect_idx = [i for i, c in enumerate(classes) if c == 'defect']
    margin_idx = [i for i, c in enumerate(classes) if c == 'inside-margin']
    # worst: defect first, then inside-margin, then ok; within class, lowest gradient
    rank = {'defect': 0, 'inside-margin': 1, 'ok': 2}
    wi = min(range(len(pts)),
             key=lambda i: (rank[classes[i]], grads[i], i))
    return {'stem': stem, 'pts': len(pts), 'weak': len(defect_idx),
            'margin': len(margin_idx), 'min_grad': float(grads[wi]),
            'worst_idx': int(wi), 'worst_xy': [float(pts[wi][0]), float(pts[wi][1])],
            'worst_class': classes[wi], 'defect_indices': [int(i) for i in defect_idx],
            'margin_indices': [int(i) for i in margin_idx],
            'classes': {c: classes.count(c) for c in ('ok', 'inside-margin', 'defect')},
            'points': details}


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    target = args[0]
    radius = 40
    if '--radius' in args:
        radius = int(args[args.index('--radius') + 1])
    thresh = 12.0
    if '--min' in args:
        thresh = float(args[args.index('--min') + 1])
    json_out = args[args.index('--json') + 1] if '--json' in args else None

    if os.path.isfile(target) and target.endswith('.json'):
        paths = [target]
    else:
        paths = sorted(glob.glob(os.path.join(target, 'loop_*.json')))

    print(f"{'stem':28} {'pts':>4} {'weak':>5} {'marg':>5} {'min grad':>9} {'worst point (x,y)':>22} {'idx':>4}  class")
    bad, marg = [], []
    results = {}
    for path in paths:
        stem = os.path.basename(path)[5:-5]
        try:
            rec = audit_loop(stem, path, radius, thresh)
        except Exception as e:
            print(f"{stem:28} parse error: {e}")
            continue
        if rec is None:
            print(f"{stem:28} (source unreadable)")
            continue
        results[stem] = rec
        print(f"{stem:28} {rec['pts']:4d} {rec['weak']:5d} {rec['margin']:5d} "
              f"{rec['min_grad']:9.1f} ({rec['worst_xy'][0]:7.0f},{rec['worst_xy'][1]:7.0f}) "
              f"{rec['worst_idx']:4d}  {rec['worst_class']}")
        if rec['weak']:
            bad.append(rec)
        if rec['margin']:
            marg.append(rec)

    print(f"\n{len(bad)} stems have at least one defect point (weak)")
    for rec in bad:
        print(f"  {rec['stem']}: {rec['weak']} defect points, first {rec['defect_indices'][:8]}, "
              f"min grad {rec['min_grad']:.1f}, worst class {rec['worst_class']}")
    print(f"\n{len(marg)} stems have inside-margin points only (acceptable, not weak)")
    for rec in marg:
        print(f"  {rec['stem']}: {rec['margin']} inside-margin points, first {rec['margin_indices'][:8]}")

    if json_out:
        slim = {}
        for k, v in results.items():
            v2 = dict(v); v2.pop('points', None)
            slim[k] = v2
        json.dump(slim, open(json_out, 'w'), indent=1)


if __name__ == '__main__':
    main()

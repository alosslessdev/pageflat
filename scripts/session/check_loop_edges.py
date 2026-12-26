"""Is every loop point actually ON a paper edge?

A loop point is supposed to sit on the boundary of the sheet, so there must be a
strong edge within a few pixels of it. A point placed in the middle of a flat
region -- a blown-out plastic bag, a table, a white margin -- has no edge
nearby, and the warp then drags that foreign material into the frame.

225339 is the reference case: the pivot sat on a blown-out plastic bag
(BGR 255,255,255) about 200 px above the real paper edge, and the rectified
sheet carried a grey band above the gutter.

For each point: the strongest gradient within +-R px of it, along the local
perpendicular. A point on a paper edge scores high; a point in a flat region
scores low.

Usage: check_loop_edges.py LOOPDIR [--radius 40] [--min 12]
Prints per stem: points judged, weakest point's gradient, and the count below
the threshold.
"""
import sys, json, glob, os
import numpy as np
import cv2


def loop_points(path):
    d = json.load(open(path))
    if isinstance(d, dict) and 'points' in d:
        return d
    k = next(iter(d))
    return d[k]


def main():
    loop_dir = sys.argv[1]
    radius = 40
    if '--radius' in sys.argv:
        radius = int(sys.argv[sys.argv.index('--radius') + 1])
    thresh = 12.0
    if '--min' in sys.argv:
        thresh = float(sys.argv[sys.argv.index('--min') + 1])

    print(f"{'stem':28} {'pts':>4} {'weak':>5} {'min grad':>9} {'worst point (x,y)':>22}")
    bad = []
    for path in sorted(glob.glob(os.path.join(loop_dir, 'loop_*.json'))):
        stem = os.path.basename(path)[5:-5]
        try:
            rec = loop_points(path)
            pts = np.asarray(rec['points'], float).reshape(-1, 2)
        except Exception as e:
            print(f"{stem:28} parse error: {e}")
            continue
        src = f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg'
        im = cv2.imread(src)
        if im is None:
            print(f"{stem:28} (source unreadable)")
            continue
        h, w = im.shape[:2]
        if pts.max() <= 1.5:
            pts = pts * np.array([w, h])
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        # local tangent from neighbouring points, for the perpendicular window
        nxt = np.roll(pts, -1, axis=0)
        prv = np.roll(pts, 1, axis=0)
        tan = nxt - prv
        tn = np.linalg.norm(tan, axis=1)
        tn[tn < 1e-6] = 1.0
        tan = tan / tn[:, None]
        perp = np.stack([-tan[:, 1], tan[:, 0]], axis=1)

        grads = []
        for i, (p, pe) in enumerate(zip(pts, perp)):
            best = 0.0
            for d in range(-radius, radius + 1, 2):
                x = int(p[0] + pe[0] * d)
                y = int(p[1] + pe[1] * d)
                if 0 <= x < w and 0 <= y < h:
                    best = max(best, float(mag[y, x]))
            grads.append(best)
        grads = np.asarray(grads)
        weak = np.nonzero(grads < thresh)[0]
        wi = int(np.argmin(grads))
        print(f"{stem:28} {len(pts):4} {len(weak):5} {grads[wi]:9.1f} "
              f"({pts[wi][0]:7.0f},{pts[wi][1]:7.0f}) idx {wi}")
        if len(weak):
            bad.append((stem, len(weak), [int(i) for i in weak[:8]], grads[wi]))
    print(f"\n{len(bad)} stems have at least one point off an edge")
    for stem, n, idxs, g in bad:
        print(f"  {stem}: {n} weak points, first {idxs}, min grad {g:.1f}")


if __name__ == '__main__':
    main()

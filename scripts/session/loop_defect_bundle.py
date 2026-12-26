"""Render evidence for every loop point that is not on a paper edge.

A loop point must sit on the sheet's boundary, so a strong edge must be within
a few pixels of it. Points placed in flat material -- a blown-out plastic bag,
a table, a white margin -- have no edge nearby, and the warp then drags that
material into the rectified sheet.

225339 is the reference case: the pivot sat on a blown-out plastic bag about
200 px above the real paper edge, so the delivered sheet carried a grey band
above the gutter.

For each stem this writes:
  <out>/<stem>_full.jpg   the whole photograph, rotated to readable orientation,
                          with the loop drawn and the suspect point marked
  <out>/<stem>_zoom.jpg   a close crop around the suspect point, loop drawn
  <out>/<stem>.json       the loop, the suspect point index, and the reading

Usage: loop_defect_bundle.py LOOPDIR OUTDIR [--radius 40] [--min 12]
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
    loop_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    radius = 40
    if '--radius' in sys.argv:
        radius = int(sys.argv[sys.argv.index('--radius') + 1])
    thresh = 12.0
    if '--min' in sys.argv:
        thresh = float(sys.argv[sys.argv.index('--min') + 1])

    manifest = {}
    for path in sorted(glob.glob(os.path.join(loop_dir, 'loop_*.json'))):
        stem = os.path.basename(path)[5:-5]
        src = f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg'
        im = cv2.imread(src)
        if im is None:
            continue
        h, w = im.shape[:2]
        rec = loop_points(path)
        pts = np.asarray(rec['points'], float).reshape(-1, 2)
        if pts.max() <= 1.5:
            pts = pts * np.array([w, h])

        # readable orientation: the photo rotated 90 deg counter-clockwise
        r = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        q = np.stack([pts[:, 1], w - pts[:, 0]], axis=1)      # readable coords
        H, W = r.shape[:2]

        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        nxt, prv = np.roll(pts, -1, axis=0), np.roll(pts, 1, axis=0)
        tan = nxt - prv
        tn = np.linalg.norm(tan, axis=1)
        tn[tn < 1e-6] = 1.0
        tan = tan / tn[:, None]
        perp = np.stack([-tan[:, 1], tan[:, 0]], axis=1)

        grads = []
        for p, pe in zip(pts, perp):
            best = 0.0
            for d in range(-radius, radius + 1, 2):
                x = int(p[0] + pe[0] * d)
                y = int(p[1] + pe[1] * d)
                if 0 <= x < w and 0 <= y < h:
                    best = max(best, float(mag[y, x]))
            grads.append(best)
        grads = np.asarray(grads)
        weak = [int(i) for i in np.nonzero(grads < thresh)[0]]
        if not weak:
            continue
        wi = weak[0]

        # the readable crop around the suspect point
        rx, ry = q[wi]
        half = 700
        x0, x1 = max(0, int(rx - half)), min(W, int(rx + half))
        y0, y1 = max(0, int(ry - half)), min(H, int(ry + half))
        crop = r[y0:y1, x0:x1].copy()
        qq = q.copy()
        qq[:, 0] -= x0
        qq[:, 1] -= y0
        cv2.polylines(crop, [np.round(qq).astype(np.int32)], True, (0, 0, 255), 5)
        for i in weak:
            cv2.circle(crop, tuple(np.round(qq[i]).astype(int)), 40, (255, 0, 255), 6)
        cv2.imwrite(f'{out_dir}/{stem}_zoom.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 94])

        full = r.copy()
        cv2.polylines(full, [np.round(q).astype(np.int32)], True, (0, 0, 255), 7)
        for i in d_corners(rec):
            cv2.circle(full, tuple(np.round(q[i]).astype(int)), 45, (0, 255, 0), -1)
        for i in weak:
            cv2.circle(full, tuple(np.round(q[i]).astype(int)), 45, (255, 0, 255), -1)
        sc = 1600 / W
        cv2.imwrite(f'{out_dir}/{stem}_full.jpg',
                    cv2.resize(full, (1600, int(H * sc)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

        manifest[stem] = {
            'points': rec['points'],
            'corners': rec.get('corners'),
            'pivot': rec.get('pivot'),
            'order': rec.get('order'),
            'pages': rec.get('pages'),
            'suspect_indices': weak,
            'weakest_index': wi,
            'weakest_gradient': float(grads[wi]),
            'readable_position': [float(rx), float(ry)],
            'zoom_box_readable': [x0, y0, x1, y1],
        }
        print(f"{stem:28} weak {weak} min grad {grads[wi]:5.1f} at readable ({rx:.0f},{ry:.0f})")

    json.dump(manifest, open(f'{out_dir}/manifest.json', 'w'), indent=1)
    print(f"\n{len(manifest)} stems with suspect points -> {out_dir}")


def d_corners(rec):
    c = rec.get('corners') or []
    return [int(x) for x in c]


if __name__ == '__main__':
    main()

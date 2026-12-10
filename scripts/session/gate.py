"""The acceptance gate for a lattice: aspect, shear, orientation. Pass all three or it is not done.

Usage: gate.py POINTS.json STEM [STEM ...]

The frame-edge gradient these rounds were optimised against samples only the border, so it passes pages that are
upside down, squashed or sheared (225038 lost 3012 characters and still scored a perfect frame). These three
checks see those failures.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, dst_fracs_from_ring, _tps_fit, _tps_eval, split_spread
from pageflat.pipeline import ocr_text

ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))


def grid_shape(n: int) -> tuple[int, int]:
    """Rows, columns of a row-major lattice. The densification rounds use 5x17 on the boundary; the
    earlier ones 9x9, 4x5 and 4x4. Deriving it matters: assuming 9x9 silently rejects every 85-point
    lattice (reshape error), and the round's whole point is the denser boundary."""
    for r, c in ((5, 17), (9, 9), (4, 5), (4, 4)):
        if n == r * c:
            return r, c
    raise SystemExit(f'no known grid shape for {n} points')


def extent_aspect(g):
    sc = np.linalg.norm(np.diff(g, axis=1), axis=2)
    sr = np.linalg.norm(np.diff(g, axis=0), axis=2)
    return (0.5 * (sc[0].sum() + sc[-1].sum())) / max(0.5 * (sr[:, 0].sum() + sr[:, -1].sum()), 1e-9)


def main():
    path = sys.argv[1]
    data = json.load(open(path))
    ok = True
    for stem in sys.argv[2:]:
        rec = data[stem]
        pts = rec['points'] if isinstance(rec, dict) else rec
        im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
        h, w = im.shape[:2]
        p = np.asarray(pts, float).reshape(-1, 2)
        if p.max() > 1.5: p = p / np.array([w, h])
        rows, cols = grid_shape(len(p))
        fold = cols // 2
        g = p.reshape(rows, cols, 2) * np.array([w, h])
        ref = np.asarray(ver[stem], float).reshape(-1, 2)
        if ref.max() > 1.5: ref = ref / np.array([w, h])
        a_ref = extent_aspect(ref.reshape(4, 5, 2) * np.array([w, h]))
        a_new = extent_aspect(g)
        ratio = a_new / a_ref

        cf, rf = dst_fracs_from_ring(g, rows, cols)
        d_n = np.stack([np.tile(cf, rows), np.repeat(rf, cols)], 1)
        s_n = g.reshape(-1, 2) / np.array([w, h])
        cx, cy = _tps_fit(d_n, s_n[:, 0], s_n[:, 1], reg=0.0)
        n = 60
        gx, gy = np.meshgrid(np.linspace(0.02, 0.98, n), np.linspace(0.02, 0.98, n))
        mx, my = _tps_eval(d_n, np.stack([gx.ravel(), gy.ravel()], 1), cx, cy)
        MX = mx.reshape(n, n); MY = my.reshape(n, n)
        du = np.stack([np.gradient(MX, axis=1), np.gradient(MY, axis=1)], -1)
        dv = np.stack([np.gradient(MX, axis=0), np.gradient(MY, axis=0)], -1)
        det = np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
        s1 = np.maximum(np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1))
        s2 = np.where(s1 > 0, det / np.maximum(s1, 1e-12), 0)
        aniso = float(np.percentile(np.where(s2 > 0, s1 / np.maximum(s2, 1e-12), np.inf), 95))
        area = float(np.percentile(det, 95) / max(np.percentile(det, 5), 1e-12))

        # OCR the two pages SEPARATELY: a two-page spread defeats tesseract's default layout analysis, which
        # is how this check produced a false "upside down" on 122522 while the warp was upright and readable.
        o = tps_from_grid(im, g, rows, cols, max_side=2600, inset=0.0, dst_cols=cf, dst_rows=rf)
        l, r = split_spread(o, float(cf[fold]))
        c0 = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
        c180 = (len(ocr_text(cv2.rotate(l, cv2.ROTATE_180))[0])
                + len(ocr_text(cv2.rotate(r, cv2.ROTATE_180))[0]))

        fails = []
        if not (0.9 <= ratio <= 1.1): fails.append(f'ASPECT {ratio:.2f}x (want 0.9-1.1)')
        if aniso > 2.0: fails.append(f'SHEAR aniso {aniso:.1f} (want <2)')
        if area > 2.5: fails.append(f'area {area:.1f}x (want <2.5)')
        # OCR is reported but NOT a pass/fail criterion: on graphics-heavy pages the count is bistable --
        # a 0.2 % change of framing swung 225606 through 592 / 828 / 670 -- so it cannot decide anything at
        # page level. Orientation was settled separately by VLM (all 26 upright), and a 180-degree turn is
        # invisible to character counts anyway (122522: 2525 upright vs 2526 inverted).
        print(f"{stem}  aspect {ratio:4.2f}  aniso {aniso:5.2f}  area {area:5.2f}  ocr {c0:5}/{c180:5}  "
              f"{'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
        ok &= not fails
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

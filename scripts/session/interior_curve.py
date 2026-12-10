"""Add ONE intermediate interior curve where the sheet bulges between the boundary and the fold.

A bulge is a surface deformation inside the page: boundary-only and boundary+fold cannot reach it, which is why
225048's printed line stayed bowed at 46.4 px. The cure is an interior constraint that matches the surface feature:
trace the printed line that ought to be straight, and force it straight in the destination.

Scattered TPS constraints (not a lattice row):
  * the outer ring, mapped to the frame edges by arc length;
  * the fold column, mapped to a constant x;
  * the traced printed line, mapped to a straight horizontal line at its own mean height.

Usage: interior_curve.py STEM POINTS.json PROBE.json OUT.json [--split FOLD]
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import _tps_fit, _tps_eval, dst_fracs_from_ring, split_spread
from pageflat.pipeline import ocr_text


def build(stem, points_path, probe_path, split=None, out_size=2600):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None:
        raise SystemExit(f'cannot read {stem}')
    h, w = im.shape[:2]
    rec = json.load(open(points_path))[stem]
    p = np.asarray(rec['points'] if isinstance(rec, dict) else rec, float).reshape(-1, 2)
    if p.max() > 1.5:
        p = p / np.array([w, h])
    rows, cols = (5, 17) if len(p) == 85 else ((9, 9) if len(p) == 81 else (4, 5))
    g = p.reshape(rows, cols, 2) * np.array([w, h])
    cf, rf = dst_fracs_from_ring(g, rows, cols)
    fold = float(cf[cols // 2]) if split is None else float(split)

    # source -> (u,v) parameterisation through the existing lattice
    d_n = np.stack([np.tile(cf, rows), np.repeat(rf, cols)], 1)
    s_n = g.reshape(-1, 2) / np.array([w, h])
    cx, cy = _tps_fit(d_n, s_n[:, 0], s_n[:, 1], reg=0.0)

    # constraints: ring + fold column + the traced printed line
    src, dst = [], []
    ring = list(g[0, :]) + list(g[-1, :]) + list(g[1:-1, 0]) + list(g[1:-1, -1])
    ring_uv = ([(cf[c], rf[0]) for c in range(cols)] + [(cf[c], rf[-1]) for c in range(cols)]
               + [(cf[0], rf[r]) for r in range(1, rows - 1)] + [(cf[-1], rf[r]) for r in range(1, rows - 1)])
    for q, uvp in zip(ring, ring_uv):
        src.append(q); dst.append(uvp)
    for r in range(1, rows - 1):
        src.append(g[r, cols // 2]); dst.append((fold, rf[r]))

    probe = np.asarray(json.load(open(probe_path))['points'], float).reshape(-1, 2)
    if probe.max() > 1.5:
        probe = probe / np.array([w, h])
    pu, pv = _tps_eval(d_n, probe, cx, cy)
    v_line = float(np.median(pv))                      # the line is printed straight: one height for all of it
    # Resample to a dozen stations. Feeding all 76 traced points to an unregularised TPS makes the surface
    # oscillate between neighbours (measured: anisotropy 20x, area 49x) -- the shear was the sampling, not the
    # constraint. Fewer, evenly spaced stations describe the same bow without the inter-point ringing.
    k = 13
    idx = np.linspace(0, len(probe) - 1, k).round().astype(int)
    for i in idx:
        src.append(probe[i] * np.array([w, h])); dst.append((float(pu[i]), v_line))

    src = np.asarray(src, float); dst = np.asarray(dst, float)
    keep = np.ones(len(src), bool)                     # drop coincident points (shared corners)
    seen = []
    for i, q in enumerate(src):
        if any(np.linalg.norm(q - z) < 1e-6 for z in seen):
            keep[i] = False
        else:
            seen.append(q)
    src, dst = src[keep], dst[keep]

    oh = max(8, int(round(out_size * h / max(w, 1))))
    cx2, cy2 = _tps_fit(dst, src[:, 0], src[:, 1], reg=0.0)
    gx, gy = np.meshgrid(np.linspace(0, 1, out_size), np.linspace(0, 1, oh))
    mx, my = _tps_eval(dst, np.stack([gx.ravel(), gy.ravel()], 1), cx2, cy2)
    sheet = cv2.remap(im, mx.reshape(oh, out_size).astype(np.float32),
                      my.reshape(oh, out_size).astype(np.float32), cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)

    # report: straightness of the constrained line, anisotropy, area variation
    qx, qy = _tps_eval(dst, probe * np.array([w, h]), cx2, cy2)   # probe is fractions; fit is pixels
    a, b = np.array([qx[0], qy[0]]), np.array([qx[-1], qy[-1]])
    v = b - a
    dev = np.abs(v[0] * (qy - a[1]) - v[1] * (qx - a[0])) / max(np.linalg.norm(v), 1e-12)
    n = 60
    JX, JY = gx[:n, :n], gy[:n, :n]
    d1, d2 = np.stack([mx.reshape(oh, out_size), my.reshape(oh, out_size)], -1)[0, :, :], None
    MX = mx.reshape(oh, out_size); MY = my.reshape(oh, out_size)
    du = np.stack([np.gradient(MX, axis=1), np.gradient(MY, axis=1)], -1)
    dv = np.stack([np.gradient(MX, axis=0), np.gradient(MY, axis=0)], -1)
    det = np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
    s1 = np.maximum(np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1))
    s2 = np.where(s1 > 0, det / np.maximum(s1, 1e-12), 0)
    aniso = float(np.percentile(np.where(s2 > 0, s1 / np.maximum(s2, 1e-12), np.inf), 95))
    area = float(np.percentile(det, 95) / max(np.percentile(det, 5), 1e-12))

    l, r = split_spread(sheet, fold)
    c = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
    json.dump({'points': [], 'note': 'scattered constraints; see interior_curve.py',
               'probe_dev_max_px': float(dev.max() * 3000), 'probe_dev_median_px': float(np.median(dev) * 3000),
               'aniso': aniso, 'area': area, 'fold': fold, 'ocr': c},
              open(f'/home/asdf/pagedewarp/work/lat_curve_{stem[-6:]}.json', 'w'), indent=1)
    cv2.imwrite(f'/home/asdf/pagedewarp/work/nest/{stem}_curve.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{stem}: probe dev median {np.median(dev)*3000:5.1f}px max {dev.max()*3000:5.1f}px | "
          f"aniso {aniso:4.2f} area {area:4.2f} | OCR {c}")


if __name__ == '__main__':
    a = sys.argv[1:]
    build(a[0], a[1], a[2], split=(float(a[3]) if len(a) > 3 else None))

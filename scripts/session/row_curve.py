"""Add one interior curve as an extra lattice row, using the proven warp path.

The bulge is a printed line that bows. A boundary-only or boundary+fold warp cannot reach it (225048 stayed at
46.4 px). Inserting a row puts the constraint where the deformation is, and keeps tps_from_grid and the gate
unchanged.

Coordinates are explicit throughout: PROBE is loaded and converted once to fractions.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, split_spread, dst_fracs_from_ring, _tps_fit, _tps_eval
from pageflat.pipeline import ocr_text

stem, pts_path, probe_path = sys.argv[1], sys.argv[2], sys.argv[3]
im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
h, w = im.shape[:2]

rec = json.load(open(pts_path))[stem]
p = np.asarray(rec['points'] if isinstance(rec, dict) else rec, float).reshape(-1, 2)
if p.max() > 1.5:                     # lattice may be pixels or fractions
    p = p / np.array([w, h])
g = p.reshape(5, 17, 2) * np.array([w, h])        # PIXELS for the warp
cf, rf = dst_fracs_from_ring(g, 5, 17)

probe = np.asarray(json.load(open(probe_path))['points'], float).reshape(-1, 2)
if probe.max() > 1.5:                 # probe may be pixels
    probe_frac = probe / np.array([w, h])
else:
    probe_frac = probe
probe_px = probe_frac * np.array([w, h])

# The line's height and position come from the BOUNDARY GEOMETRY, not from an interior TPS evaluated away from
# its knots. For each traced point: project it onto the top edge to get u, then measure how far it lies between
# the top edge T(u) and the bottom edge B(u). This is exact by construction where the interior TPS was wrong by
# ~0.2 in v (1306 px), which kinked the lattice and tore the page.
top = g[0]; bot = g[-1]

def edge_at(edge, us):
    seg = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)]); t /= max(t[-1], 1e-9)
    return np.stack([np.interp(us, t, edge[:, 0]), np.interp(us, t, edge[:, 1])], 1), t

def nearest_u(edge, q):
    d = np.linalg.norm(edge - q, axis=1)
    return int(np.argmin(d))

seg_t = np.linalg.norm(np.diff(top, axis=0), axis=1)
t_arc = np.concatenate([[0.0], np.cumsum(seg_t)]); t_arc /= max(t_arc[-1], 1e-9)
pu = np.array([t_arc[nearest_u(top, q)] for q in probe_px])
Tu, _ = edge_at(top, pu)
Bu, _ = edge_at(bot, pu)
den = np.maximum(((Bu - Tu) ** 2).sum(1), 1e-9)
pv = ((probe_px - Tu) * (Bu - Tu)).sum(1) / den
v_line = float(np.median(pv))
u_lo, u_hi = float(pu.min()), float(pu.max())
j = int(np.clip(np.searchsorted(rf, v_line) - 1, 0, len(rf) - 2))
t = float((v_line - rf[j]) / max(rf[j + 1] - rf[j], 1e-9))
if not (0.0 <= t <= 1.0) or not (rf[j] < v_line < rf[j + 1]):
    raise SystemExit(f'line at v={v_line:.3f} does not fit between rows {j},{j+1} ({rf[j]:.3f},{rf[j+1]:.3f})')

def row_at_u(row, us):
    us = np.atleast_1d(us)
    return np.stack([np.interp(us, cf, row[:, 0]), np.interp(us, cf, row[:, 1])], 1)

row = np.zeros((17, 2))
for c in range(17):
    u = cf[c]
    if u_lo <= u <= u_hi:
        row[c] = [np.interp(u, pu, probe_px[:, 0]), np.interp(u, pu, probe_px[:, 1])]
    else:
        row[c] = (1 - t) * row_at_u(g[j], [u])[0] + t * row_at_u(g[j + 1], [u])[0]
base = (1 - t) * row_at_u(g[j], pu) + t * row_at_u(g[j + 1], pu)
fit_err = float(np.mean(np.linalg.norm(base - probe_px, axis=1)))

g6 = np.concatenate([g[:j + 1], row[None], g[j + 1:]], axis=0)
rf6 = np.concatenate([rf[:j + 1], [v_line], rf[j + 1:]])
assert g6.shape == (6, 17, 2) and len(rf6) == 6 and np.all(np.diff(rf6) > 0), rf6

o = tps_from_grid(im, g6, 6, 17, max_side=2600, inset=0.0, dst_cols=cf, dst_rows=rf6)
fold = float(cf[8])
l, r = split_spread(o, fold)
c_ocr = len(ocr_text(l)[0]) + len(ocr_text(r)[0])

d6 = np.stack([np.tile(cf, 6), np.repeat(rf6, 17)], 1)
s6 = g6.reshape(-1, 2) / np.array([w, h])
cx6, cy6 = _tps_fit(d6, s6[:, 0], s6[:, 1], reg=0.0)
qx, qy = _tps_eval(d6, probe_frac, cx6, cy6)
a, b = np.array([qx[0], qy[0]]), np.array([qx[-1], qy[-1]])
v = b - a
dev = np.abs(v[0] * (qy - a[1]) - v[1] * (qx - a[0])) / max(np.linalg.norm(v), 1e-12)

MD = np.stack([np.gradient(qx), np.gradient(qy)], 1)  # unused; anisotropy reported by gate.py
print(f"{stem}: row between {j},{j+1} at v={v_line:.3f} t={t:.2f} (base fit {fit_err:.0f}px) | "
      f"probe dev median {np.median(dev)*3000:5.1f}px max {dev.max()*3000:5.1f}px | OCR {c_ocr}")
json.dump({'points': g6.reshape(-1, 2).tolist(), 'dst_rows': rf6.tolist(), 'dst_cols': cf.tolist(),
           'fold': fold, 'ocr': c_ocr, 'probe_dev_max_px': float(dev.max() * 3000),
           'probe_dev_median_px': float(np.median(dev) * 3000)},
          open(f'/home/asdf/pagedewarp/work/lat6x17_{stem[-6:]}.json', 'w'), indent=1)
cv2.imwrite(f'/home/asdf/pagedewarp/work/nest/{stem}_6x17.jpg', o, [cv2.IMWRITE_JPEG_QUALITY, 92])

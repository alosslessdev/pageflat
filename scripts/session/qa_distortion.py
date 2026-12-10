"""Flag lattices whose warp shears or squashes the page, from the map itself.

A TPS through mutually inconsistent knots does not fail loudly: it produces a smooth but twisted page whose
frame still sits on the edge, so the gradient check passes and only the text shows the damage (225038 lost
3012 characters this way). The Jacobian of the map says it directly: for a faithful rectification the local
scale is near-isotropic and varies little across the page.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import dst_fracs_from_ring, _tps_fit, _tps_eval

ada = json.load(open('/home/asdf/pagedewarp/work/lat81_final.json'))
rows = []
for stem in sorted(ada):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    h, w = im.shape[:2]
    p = np.asarray(ada[stem]['points'], float).reshape(-1, 2)
    if p.max() > 1.5: p = p / np.array([w, h])
    g = p.reshape(9, 9, 2) * np.array([w, h])
    cf, rf = dst_fracs_from_ring(g, 9, 9)
    d_n = np.stack([np.tile(cf, 9), np.repeat(rf, 9)], 1)
    s_n = g.reshape(-1, 2) / np.array([w, h])
    cx, cy = _tps_fit(d_n, s_n[:, 0], s_n[:, 1], reg=0.0)
    n = 60
    gx, gy = np.meshgrid(np.linspace(0.02, 0.98, n), np.linspace(0.02, 0.98, n))
    mx, my = _tps_eval(d_n, np.stack([gx.ravel(), gy.ravel()], 1), cx, cy)
    MX = mx.reshape(n, n); MY = my.reshape(n, n)
    du = np.stack([np.gradient(MX, axis=1), np.gradient(MY, axis=1)], -1)   # per unit u
    dv = np.stack([np.gradient(MX, axis=0), np.gradient(MY, axis=0)], -1)   # per unit v
    # local area scale and anisotropy of the 2x2 Jacobian
    det = np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
    # singular values via |a|,|b| and det
    na = np.linalg.norm(du, axis=-1); nb = np.linalg.norm(dv, axis=-1)
    s1 = np.maximum(na, nb); s2 = np.where(s1 > 0, det / np.maximum(s1, 1e-12), 0)
    aniso = np.where(s2 > 0, s1 / np.maximum(s2, 1e-12), np.inf)
    var = float(np.percentile(det, 95) / max(np.percentile(det, 5), 1e-12))
    a95 = float(np.percentile(aniso, 95))
    flag = []
    if a95 > 2.0: flag.append(f'anisotropy p95 {a95:.2f}')
    if var > 2.5: flag.append(f'area varies {var:.2f}x')
    rows.append(f"{stem:24} aniso p95 {a95:5.2f}  area p95/p5 {var:5.2f}  {'  <-- ' + ', '.join(flag) if flag else ''}")
open('/home/asdf/pagedewarp/work/qa_distortion_out.txt', 'w').write("\n".join(rows))
print("\n".join(r for r in rows if '<--' in r))
print(f"\n{sum(1 for r in rows if '<--' in r)} of {len(rows)} lattices distorted")

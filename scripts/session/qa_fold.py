"""Detect a lattice whose cells fold over themselves.

225038's grid lines cross (visible when drawn), which means rows or columns are out of order: a cell traverses
in the wrong direction and the cell quadrilateral has the opposite signed area to its neighbours. That cannot
be cured by any warp, so it must be caught on the lattice.
"""
import sys, json
import numpy as np
import cv2

ada = json.load(open('/home/asdf/pagedewarp/work/lat81_final.json'))
ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))
rows = []
for stem in sorted(ada):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    h, w = im.shape[:2]
    p = np.asarray(ada[stem]['points'], float).reshape(-1, 2)
    if p.max() > 1.5: p = p / np.array([w, h])
    g = p.reshape(9, 9, 2) * np.array([w, h])
    # signed area of every cell, traversed (r,c) -> (r,c+1) -> (r+1,c+1) -> (r+1,c)
    a = g[:-1, :-1]; b = g[:-1, 1:]; c = g[1:, 1:]; d = g[1:, :-1]
    def cross(u, v): return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    area = 0.5 * (cross(a, b) + cross(b, c) + cross(c, d) + cross(d, a))
    signs = np.sign(area)
    bad = int((signs != np.sign(np.median(area))).sum())
    # also: any near-zero cell (degenerate)
    tiny = int((np.abs(area) < 0.1 * np.median(np.abs(area))).sum())
    flag = []
    if bad: flag.append(f'{bad} cells inverted')
    if tiny: flag.append(f'{tiny} degenerate cells')
    rows.append(f"{stem:24} inverted {bad:3d}  degenerate {tiny:3d}  {'  <-- ' + ', '.join(flag) if flag else ''}")
open('/home/asdf/pagedewarp/work/qa_fold_out.txt', 'w').write("\n".join(rows))
for r in rows:
    if '<--' in r: print(r)
print(f"\n{sum(1 for r in rows if '<--' in r)} of {len(rows)} lattices cross themselves")

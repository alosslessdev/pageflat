"""Per-page comparison at fixed source scale: 4x5 ring against the adaptive 9x9.

The two totals differ by 15 %, but the per-page numbers already show wins and losses in both directions, so
the aggregate is hiding the structure. This prints both per page and groups by who wins.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, split_spread, fold_columns, dst_fracs_from_ring
from pageflat.pipeline import ocr_text

K = 0.5
ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))
ada = json.load(open('/home/asdf/pagedewarp/work/lat81_v2.json'))
der = json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))

def run(im, pts, rows, cols, fold):
    h, w = im.shape[:2]
    g = np.asarray(pts, float).reshape(-1, 2)
    if g.max() > 1.5: g = g / np.array([w, h])
    g = g.reshape(rows, cols, 2) * np.array([w, h])
    span = max(np.ptp(g[..., 0]), np.ptp(g[..., 1]))
    if rows == 9:
        cf, rf = dst_fracs_from_ring(g, rows, cols)
        o = tps_from_grid(im, g, rows, cols, max_side=int(span * K), inset=0.0, dst_cols=cf, dst_rows=rf)
        at = float(cf[4])
    else:
        o = tps_from_grid(im, g, rows, cols, max_side=int(span * K), inset=0.0, dst_cols=fold_columns(fold))
        at = fold
    l, r = split_spread(o, at)
    return len(ocr_text(l)[0]) + len(ocr_text(r)[0]), o.shape

rows_out = []
t4 = t9 = 0
g4 = g9 = 0
for stem in sorted(ver):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    fold = der[stem]['fold']
    p20 = np.asarray(ver[stem], float).reshape(-1, 2)
    p81 = np.asarray(ada[stem]['points'], float).reshape(-1, 2)
    c4, s4 = run(im, p20, 4, 5, fold)
    c9, s9 = run(im, p81, 9, 9, fold)
    t4 += c4; t9 += c9
    tag = '9x9' if c9 > c4 else '4x5'
    if c9 > c4: g9 += 1
    else: g4 += 1
    rows_out.append(f"{stem:24} 4x5 {c4:5} {s4[1]}x{s4[0]}   9x9 {c9:5} {s9[1]}x{s9[0]}   ({c9-c4:+5}) better: {tag}")
rows_out.append(f"TOTAL 4x5 {t4}  9x9 {t9} ({t9-t4:+})  |  9x9 better on {g9}, 4x5 better on {g4}")
open('/home/asdf/pagedewarp/work/compare_pages_v2_out.txt', 'w').write("\n".join(rows_out))
print("\n".join(rows_out[-1:]))

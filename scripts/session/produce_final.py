"""Produce the final page images for all 26 spreads, using the measured per-page policy.

  * 4x5 ring (boundary + fold) by default;
  * 5x17 dense boundary where a long edge curls (225038, 225358);
  * 5x17 + soft interior line where the sheet bulges between edge and crease (225048, 225112).

Writes work/final_pages/<stem>_p1.png and _p2.png.
"""
import sys, json, os
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
sys.path.insert(0, '/home/asdf/pagedewarp/work')
from pageflat.edges import tps_from_grid, split_spread, fold_columns, dst_fracs_from_ring
from soft_curve import build as soft_build

ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))
der = json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))
DENSE = {'IMG_20260506_225038': 'lat85_225038.json', 'IMG_20260506_225358': 'lat85_s0.json'}
SOFT = {'IMG_20260506_225048': 's0probe_048.json', 'IMG_20260506_225112': 's0probe_112.json'}
OUT = '/home/asdf/pagedewarp/work/final_pages'
os.makedirs(OUT, exist_ok=True)
MS = 3000

done = 0
for stem in sorted(ver):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    h, w = im.shape[:2]
    fold = der[stem]['fold']
    if stem in SOFT:
        soft_build(stem, '/home/asdf/pagedewarp/work/lat85_s0.json',
                   f'/home/asdf/pagedewarp/work/{SOFT[stem]}', 1e-2)
        sheet = cv2.imread(f'/home/asdf/pagedewarp/work/nest/{stem}_soft.jpg')
        at = fold
    else:
        if stem in DENSE:
            rec = json.load(open(f'/home/asdf/pagedewarp/work/{DENSE[stem]}'))[stem]
            pts = rec['points'] if isinstance(rec, dict) else rec
            rows, cols = 5, 17
        else:
            pts = ver[stem]; rows, cols = 4, 5
        p = np.asarray(pts, float).reshape(-1, 2)
        if p.max() <= 1.5: p = p * np.array([w, h])
        g = p.reshape(rows, cols, 2)
        if cols == 17:
            cf, rf = dst_fracs_from_ring(g, rows, cols); at = float(cf[8])
            sheet = tps_from_grid(im, g, rows, cols, max_side=MS, inset=0.0, dst_cols=cf, dst_rows=rf)
        else:
            at = fold
            sheet = tps_from_grid(im, g, rows, cols, max_side=MS, inset=0.0, dst_cols=fold_columns(fold))
    l, r = split_spread(sheet, at)
    cv2.imwrite(f'{OUT}/{stem}_p1.png', l); cv2.imwrite(f'{OUT}/{stem}_p2.png', r)
    done += 1
print(f'wrote {done} spreads (2 pages each) to {OUT}')

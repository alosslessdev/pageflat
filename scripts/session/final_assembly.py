"""Assemble the best per-page configuration and score all 26 spreads.

Per-page policy, from the measurements:
  * 4x5 ring (boundary + fold) by default -- the best general configuration;
  * 5x17 dense boundary where a long edge genuinely curls (225038, 225358);
  * 5x17 + soft interior line where the sheet bulges between edge and crease (225048, 225112).

Compared against the 4x5 everywhere and the mask quad.
"""
import sys, json, glob
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
sys.path.insert(0, '/home/asdf/pagedewarp/work')
from pageflat.edges import tps_from_grid, split_spread, fold_columns, dst_fracs_from_ring
from pageflat.pipeline import ocr_text
from soft_curve import build as soft_build

ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))
der = json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))
# only the two pages whose probe measurably improved (225038 20.9 -> 3.4 px, 225358 4.1 -> 3.7 px);
# the others in the curl round showed no gain and keep the 4x5.
DENSE = {'IMG_20260506_225038': 'lat85_225038.json',
         'IMG_20260506_225358': 'lat85_s0.json'}
SOFT = {'IMG_20260506_225048': 's0probe_048.json', 'IMG_20260506_225112': 's0probe_112.json'}
SOFT_PTS = 'lat85_s0.json'


def chars_lattice(im, pts, rows, cols, fold):
    h, w = im.shape[:2]
    p = np.asarray(pts, float).reshape(-1, 2)
    if p.max() <= 1.5: p = p * np.array([w, h])
    g = p.reshape(rows, cols, 2)
    if cols == 17:
        cf, rf = dst_fracs_from_ring(g, rows, cols); at = float(cf[8])
        o = tps_from_grid(im, g, rows, cols, max_side=3000, inset=0.0, dst_cols=cf, dst_rows=rf)
    else:
        at = fold
        o = tps_from_grid(im, g, rows, cols, max_side=3000, inset=0.0, dst_cols=fold_columns(fold))
    l, r = split_spread(o, at)
    return len(ocr_text(l)[0]) + len(ocr_text(r)[0])


rows_out, t_best = [], 0
for stem in sorted(ver):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    fold = der[stem]['fold']
    c45 = chars_lattice(im, ver[stem], 4, 5, fold)
    if stem in SOFT:
        r = soft_build(stem, f'/home/asdf/pagedewarp/work/{SOFT_PTS}',
                       f'/home/asdf/pagedewarp/work/{SOFT[stem]}', 1e-2)
        c = r['ocr']; how = '5x17+soft'
    elif stem in DENSE:
        d = json.load(open(f'/home/asdf/pagedewarp/work/{DENSE[stem]}'))
        if stem not in d:
            c = c45; how = '4x5'
        else:
            rec = d[stem]
            pts = rec['points'] if isinstance(rec, dict) else rec
            c = chars_lattice(im, pts, 5, 17, fold); how = '5x17'
    else:
        c = c45; how = '4x5'
    qs = sorted(glob.glob(f'/home/asdf/pagedewarp/work/final_mask/{stem}_p*.png'))
    cq = sum(len(ocr_text(cv2.imread(x))[0]) for x in qs)
    t_best += c
    rows_out.append(f"{stem:24} {how:10} best {c:5}  4x5 {c45:5}  quad {cq:5}  ({c-c45:+5})")
open('/home/asdf/pagedewarp/work/final_assembly_out.txt', 'w').write("\n".join(rows_out))
print("\n".join(rows_out[-3:]))
print(f"TOTAL best {t_best}")

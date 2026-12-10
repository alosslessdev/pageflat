"""Stretch the 4x5 sheet to the PREDICTED page shape, now that output sizing is correct.

Previously this lost 5 % (38 352 vs 40 400), but that run predated the fix that sizes the output from the ring's
edge extent instead of the median knot spacing, so it was measuring a bug. With correct sizing, `aspect` only
changes the ratio, never the scale.

Predicted sheet shape = 2 x the mask quad's measured page aspect (a spread is two pages), falling back to twice
the corpus median when the quad's value is implausible.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, split_spread, fold_columns
from pageflat.pipeline import ocr_text

ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))
der = json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))
qasp = json.load(open('/home/asdf/pagedewarp/work/quad_aspect.json'))
med = float(np.median(list(qasp.values())))
force = '--force' in sys.argv

tot = 0
rows = []
for stem in sorted(ver):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    h, w = im.shape[:2]
    fold = der[stem]['fold']
    p = np.asarray(ver[stem], float).reshape(-1, 2)
    if p.max() > 1.5: p = p / np.array([w, h])
    kw = {}
    if force:
        pa = qasp.get(stem, med)
        kw['aspect'] = 2.0 * pa if 0.55 <= pa <= 0.95 else 2.0 * med
    o = tps_from_grid(im, p.reshape(4, 5, 2) * np.array([w, h]), 4, 5,
                      max_side=3000, inset=0.0, dst_cols=fold_columns(fold), **kw)
    l, r = split_spread(o, fold)
    c = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
    tot += c
    rows.append(f"{stem:24} {o.shape[1]}x{o.shape[0]} aspect {o.shape[1]/o.shape[0]:5.2f} chars {c:5}")
rows.append(f"TOTAL {tot}  ({'predicted shape' if force else 'edge extent'})")
open(f"/home/asdf/pagedewarp/work/shape_{'on' if force else 'off'}.txt", 'w').write("\n".join(rows))
print(rows[-1])

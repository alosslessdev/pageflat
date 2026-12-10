"""Stretch each sheet to its predicted page shape instead of to whatever the lattice's span implies.

The grid is the page's pixels: its outer ring is the paper edge, and the paper is a rectangle of known
proportion. So the destination should be that rectangle, not the ring's accidental span -- a ring with bunched
rows produces a 1.95x-too-wide page (225025) even though every knot sits on the paper edge.

The predicted shape comes from the mask quad's measured page aspect, doubled for a two-page sheet.
"""
import sys, json, glob
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, split_spread, dst_fracs_from_ring
from pageflat.pipeline import ocr_text

ada = json.load(open('/home/asdf/pagedewarp/work/lat81_final.json'))
qasp = json.load(open('/home/asdf/pagedewarp/work/quad_aspect.json'))
med = float(np.median(list(qasp.values())))
use_aspect = '--aspect' in sys.argv

tot = 0
rows = []
for stem in sorted(ada):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    h, w = im.shape[:2]
    p = np.asarray(ada[stem]['points'], float).reshape(-1, 2)
    if p.max() > 1.5: p = p / np.array([w, h])
    g = p.reshape(9, 9, 2) * np.array([w, h])
    cf, rf = dst_fracs_from_ring(g, 9, 9)
    kw = {}
    pa = qasp.get(stem, med)
    sheet = 2.0 * pa if 0.55 <= pa <= 0.95 else 2.0 * med   # implausible quad falls back to the corpus median
    if use_aspect:
        kw['aspect'] = sheet
    o = tps_from_grid(im, g, 9, 9, max_side=3000, inset=0.0, dst_cols=cf, dst_rows=rf, **kw)
    l, r = split_spread(o, float(cf[4]))
    c = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
    tot += c
    rows.append(f"{stem:24} {o.shape[1]:4d}x{o.shape[0]:4d}  aspect {o.shape[1]/o.shape[0]:5.2f}  chars {c:5}")
rows.append(f"TOTAL {tot}  ({'predicted aspect' if use_aspect else 'lattice span'})")
open(f"/home/asdf/pagedewarp/work/aspect_eval_{'on' if use_aspect else 'off'}.txt", 'w').write("\n".join(rows))
print(rows[-1])

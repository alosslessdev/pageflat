"""Final comparison across every spread: 4x5 ring, adaptive 9x9, and the mask quad.

All lattice renders use the same max_side and the same inset convention so the text counts are comparable;
the quad's own outputs are at full resolution, which is flagged rather than corrected.
"""
import sys, json, glob
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, split_spread, fold_columns, dst_fracs_from_ring, _tps_fit, _tps_eval
from pageflat.pipeline import ocr_text
from edge_gradient import grad_mag, side_scores

MS = 3000
der = json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))
ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))
adaptive = {}
for f in ('lat81_all.json', 'lat81_r0.json', 'lat81_r1.json', 'lat81_b0.json', 'lat81_b1.json',
          'lat81_b2.json', 'lat81_b3.json', 'lat81_b4.json'):
    try:
        adaptive.update(json.load(open('/home/asdf/pagedewarp/work/' + f)))
    except Exception:
        pass

def pct(lat, stem):
    r = lat.get(stem)
    if r is None: return None
    r = r['points'] if isinstance(r, dict) else r
    return np.asarray(r, float).reshape(-1, 2)

def warp25(im, p20, f):
    h, w = im.shape[:2]
    return tps_from_grid(im, p20.reshape(4, 5, 2) * np.array([w, h]), 4, 5, max_side=MS,
                         inset=0.0, dst_cols=fold_columns(f)), f

def warp99(im, p81, f):
    h, w = im.shape[:2]
    g = p81.reshape(9, 9, 2) * np.array([w, h])
    cf, rf = dst_fracs_from_ring(g, 9, 9)
    o = tps_from_grid(im, g, 9, 9, max_side=MS, inset=0.0, dst_cols=cf, dst_rows=rf)
    return o, float(cf[4])

rows = []
t25 = t99 = tq = 0
n99 = 0
g25 = {'top': [], 'bottom': [], 'left': [], 'right': []}
g99 = {'top': [], 'bottom': [], 'left': [], 'right': []}
for stem in sorted(ver):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    f = der[stem]['fold']
    p20 = pct(ver, stem)
    o25, at25 = warp25(im, p20, f)
    l, r = split_spread(o25, at25)
    c25 = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
    t25 += c25
    p81 = pct(adaptive, stem)
    c99 = None
    if p81 is not None and len(p81) == 81:
        o99, at99 = warp99(im, p81, f)
        l, r = split_spread(o99, at99)
        c99 = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
        t99 += c99; n99 += 1
    qs = sorted(glob.glob(f'/home/asdf/pagedewarp/work/final_mask/{stem}_p*.png'))
    cq = sum(len(ocr_text(cv2.imread(q))[0]) for q in qs)
    tq += cq
    rows.append(f"{stem:24} 4x5 {c25:5}  9x9 {'  --' if c99 is None else f'{c99:5}'}  quad {cq:5}")
rows.append(f"spreads {len(ver)}  quad {tq}  |  4x5 (inset0, all 26) {t25} ({t25-tq:+})"
            f"  |  9x9 adaptive ({n99} pages) {t99} ({t99-tq:+} vs quad)")
open('/home/asdf/pagedewarp/work/final_compare_out.txt', 'w').write("\n".join(rows))
print("\n".join(rows[-2:]))

"""Adjudicate the December folds: pivot split against the stored fold, by OCR.

For every spread whose pivot is a gutter apex, split the SAME rectified sheet at the pivot's u and at the stored
lat45 fold, OCR both pairs of halves, and report which split keeps more text. The pivot and the earlier estimate
disagree in direction on the December pages and neither has been adjudicated until now.
"""
import sys, json, os, importlib.util
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
sys.path.insert(0, '/home/asdf/pagedewarp/repo/scripts/session')
import numpy as np, cv2
from pageflat.edges import dewarp_by_edges, coons_grid, split_spread
from pageflat.pipeline import ocr_text
spec = importlib.util.spec_from_file_location('lw', '/home/asdf/pagedewarp/repo/scripts/session/loop_warp.py')
lw = importlib.util.module_from_spec(spec); spec.loader.exec_module(lw)

W = '/home/asdf/pagedewarp/work'
bench = json.load(open(f'{W}/bench_stems.json'))
spreads = [s for s in bench if os.path.exists(f'{W}/final_mask/{s}_p1.png')]
try:
    derived = json.load(open(f'{W}/lat45_derived.json'))
except Exception:
    derived = {}

rows = []
for stem in spreads:
    lp = f'{W}/loop_{stem}.json'
    if not os.path.exists(lp) or stem not in derived:
        continue
    d = json.load(open(lp))
    if not d.get('pivot'):
        continue
    im = cv2.imread(f'{W}/pages100/{stem}.jpg')
    h, w = im.shape[:2]
    poly = np.asarray(d['points'], float).reshape(-1, 2)
    if poly.max() <= 1.5: poly = poly * np.array([w, h])
    src = lw.mask_outside(im, poly)
    sd = lw.sides_from_loop(poly, d['corners'])
    oh = max(8, int(round(3000 * h / w)))
    mx, my = coons_grid(sd, 3000, oh)
    idx = d['pivot'].get('at')
    i = int(idx[0]) % len(poly) if isinstance(idx, list) and idx else int(np.argmin(
        np.linalg.norm(poly - np.array([d['pivot']['x'] * w, d['pivot']['y'] * h]), axis=1)))
    u, v = lw.pivot_u_from_map(mx, my, (float(poly[i][0]), float(poly[i][1])))
    if not (min(v, 1 - v) < 0.06 and 0.2 <= u <= 0.8):
        continue
    fr = float(derived[stem]['fold'])
    if abs(u - fr) <= 0.02:
        continue
    sheet = dewarp_by_edges(src, sd, max_side=3000)
    cp = sum(len(ocr_text(p)[0]) for p in split_spread(sheet, u))
    cf = sum(len(ocr_text(p)[0]) for p in split_spread(sheet, fr))
    rows.append(f'{stem[-6:]:8} pivot {u:.4f} {cp:5}   stored {fr:.4f} {cf:5}   winner '
                + ('pivot' if cp > cf else 'stored' if cf > cp else 'tie'))
open(f'{W}/fold_adjud_out.txt', 'w').write('\n'.join(rows) or 'no disagreements over 0.02')
print('\n'.join(rows) or 'no disagreements over 0.02')

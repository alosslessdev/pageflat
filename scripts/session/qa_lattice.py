"""Reject a lattice before it is scored: wrong aspect, or upside down.

The edge-gradient metric only samples the frame, so it cannot see that a page was warped upside down or
squashed -- both scored well and both destroyed the text. These two checks are cheap and mechanical:

1. aspect: the lattice's own output aspect against a trusted reference (the 4 x 5 ring);
2. orientation: OCR the output and its 180-degree turn, flag it when the turn scores much better.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, dst_fracs_from_ring, fold_columns
from pageflat.pipeline import ocr_text

ver = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))
ada = json.load(open('/home/asdf/pagedewarp/work/lat81_final.json'))
der = json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))
out = []
for stem in sorted(ver):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    h, w = im.shape[:2]; fold = der[stem]['fold']
    p20 = np.asarray(ver[stem], float).reshape(-1, 2)
    if p20.max() > 1.5: p20 = p20 / np.array([w, h])
    g20 = p20.reshape(4, 5, 2) * np.array([w, h])
    a20 = (np.median(np.linalg.norm(np.diff(g20, axis=1), axis=2)) * 4) / \
          (np.median(np.linalg.norm(np.diff(g20, axis=0), axis=2)) * 3)
    p81 = np.asarray(ada[stem]['points'], float).reshape(-1, 2)
    if p81.max() > 1.5: p81 = p81 / np.array([w, h])
    g = p81.reshape(9, 9, 2) * np.array([w, h])
    cf, rf = dst_fracs_from_ring(g, 9, 9)
    a81 = (np.median(np.linalg.norm(np.diff(g, axis=1), axis=2)) * 8) / \
          (np.median(np.linalg.norm(np.diff(g, axis=0), axis=2)) * 8)
    ratio = a81 / a20
    o = tps_from_grid(im, g, 9, 9, max_side=1600, inset=0.0, dst_cols=cf, dst_rows=rf)
    c0 = len(ocr_text(o)[0])
    c180 = len(ocr_text(cv2.rotate(o, cv2.ROTATE_180))[0])
    flags = []
    if not (0.8 <= ratio <= 1.25): flags.append(f'aspect {ratio:.2f}x')
    if c180 > 1.2 * max(c0, 1): flags.append(f'upside_down? ocr {c0} vs {c180} rotated')
    out.append(f"{stem:24} aspect {ratio:4.2f}  ocr {c0:5}  180 {c180:5}  {'  <-- ' + ', '.join(flags) if flags else ''}")
bad = sum(1 for l in out if '<--' in l)
open('/home/asdf/pagedewarp/work/qa_lattice_out.txt', 'w').write("\n".join(out))
print("\n".join(l for l in out if '<--' in l))
print(f"\n{bad} of {len(out)} lattices flagged")

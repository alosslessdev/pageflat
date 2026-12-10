"""External baseline: lmmx/page-dewarp (cubic sheet model) against our lattice warp.

page-dewarp is built for a single text page: it samples text spans, fits a camera model, then remaps. Our inputs
are spreads with photos and the table around them, so it has little to fit. Both outputs are resized to the same
width before OCR so text size is equal and neither side gains from rendering larger.
"""
import sys, json, glob, subprocess
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.pipeline import ocr_text

spreads = sorted(json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json')))
OUT = Path('/home/asdf/pagedewarp/work/pd_all'); OUT.mkdir(exist_ok=True)
W = 3000

rows = []
tot = 0
for stem in spreads:
    src = f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg'
    dst = OUT / f'{stem}.png'
    if not dst.exists():
        subprocess.run([sys.executable, '-m', 'page_dewarp', src, '-o', str(OUT), '-f', 'png', '-nb', '1'],
                       cwd='/home/asdf/pagedewarp', capture_output=True,
                       env={**__import__('os').environ, 'TMPDIR': '/home/asdf/pagedewarp/tmp3'})
        prod = OUT / f'{stem}_thresh.png'
        if prod.exists():
            prod.rename(dst)
    if not dst.exists():
        rows.append(f"{stem:24} page-dewarp produced nothing"); continue
    im = cv2.imread(str(dst))
    if im is None:
        rows.append(f"{stem:24} unreadable output"); continue
    sc = W / im.shape[1]
    im = cv2.resize(im, (W, max(1, int(im.shape[0] * sc))))
    c = len(ocr_text(im)[0])
    tot += c
    rows.append(f"{stem:24} {im.shape[1]}x{im.shape[0]}  chars {c:5}")
rows.append(f"TOTAL page-dewarp {tot} over {len([r for r in rows if 'chars' in r])} pages")
open('/home/asdf/pagedewarp/work/pd_eval_out.txt', 'w').write("\n".join(rows))
print(rows[-1])

"""How much does local text scale vary across a page? That is the question the 3D mesh answers.

A tilted or bent sheet shows text at different magnifications across it. If the spacing of text baselines varies
much from block to block, a height field (z per vertex) would correct real distortion; if it is flat, a flat mesh
is the correct model and the 3D step is inert.

Measures, per block, the dominant baseline spacing from the autocorrelation of the horizontal projection profile,
and reports its spread across the page as a percentage.
"""
import sys, glob
import numpy as np
import cv2

def block_spacing(grey, y0, y1, x0, x1):
    band = grey[y0:y1, x0:x1].astype(np.float32)
    ink = 255.0 - band.mean(axis=1)
    ink = ink - ink.mean()
    if ink.std() < 1e-3:
        return None
    ac = np.correlate(ink, ink, 'full')[len(ink) - 1:]
    ac /= max(ac[0], 1e-9)
    lo, hi = 8, min(len(ac) - 1, 90)          # plausible baseline spacings, px
    if hi <= lo + 2:
        return None
    k = lo + int(np.argmax(ac[lo:hi]))
    return float(k) if ac[k] > 0.15 else None

def analyse(path, blocks=3):
    im = cv2.imread(path)
    if im is None:
        return None
    grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    h, w = grey.shape
    vals = []
    for by in range(blocks):
        for bx in range(blocks):
            y0, y1 = int(h * by / blocks), int(h * (by + 1) / blocks)
            x0, x1 = int(w * bx / blocks), int(w * (bx + 1) / blocks)
            s = block_spacing(grey, y0, y1, x0, x1)
            if s: vals.append(s)
    if len(vals) < 4:
        return None
    v = np.array(vals)
    return float(np.median(v)), float(v.min()), float(v.max()), float(100 * (v.max() - v.min()) / max(np.median(v), 1e-9)), len(v)

if __name__ == '__main__':
    pat = sys.argv[1] if len(sys.argv) > 1 else '/home/asdf/pagedewarp/work/final_pages/*_p1.png'
    rows = []
    for f in sorted(glob.glob(pat))[:40]:
        r = analyse(f)
        if r is None: continue
        med, lo, hi, spread, n = r
        rows.append((f.split('/')[-1], med, lo, hi, spread, n))
    rows.sort(key=lambda t: -t[4])
    print(f"{'page':32} {'median':>7} {'min':>6} {'max':>6} {'spread':>7} blocks")
    for n, med, lo, hi, sp, nb in rows:
        print(f"{n[:32]:32} {med:7.1f} {lo:6.1f} {hi:6.1f} {sp:6.1f}% {nb:5d}")
    if rows:
        sp = np.array([r[4] for r in rows])
        print(f"\n{len(rows)} pages | baseline-spacing spread across the page: median {np.median(sp):.1f}%, max {sp.max():.1f}%")

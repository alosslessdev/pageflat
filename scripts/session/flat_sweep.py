"""Mechanical prior sweep over every flat page (NOT a verdict — visual QA decides).

Per page file: per-side outer-band classification (paper / print / dark / foreign),
replicated-clamp-band fraction, and text-line wobble. Output: JSON + table.
Usage: python scripts/session/flat_sweep.py [dir]   (default work/flat_pages)
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from line_straightness import line_wobble  # noqa: E402

BAND = 16


def band_stats(im, side):
    h, w = im.shape[:2]
    if side == 'top':
        b = im[:BAND]
    elif side == 'bottom':
        b = im[-BAND:]
    elif side == 'left':
        b = im[:, :BAND]
    else:
        b = im[:, -BAND:]
    mean = b.reshape(-1, 3).mean(axis=0)
    lum = float(mean @ np.array([0.114, 0.587, 0.299]))  # BGR
    sat = float(mean.max() - mean.min())
    return mean, lum, sat


def classify(im, side):
    mean, lum, sat = band_stats(im, side)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    bright = g[g > 190]
    if bright.size:
        paper = float(np.median(bright))
    else:
        paper = 255.0
    if lum > paper - 28 and sat < 60:
        return 'paper', lum, sat
    if sat > 90 and lum > 140:
        return 'print', lum, sat
    if lum < 95:
        return 'dark', lum, sat
    return 'foreign', lum, sat


def replicated(im, side):
    """Fraction of the outer 16 rows/cols that are near-copies of the boundary row/col."""
    if side in ('top', 'bottom'):
        rows = im[:BAND] if side == 'top' else im[-BAND:][::-1]
        ref = rows[0].mean(axis=0)
        same = [np.abs(r.mean(axis=0) - ref).max() < 4 and r.std() < 8 for r in rows]
    else:
        cols = im[:, :BAND] if side == 'left' else im[:, -BAND:][:, ::-1]
        ref = cols[:, 0].mean(axis=0)
        same = [np.abs(cols[:, j].mean(axis=0) - ref).max() < 4 and cols[:, j].std() < 8
                for j in range(BAND)]
    return sum(same) / len(same)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else '/home/asdf/pagedewarp/work/flat_pages'
    out = {}
    for path in sorted(glob.glob(os.path.join(d, '*.png'))) + sorted(glob.glob(os.path.join(d, '*.jpg'))):
        im = cv2.imread(path)
        if im is None:
            continue
        name = os.path.basename(path)
        rec = {'sides': {}, 'replicated': {}, 'wobble': {}}
        for side in ('top', 'bottom', 'left', 'right'):
            cls, lum, sat = classify(im, side)
            rec['sides'][side] = {'class': cls, 'lum': round(lum, 1), 'sat': round(sat, 1)}
            rec['replicated'][side] = round(replicated(im, side), 2)
        n, med, worst = line_wobble(im)
        rec['wobble'] = {'lines': n, 'median': None if med != med else round(med, 2),
                         'worst': None if worst != worst else round(worst, 2)}
        out[name] = rec
        flags = [s for s, v in rec['sides'].items() if v['class'] in ('foreign', 'dark')]
        rep = [s for s, v in rec['replicated'].items() if v >= 0.5]
        wob = '' if (med != med or med <= 5) else f' WOBBLE {med:.1f}'
        print(f"{name:52} {' '.join(flags) or 'borders-ok':22} rep:{','.join(rep) or '-':12}{wob}")
    with open('/home/asdf/pagedewarp/work/flat_sweep.json', 'w') as f:
        json.dump(out, f, indent=1)
    nf = sum(1 for r in out.values() if any(v['class'] in ('foreign', 'dark') for v in r['sides'].values()))
    nw = sum(1 for r in out.values() if r['wobble']['median'] and r['wobble']['median'] > 5)
    print(f"\n{len(out)} pages: {nf} with foreign/dark border candidates, {nw} with median wobble > 5 px")


if __name__ == '__main__':
    main()

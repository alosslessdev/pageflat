"""Render reported defects onto flat pages so every error is visible before any fix.

Input JSON: {page_basename: [{"class": ..., "side": ... | "bbox": [x0,y0,x1,y1] fractions,
                              "depth_px": optional, "range": optional [a,b] fraction along side,
                              "note": ..., "fix": ...}, ...]}
Classes and colours: foreign=red, dark=orange, cut=blue, warp=magenta, replicated=cyan.
Output: work/flat_qa/<page>_annot.jpg  (usage: annotate_defects.py DEFECTS_JSON)
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

COLORS = {'foreign': (0, 0, 255), 'dark': (0, 140, 255), 'cut': (255, 0, 0),
          'warp': (255, 0, 255), 'replicated': (255, 255, 0)}
FLAT = '/home/asdf/pagedewarp/work/flat_pages'
OUT = '/home/asdf/pagedewarp/work/flat_qa'


def band_rect(h, w, side, depth, rng):
    a, b = rng if rng else (0.0, 1.0)
    if side == 'top':
        return int(a * w), 0, int(b * w), depth
    if side == 'bottom':
        return int(a * w), h - depth, int(b * w), h
    if side == 'left':
        return 0, int(a * h), depth, int(b * h)
    return w - depth, int(a * h), w, int(b * h)


def main():
    defects = json.load(open(sys.argv[1]))
    os.makedirs(OUT, exist_ok=True)
    drawn = 0
    for page, items in defects.items():
        stem = page.replace('.png', '').replace('.jpg', '')
        src = None
        for ext in ('.png', '.jpg'):
            c = os.path.join(FLAT, stem + ext)
            if os.path.exists(c):
                src = c
                break
        if src is None:
            print(f'{page}: no flat page found')
            continue
        im = cv2.imread(src)
        h, w = im.shape[:2]
        ov = im.copy()
        items = items.get('defects', []) if isinstance(items, dict) else items
        if not items:
            continue
        for d in items:
            col = COLORS.get(d['class'], (0, 255, 0))
            if 'bbox' in d:
                x0, y0, x1, y1 = d['bbox']
                r = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
            else:
                r = band_rect(h, w, d['side'], int(d.get('depth_px', 16)), d.get('range'))
            cv2.rectangle(ov, (r[0], r[1]), (r[2], r[3]), col, -1)
            label = f"{d['class']}: {d.get('note', d.get('fix', ''))[:60]}"
            cv2.putText(ov, label, (r[0] + 4, max(20, r[1] + 24)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            drawn += 1
        cv2.addWeighted(ov, 0.35, im, 0.65, 0, dst=im)
        # re-draw outlines + labels at full strength over the blend
        for d in items:
            col = COLORS.get(d['class'], (0, 255, 0))
            if 'bbox' in d:
                x0, y0, x1, y1 = d['bbox']
                r = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
            else:
                r = band_rect(h, w, d['side'], int(d.get('depth_px', 16)), d.get('range'))
            cv2.rectangle(im, (r[0], r[1]), (r[2], r[3]), col, 3)
            label = f"{d['class']}: {d.get('note', d.get('fix', ''))[:60]}"
            cv2.putText(im, label, (r[0] + 4, max(20, r[1] + 28)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        cv2.imwrite(os.path.join(OUT, stem + '_annot.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f'annotated {drawn} defects')


if __name__ == '__main__':
    main()

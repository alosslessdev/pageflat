"""Warp a page from its closed loop and report how well the frame sits on the paper.

The loop is split at four corners into four sides of arbitrary point counts, then stretched into the rectangle by
the Coons patch (which is the Laplace solution for four-sided boundary data). The gradient medians say whether each
frame side lands on the paper edge: a side inside the paper or out on the table scores low.

Usage: loop_warp.py STEM LOOP.json [--fold F] [--out DIR]
LOOP.json: {"points": [[x,y] ...], "corners": [i0,i1,i2,i3]} as image fractions, ordered around the page.
Corner order must be: i0 = page top-left in READABLE orientation, then clockwise (top-right, bottom-right,
bottom-left). If corners are omitted, they are taken as the four points nearest the loop's extreme diagonal offsets.
"""
import sys, json, os
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
sys.path.insert(0, '/home/asdf/pagedewarp/work')
from pageflat.edges import dewarp_by_edges, split_spread
from edge_gradient import grad_mag, side_scores


def sides_from_loop(poly, c):
    i0, i1, i2, i3 = c
    n = len(poly)
    def between(a, b):
        out = []; i = a
        while True:
            out.append(i)
            if i == b: break
            i = (i + 1) % n
        return poly[out]
    return {'top': between(i0, i1), 'right': between(i1, i2),
            'bottom': between(i2, i3), 'left': between(i3, i0)}


def main():
    stem, lp = sys.argv[1], sys.argv[2]
    fold = float(sys.argv[sys.argv.index('--fold') + 1]) if '--fold' in sys.argv else 0.5
    outdir = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/home/asdf/pagedewarp/work/loop_out'
    os.makedirs(outdir, exist_ok=True)
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    h, w = im.shape[:2]
    d = json.load(open(lp))
    poly = np.asarray(d['points'], float).reshape(-1, 2)
    if poly.max() <= 1.5: poly = poly * np.array([w, h])
    if 'corners' not in d:
        raise SystemExit('LOOP.json needs "corners": [i0,i1,i2,i3] in readable order, clockwise')
    sides = sides_from_loop(poly, d['corners'])
    sheet = dewarp_by_edges(im, sides, max_side=3000)
    l, r = split_spread(sheet, fold)
    cv2.imwrite(f'{outdir}/{stem}_p1.png', l); cv2.imwrite(f'{outdir}/{stem}_p2.png', r)
    cv2.imwrite(f'{outdir}/{stem}_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # frame-edge gradient, evaluated through the same map
    from pageflat.edges import coons_grid
    mx, my = coons_grid(sides, 900, 900)
    sc = side_scores(mx, my, grad_mag(im))
    print(stem + "  " + "  ".join(f"{k} {np.median(v):5.1f}" for k, v in sc.items())
          + f"   sides {len(sides['top'])}/{len(sides['right'])}/{len(sides['bottom'])}/{len(sides['left'])}"
          + f"  sheet {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == '__main__':
    main()

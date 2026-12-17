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


def pivot_u_from_map(map_x, map_y, src_px, stride: int = 4):
    """Where the pivot lands in the OUTPUT, found from the geometry.

    Deriving the crease's output position from the loop's indices assumes the corner order is the readable
    one, which is not true for every page (the loop may be listed in image order). This does not depend on
    any convention: the map goes output -> source, so the pivot's output position is the pixel whose mapped
    source coordinate is nearest it. Coarse stride search, then a local refinement.
    """
    H, W = map_x.shape
    sx = map_x[::stride, ::stride]; sy = map_y[::stride, ::stride]
    d = (sx - src_px[0]) ** 2 + (sy - src_px[1]) ** 2
    j, i = np.unravel_index(int(np.argmin(d)), d.shape)
    ci, cj = i * stride, j * stride
    lo_x, hi_x = max(0, ci - stride), min(W, ci + stride + 1)
    lo_y, hi_y = max(0, cj - stride), min(H, cj + stride + 1)
    sub_x = map_x[lo_y:hi_y, lo_x:hi_x]; sub_y = map_y[lo_y:hi_y, lo_x:hi_x]
    dd = (sub_x - src_px[0]) ** 2 + (sub_y - src_px[1]) ** 2
    jj, ii = np.unravel_index(int(np.argmin(dd)), dd.shape)
    return (lo_x + ii) / (W - 1), (lo_y + jj) / (H - 1)


def mask_outside(im, poly):
    """Fill everything outside the loop with the nearest inside pixel.

    The loop is a mask: the warp should see the page and nothing else. Without this, cv2.remap's bicubic kernel
    reads pixels just outside the polygon and the stack bleeds a pixel or two into the rectified page's edge.
    Nearest-inside replication keeps the local paper colour instead of a flat fill.
    """
    h, w = im.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    _, labels = cv2.distanceTransformWithLabels(255 - m, cv2.DIST_L2, 5,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(m)
    lut_y = np.zeros(labels.max() + 1, np.int32); lut_x = np.zeros(labels.max() + 1, np.int32)
    lut_y[labels[ys, xs]] = ys; lut_x[labels[ys, xs]] = xs
    near_y = lut_y[labels]; near_x = lut_x[labels]
    out = im[near_y, near_x]
    out[m > 0] = im[m > 0]
    return out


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
    # The corner indices may be given in the readable frame while the points are listed in image order
    # (several pages are photographed rotated). Try each rotation of the corner order and keep the one whose
    # pivot lands nearest the stored fold -- that identifies the convention instead of assuming it.
    # Choose the corner order whose RECTIFIED SHEET matches the readable aspect -- the 4x5 lattice's ring
    # gives that aspect for free. Matching the photograph's aspect instead is wrong: for a page photographed
    # rotated 90 degrees the two are transposes of each other, and the photo's is the wrong one.
    ref = None
    try:
        lat = json.load(open('/home/asdf/pagedewarp/work/lat45_verified.json'))[stem]
        ring = lat if isinstance(lat, list) else lat
        lp = np.asarray(ring, float).reshape(-1, 2)
        if lp.max() <= 1.5: lp = lp / np.array([w, h])
        r = np.concatenate([lp[0:5], lp[5:10], lp[10:15], lp[15:20]])
        ref = float((r[:, 0].max() - r[:, 0].min()) / max(r[:, 1].max() - r[:, 1].min(), 1e-9))
    except Exception:
        ref = None
    cands = [list(d['corners'])[k:] + list(d['corners'])[:k] for k in range(4)]
    best = None
    for cs in cands:
        try:
            sd = sides_from_loop(poly, cs)
        except Exception:
            continue
        o = np.concatenate([sd['top'], sd['right'], sd['bottom'], sd['left']])
        asp = float((o[:, 0].max() - o[:, 0].min()) / max(o[:, 1].max() - o[:, 1].min(), 1e-9))
        if ref is None:
            score = -abs(asp - 1.0)
        else:
            score = -abs(asp / ref - 1.0)      # the sheet that matches the readable aspect wins
        if best is None or score > best[0]:
            best = (score, cs, sd)
    sides = best[2] if best else sides_from_loop(poly, d['corners'])
    use_mask = '--mask' in sys.argv
    src = mask_outside(im, poly) if use_mask else im
    sheet = dewarp_by_edges(src, sides, max_side=3000)
    if d.get('pivot'):
        h0, w0 = im.shape[:2]
        pv = d['pivot']
        # Prefer the loop index: loop points are unambiguously in image fractions (they build the sides),
        # whereas a pivot's x/y may be given in the rotated (readable) frame.
        idx = pv.get('at')
        if isinstance(idx, (list, tuple)) and len(idx):
            i = int(idx[0]) % len(poly)
        elif idx is not None:
            i = int(idx) % len(poly)
        else:
            i = int(np.argmin(np.linalg.norm(poly - np.array([pv['x'] * w0, pv['y'] * h0]), axis=1)))
        src_px = (float(poly[i][0]), float(poly[i][1]))
        from pageflat.edges import coons_grid
        oh = max(8, int(round(3000 * h0 / w0)))
        mx, my = coons_grid(sides, 3000, oh)
        u, v = pivot_u_from_map(mx, my, src_px)
        if abs(u - fold) > 0.12 and best is not None:
            # the corner-order guess that makes the crease land near the stored fold is the right one
            for cs in [list(d['corners'])[k:] + list(d['corners'])[:k] for k in range(4)]:
                sd = sides_from_loop(poly, cs)
                mx2, my2 = coons_grid(sd, 3000, max(8, int(round(3000 * h0 / w0))))
                u2, _ = pivot_u_from_map(mx2, my2, src_px)
                if abs(u2 - fold) < abs(u - fold):
                    u = u2
                    sheet = dewarp_by_edges(im, sd, max_side=3000)
        fold = float(u)
    l, r = split_spread(sheet, fold)
    cv2.imwrite(f'{outdir}/{stem}_p1.png', l); cv2.imwrite(f'{outdir}/{stem}_p2.png', r)
    cv2.imwrite(f'{outdir}/{stem}_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # frame-edge gradient, evaluated through the same map
    from pageflat.edges import coons_grid
    mx, my = coons_grid(sides, 900, 900)
    sc = side_scores(mx, my, grad_mag(im))
    print(stem + "  split at " + f"{fold:.4f}" + "  " + "  ".join(f"{k} {np.median(v):5.1f}" for k, v in sc.items())
          + f"   sides {len(sides['top'])}/{len(sides['right'])}/{len(sides['bottom'])}/{len(sides['left'])}"
          + f"  sheet {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == '__main__':
    main()

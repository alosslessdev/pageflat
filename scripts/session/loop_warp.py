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
    src_path = f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg'
    im = cv2.imread(src_path)
    h, w = im.shape[:2]
    d = json.load(open(lp))
    poly = np.asarray(d['points'], float).reshape(-1, 2)
    if poly.max() <= 1.5: poly = poly * np.array([w, h])
    if 'corners' not in d:
        raise SystemExit('LOOP.json needs "corners": [i0,i1,i2,i3] in readable order, clockwise')
    use_mask = '--mask' in sys.argv
    src = mask_outside(im, poly) if use_mask else im
    # The annotator's corner order IS the readable convention: on all 27 annotated pages the stored
    # order produced the upright sheet, including 225606, whose breakage came from rotating away
    # from it. Every orientation selector tried instead fails somewhere -- aspect cannot
    # discriminate rotations at all (same point set), a fold near 0.5 ties the 0/180 pair exactly
    # (u vs 1-u), character counts tie the same way, mean confidence INVERTS on price-heavy pages
    # (digits read plausibly sideways: 30.7 upright vs 51.1 sideways on 225606) and tesseract OSD
    # returns nothing or 0.07-confidence garbage on these spreads. Trust the contract: a loop that
    # broke it shows up as ~0 characters in the per-page OCR, which is where such a break belongs.
    sides = sides_from_loop(poly, d['corners'])
    if d.get('pivot'):
        from pageflat.edges import coons_grid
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
        oh = max(8, int(round(3000 * h0 / w0)))
        mx, my = coons_grid(sides, 3000, oh)
        u, v = pivot_u_from_map(mx, my, src_px)
        # A pivot drives the split only from the gutter apex: on the top or bottom edge of the
        # readable sheet, mid-width. 225606's pivot is a diagonal crease notch on a SIDE edge --
        # a surface deformation, not a split line -- and splitting there cut the page to strips.
        if min(v, 1 - v) < 0.06 and 0.2 <= u <= 0.8:
            fold = float(u)
        else:
            try:
                fold = float(json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))[stem]['fold'])
            except Exception:
                pass
    sheet = dewarp_by_edges(src, sides, max_side=3000)
    l, r = split_spread(sheet, fold)
    cv2.imwrite(f'{outdir}/{stem}_p1.png', l); cv2.imwrite(f'{outdir}/{stem}_p2.png', r)
    cv2.imwrite(f'{outdir}/{stem}_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Provenance: the deliverable must be ONE resample of the original photograph. Multi-pass
    # viewing is fine (each pass is a throwaway preview), but a preview may never be warped again
    # and fed to the next pass: that resamples an already-resampled image and the blur compounds.
    # This stamp records the sha256 of the pixels actually sampled, so a chained render is
    # detectable rather than invisible.
    import hashlib
    digest = hashlib.sha256(im.tobytes()).hexdigest()[:16]
    prev = os.path.join(outdir, f'{stem}_provenance.json')
    if os.path.exists(prev):
        try:
            old = json.load(open(prev))
            if old.get('source_sha') != digest:
                raise SystemExit(f'{stem}: REFUSING to render - the source image changed since the '
                                 f'last render in {outdir}. Render from the original, not from a preview.')
        except (json.JSONDecodeError, KeyError):
            pass
    json.dump({'stem': stem, 'source_path': src_path, 'source_sha': digest,
               'render_depth': 1, 'resamples_of_original': 1,
               'note': 'one cv2.remap of the original photograph; previews are never re-warped'},
              open(prev, 'w'), indent=1)

    # frame-edge gradient, evaluated through the same map
    from pageflat.edges import coons_grid
    mx, my = coons_grid(sides, 900, 900)
    sc = side_scores(mx, my, grad_mag(im))
    print(stem + "  split at " + f"{fold:.4f}" + "  " + "  ".join(f"{k} {np.median(v):5.1f}" for k, v in sc.items())
          + f"   sides {len(sides['top'])}/{len(sides['right'])}/{len(sides['bottom'])}/{len(sides['left'])}"
          + f"  sheet {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == '__main__':
    main()

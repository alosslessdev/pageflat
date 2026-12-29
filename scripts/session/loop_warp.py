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


def soft_loop_warp(img, poly, corners, probe_px, max_side=3000, lam_scale=1e-3,
                   mode='horizontal', line_coord=None):
    """Loop boundary (hard) + one soft interior curve on a smooth thin-plate base.

    Mirrors scripts/session/soft_curve.py for the 225048 bulge class: the loop boundary
    is satisfied exactly (weight 1e4), while a traced printed line is pulled to a straight
    output row at its boundary-projected v with weight 1 (soft, regularised TPS), so the
    surface stays smooth instead of forming a hard knot.

    mode='horizontal': the traced line is mapped to a constant v (straight output row).
    mode='vertical':   the traced line is mapped to a constant u (straight output column).
    """
    sides = sides_from_loop(poly, corners)
    top = np.asarray(sides['top'], float)
    bottom = np.asarray(sides['bottom'], float)
    width = 0.5 * (np.linalg.norm(np.diff(top, axis=0), axis=1).sum()
                   + np.linalg.norm(np.diff(bottom, axis=0), axis=1).sum())
    height = 0.5 * (np.linalg.norm(np.diff(sides['left'], axis=0), axis=1).sum()
                    + np.linalg.norm(np.diff(sides['right'], axis=0), axis=1).sum())
    scale = min(1.0, max_side / max(width, height, 1.0))
    out_w = max(64, int(round(width * scale)))
    out_h = max(64, int(round(height * scale)))

    def resample(poly, n=21):
        p = np.asarray(poly, float)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        t = np.concatenate([[0.0], np.cumsum(seg)])
        t /= max(t[-1], 1e-9)
        u = np.linspace(0.0, 1.0, n)
        return u, np.stack([np.interp(u, t, p[:, 0]), np.interp(u, t, p[:, 1])], 1)

    def arc(poly):
        p = np.asarray(poly, float)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        t = np.concatenate([[0.0], np.cumsum(seg)])
        return t / max(t[-1], 1e-9), p

    def on_poly(poly, tarc, u):
        return np.stack([np.interp(u, tarc, poly[:, 0]), np.interp(u, tarc, poly[:, 1])], -1)

    def project_u(poly, tarc, q):
        best_d, best_u = 1e18, 0.0
        for k in range(len(poly) - 1):
            a, b = poly[k], poly[k + 1]
            ab = b - a
            tt = float(np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
            d = float(np.linalg.norm(q - (a + tt * ab)))
            if d < best_d:
                best_d, best_u = d, tarc[k] + tt * (tarc[k + 1] - tarc[k])
        return best_u

    P, Q, W = [], [], []
    for name, side in [('top', sides['top']), ('right', sides['right']),
                       ('bottom', sides['bottom']), ('left', sides['left'])]:
        u, pts = resample(side, 21)
        for ui, p in zip(u, pts):
            if name == 'top': d = (ui, 0.0)
            elif name == 'right': d = (1.0, ui)
            elif name == 'bottom': d = (1.0 - ui, 1.0)
            else: d = (0.0, 1.0 - ui)
            P.append(d); Q.append(p); W.append(1e4)

    tt, top_p = arc(top)
    bottom_lr = bottom[::-1]
    tb, bot_p = arc(bottom_lr)
    probe = np.asarray(probe_px, float).reshape(-1, 2)
    pu = np.array([project_u(top_p, tt, q) for q in probe])
    Tu = on_poly(top_p, tt, pu)
    Bu = on_poly(bot_p, tb, pu)
    den = np.maximum(((Bu - Tu) ** 2).sum(1), 1e-9)
    pv = ((probe - Tu) * (Bu - Tu)).sum(1) / den
    k = min(15, len(probe))
    idx = np.linspace(0, len(probe) - 1, k).round().astype(int)
    if mode == 'vertical':
        u_line = float(line_coord) if line_coord is not None else float(np.median(pu))
        for i in idx:
            P.append((u_line, float(pv[i]))); Q.append(probe[i]); W.append(1.0)
        line_coord = u_line
    else:
        v_line = float(line_coord) if line_coord is not None else float(np.median(pv))
        for i in idx:
            P.append((float(pu[i]), v_line)); Q.append(probe[i]); W.append(1.0)
        line_coord = v_line
    P = np.asarray(P, float); Q = np.asarray(Q, float); W = np.asarray(W, float)
    _, keep = np.unique(np.round(P, 9), axis=0, return_index=True)
    keep = np.sort(keep)
    P, Q, W = P[keep], Q[keep], W[keep]

    def phi(r2):
        out = np.zeros_like(r2)
        m = r2 > 0
        out[m] = r2[m] * np.log(np.sqrt(r2[m]))
        return out

    n = len(P)
    K0 = phi(np.maximum(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1), 0.0))
    iu = np.triu_indices(n, 1)
    lam = lam_scale * float(np.median(np.abs(K0[iu])))
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = K0 + np.diag(lam / np.maximum(W, 1e-9)) + 1e-12 * np.eye(n)
    Pm = np.hstack([np.ones((n, 1)), P])
    A[:n, n:] = Pm; A[n:, :n] = Pm.T
    b = np.zeros((n + 3, 2)); b[:n] = Q
    sol = np.linalg.solve(A, b)
    alpha, beta = sol[:n], sol[n:]

    gx, gy = np.meshgrid(np.linspace(0, 1, out_w), np.linspace(0, 1, out_h))
    uv = np.stack([gx.ravel(), gy.ravel()], 1)
    M = np.empty((len(uv), 2))
    block = max(1024, int(2_000_000 // max(n, 1)))
    for s0 in range(0, len(uv), block):
        e0 = min(len(uv), s0 + block)
        q = uv[s0:e0]
        K = phi(np.maximum(((q[:, None, :] - P[None, :, :]) ** 2).sum(-1), 0.0))
        Qm = np.hstack([np.ones((len(q), 1)), q])
        M[s0:e0] = K @ alpha + Qm @ beta
    mx = M[:, 0].reshape(out_h, out_w).astype(np.float32)
    my = M[:, 1].reshape(out_h, out_w).astype(np.float32)
    du = np.stack([np.gradient(mx, axis=1), np.gradient(my, axis=1)], -1)
    dv = np.stack([np.gradient(mx, axis=0), np.gradient(my, axis=0)], -1)
    det = np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
    s1 = np.maximum(np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1))
    s2 = np.where(s1 > 0, det / np.maximum(s1, 1e-12), 0)
    aniso = float(np.percentile(np.where(s2 > 0, s1 / np.maximum(s2, 1e-12), np.inf), 95))
    area = float(np.percentile(det, 95) / max(np.percentile(det, 5), 1e-12))
    print(f"soft interior curve ({mode}): coord={line_coord:.4f} lam={lam_scale:g} aniso {aniso:.2f} area {area:.2f}", flush=True)
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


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
    # An explicit split coordinate in the loop overrides the derived one. Needed when the
    # pivot is within a few px of the visible gutter apex but the cut must be exact.
    if d.get('fold') is not None:
        fold = float(d['fold'])
    if d.get('interior_curve'):
        probe_px = np.asarray(d['interior_curve'], float) * np.array([w, h])
        ic_mode = str(d.get('interior_curve_mode') or 'horizontal')
        lc = d.get('interior_line_coord')
        sheet = soft_loop_warp(src, poly, d['corners'], probe_px, max_side=3000,
                               lam_scale=float(d.get('interior_lam', 1e-3)), mode=ic_mode,
                               line_coord=(float(lc) if lc is not None else None))
    else:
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

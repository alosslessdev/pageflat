"""Straighten a traced printed line with a SOFT interior constraint on a smooth base warp.

Three hard-constraint attempts (scattered TPS, inserted lattice row with either height estimate) each tore the page:
a constraint that must be satisfied exactly, placed where the lattice's rows are ~800 px apart, forces the surface
between them into a vortex.

So the line becomes a weighted objective rather than a knot:

    minimise  sum_i w_i ||f(p_i) - q_i||^2  +  lam * bending energy

with w_i large on the boundary ring and the fold (hard in practice) and small on the traced line (a preference).
The solution is the standard smoothing thin plate:
    [ K + lam * diag(1/w)   P ] [alpha]   [q]
    [ P^T                   0 ] [beta ] = [0]
evaluated as f(p) = K(p, p_i) alpha + beta0 + beta1 u + beta2 v.

Usage: soft_curve.py STEM POINTS.json PROBE.json
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import tps_from_grid, split_spread, dst_fracs_from_ring
from pageflat.pipeline import ocr_text


def phi(r2):
    out = np.zeros_like(r2)
    m = r2 > 0
    out[m] = r2[m] * np.log(np.sqrt(r2[m]))
    return out


def fit_soft(P, Q, w, lam):
    """P: (n,2) destinations in [0,1]. Q: (n,2) source pixels. w: (n,) weights."""
    n = len(P)
    K = phi(np.maximum(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1), 0.0))
    Pm = np.hstack([np.ones((n, 1)), P])
    D = np.diag(lam / np.maximum(w, 1e-9))
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = K + D + 1e-12 * np.eye(n)   # ridge: duplicate rows would otherwise be singular
    A[:n, n:] = Pm
    A[n:, :n] = Pm.T
    b = np.zeros((n + 3, 2))
    b[:n] = Q
    sol = np.linalg.solve(A, b)
    return sol[:n], sol[n:]


def eval_soft(alpha, beta, P_ctrl, Q_query, budget=2_000_000):
    """Chunked: a full grid x controls kernel is (2.9M x 120) float64 = 2.8 GB and the process is killed."""
    n = len(Q_query)
    block = max(1024, int(budget // max(len(P_ctrl), 1)))
    out = np.empty((n, 2))
    for s0 in range(0, n, block):
        e0 = min(n, s0 + block)
        q = Q_query[s0:e0]
        K = phi(np.maximum(((q[:, None, :] - P_ctrl[None, :, :]) ** 2).sum(-1), 0.0))
        Pm = np.hstack([np.ones((len(q), 1)), q])
        out[s0:e0] = K @ alpha + Pm @ beta
    return out


def build(stem, pts_path, probe_path, lam_scale=1e-3, out_w=2600, use_soft=True):
    im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    h, w = im.shape[:2]
    rec = json.load(open(pts_path))[stem]
    p = np.asarray(rec['points'] if isinstance(rec, dict) else rec, float).reshape(-1, 2)
    if p.max() > 1.5: p = p / np.array([w, h])
    g = p.reshape(5, 17, 2) * np.array([w, h])
    cf, rf = dst_fracs_from_ring(g, 5, 17)
    fold = float(cf[8])

    probe = np.asarray(json.load(open(probe_path))['points'], float).reshape(-1, 2)
    probe_frac = probe / np.array([w, h]) if probe.max() > 1.5 else probe
    probe_px = probe_frac * np.array([w, h])

    # line's u and height from the BOUNDARY (exact geometry, not interior extrapolation)
    top, bot = g[0], g[-1]
    seg = np.linalg.norm(np.diff(top, axis=0), axis=1)
    t_arc = np.concatenate([[0.0], np.cumsum(seg)]); t_arc /= max(t_arc[-1], 1e-9)
    # continuous u: project onto the top edge's SEGMENTS, not its vertices. Nearest-vertex collapses 76 traced
    # points into at most 17 distinct stations, which barely constrains the line and drags its neighbours
    # (measured: residual 37.2 -> 58.4 px, OCR 2546 -> 2370).
    def u_on_polyline(poly, t_arc, q):
        best_d, best_u = 1e18, 0.0
        for k in range(len(poly) - 1):
            a, b = poly[k], poly[k + 1]
            ab = b - a
            tt = float(np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
            d = float(np.linalg.norm(q - (a + tt * ab)))
            if d < best_d:
                best_d = d
                best_u = t_arc[k] + tt * (t_arc[k + 1] - t_arc[k])
        return best_u
    pu = np.array([u_on_polyline(top, t_arc, q) for q in probe_px])
    Tu = np.stack([np.interp(pu, t_arc, top[:, 0]), np.interp(pu, t_arc, top[:, 1])], 1)
    Bu = np.stack([np.interp(pu, t_arc, bot[:, 0]), np.interp(pu, t_arc, bot[:, 1])], 1)
    den = np.maximum(((Bu - Tu) ** 2).sum(1), 1e-9)
    pv = ((probe_px - Tu) * (Bu - Tu)).sum(1) / den
    v_line = float(np.median(pv))

    # constraints: hard ring + hard fold column + SOFT line
    P, Q, W = [], [], []
    for c in range(17):
        P.append((cf[c], rf[0])); Q.append(g[0, c]); W.append(1e4)      # hard
        P.append((cf[c], rf[-1])); Q.append(g[-1, c]); W.append(1e4)     # hard
    for r in range(1, 4):
        P.append((cf[0], rf[r])); Q.append(g[r, 0]); W.append(1e4)       # hard
        P.append((cf[-1], rf[r])); Q.append(g[r, -1]); W.append(1e4)     # hard
        P.append((fold, rf[r])); Q.append(g[r, 8]); W.append(1e4)        # hard
    if use_soft:
        for i in range(len(pu)):
            P.append((pu[i], v_line)); Q.append(probe_px[i]); W.append(1.0)    # soft
    P = np.asarray(P, float); Q = np.asarray(Q, float); W = np.asarray(W, float)
    # drop duplicate destinations (several traced points can project to the same u)
    _, keep = np.unique(np.round(P, 9), axis=0, return_index=True)
    keep = np.sort(keep)
    P, Q, W = P[keep], Q[keep], W[keep]
    assert len(P) == len(np.unique(np.round(P, 9), axis=0))

    K0 = phi(np.maximum(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1), 0.0))
    lam = lam_scale * float(np.median(np.diag(K0)))
    alpha, beta = fit_soft(P, Q, W, lam)

    oh = max(8, int(round(out_w * h / max(w, 1))))
    gx, gy = np.meshgrid(np.linspace(0, 1, out_w), np.linspace(0, 1, oh))
    uv = np.stack([gx.ravel(), gy.ravel()], 1)
    M = eval_soft(alpha, beta, P, uv)
    MX = M[:, 0].reshape(oh, out_w); MY = M[:, 1].reshape(oh, out_w)
    sheet = cv2.remap(im, MX.astype(np.float32), MY.astype(np.float32), cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)

    du = np.stack([np.gradient(MX, axis=1), np.gradient(MY, axis=1)], -1)
    dv = np.stack([np.gradient(MX, axis=0), np.gradient(MY, axis=0)], -1)
    det = np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
    s1 = np.maximum(np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1))
    s2 = np.where(s1 > 0, det / np.maximum(s1, 1e-12), 0)
    aniso = float(np.percentile(np.where(s2 > 0, s1 / np.maximum(s2, 1e-12), np.inf), 95))
    area = float(np.percentile(det, 95) / max(np.percentile(det, 5), 1e-12))

    # residual in SOURCE px between what the warp samples at (u, v_line) and the traced printed line;
    # converted to output px. Zero means the output row runs exactly along the printed line.
    q = eval_soft(alpha, beta, P, np.stack([pu, np.full_like(pu, v_line)], 1))
    dev = np.linalg.norm(q - probe_px, axis=1) * (3000.0 / w)

    cv2.imwrite(f'/home/asdf/pagedewarp/work/nest/{stem}_soft.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    l, r = split_spread(sheet, fold)
    c_ocr = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
    tag = 'no soft' if not use_soft else f'lam={lam_scale:g}'
    print(f"{stem} {tag:>10}: line residual med {np.median(dev):5.1f} max {dev.max():5.1f}px | "
          f"aniso {aniso:4.2f} area {area:4.2f} | OCR {c_ocr}")
    return dict(lam=lam_scale, probe_med=float(np.median(dev)), probe_max=float(dev.max()),
                aniso=aniso, area=area, ocr=c_ocr, fold=fold)


if __name__ == '__main__':
    stem, pts, probe = sys.argv[1], sys.argv[2], sys.argv[3]
    res = [build(stem, pts, probe, ls) for ls in (1e-2, 1e-1, 1.0, 10.0)]
    res.insert(0, build(stem, pts, probe, 1.0, use_soft=False))
    json.dump(res, open(f'/home/asdf/pagedewarp/work/soft_{stem[-6:]}.json', 'w'), indent=1)

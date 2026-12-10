"""Score a lattice file: OCR of the two split pages, and how well each frame side sits on an edge.

Uniform spacing and adaptive spacing are compared on identical pages and identical metrics; the only
difference is where the 81 points are. Gradient medians come from edge_gradient: a frame side on the paper
edge samples a strong gradient, a side inside the paper or out on the table does not.
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
sys.path.insert(0, '/home/asdf/pagedewarp/work')
from pageflat.edges import tps_from_grid, split_spread, dst_fracs_from_ring, _tps_fit, _tps_eval
from pageflat.pipeline import ocr_text
from edge_gradient import grad_mag, side_scores


def evaluate(points_path, uniform: bool, max_side: int = 3000, inset: float = 0.02):
    data = json.load(open(points_path))
    rows = []
    tot = 0
    gsum = {'top': [], 'bottom': [], 'left': [], 'right': []}
    for stem, rec in sorted(data.items()):
        im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
        if im is None:
            rows.append(f"{stem} NO IMAGE"); continue
        h, w = im.shape[:2]
        p = np.asarray(rec['points'], float).reshape(-1, 2)
        if p.max() > 1.5: p = p / np.array([w, h])
        grid = p.reshape(9, 9, 2) * np.array([w, h]).reshape(1, 1, 2)
        kw = {}; rf = None
        if not uniform:
            cf, rf = dst_fracs_from_ring(grid, 9, 9)
            kw = {'dst_cols': cf, 'dst_rows': rf}
        o = tps_from_grid(im, grid, 9, 9, max_side=max_side, inset=inset, **kw)
        cf = kw.get('dst_cols')
        at = float(cf[4]) if cf is not None else float(rec.get('fold', 0.5))
        l, r = split_spread(o, at)
        c = len(ocr_text(l)[0]) + len(ocr_text(r)[0])
        tot += c
        # gradient of the map's frame samples, on a small map for speed
        cf_ = cf if cf is not None else np.linspace(0.0, 1.0, 9)
        rf_ = rf if 'rf' in dir() and rf is not None else np.linspace(0.0, 1.0, 9)
        d_n = np.stack([np.tile(cf_, 9), np.repeat(rf_, 9)], 1)
        s_n = grid.reshape(-1, 2) / np.array([w, h])
        cx, cy = _tps_fit(d_n, s_n[:, 0], s_n[:, 1], reg=0.0)
        oh = int(round(600 * h / max(w, 1)))
        gx, gy = np.meshgrid(np.linspace(0, 1, 600), np.linspace(0, 1, oh))
        mx, my = _tps_eval(d_n, np.stack([gx.ravel(), gy.ravel()], 1), cx, cy)
        g = grad_mag(im)
        sc = side_scores((mx * w).reshape(oh, 600), (my * h).reshape(oh, 600), g)
        for k in gsum: gsum[k].append(float(np.median(sc[k])))
        rows.append(f"{stem:24} chars {c:5}  edges " +
                    "  ".join(f"{k} {np.median(v):5.1f}" for k, v in sc.items()) + f"  split {at:.3f}")
    rows.append(f"TOTAL chars {tot}  |  median edge gradient " +
                "  ".join(f"{k} {np.median(gsum[k]):.1f}" for k in gsum))
    return rows, tot, {k: float(np.median(v)) for k, v in gsum.items()}


if __name__ == '__main__':
    path = sys.argv[1]
    uniform = '--uniform' in sys.argv
    inset = 0.0 if '--inset0' in sys.argv else 0.02
    rows, tot, g = evaluate(path, uniform, inset=inset)
    print("\n".join(rows))

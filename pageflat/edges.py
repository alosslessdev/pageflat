"""Boundary-curve dewarping, after DRCCBI (Istomin et al., "Efficient Document Image
Dewarping via Hybrid Deep Learning and Cubic Polynomial Geometry").

The paper's geometry stage is not a homography and not a dense flow field: it fits each
of the document's four sides with a cubic polynomial, builds a grid from those four
curves, and remaps to a uniform rectangle. That is a Coons patch in closed form --

    S(u, v) = (1-v)·T(u) + v·B(u) + (1-u)·L(v) + u·R(v) - bilinear(corners)

-- where T, B, L, R are the four boundary curves resampled to the same parameter
(eq. 4 of the paper) and the bilinear term removes the double counting at the corners.
Sampling S on a uniform (u, v) grid and remapping the source through it is exactly
"ConstructGrid -> FindIntersections -> CreateUniformGrid -> BicubicRemap" without the
intermediate knot bookkeeping, and it preserves topology by construction: the grid
cannot cross itself while the four curves are simple and the corners are ordered.

The curves come from a vision model marking points along each page edge, which is what
a quad cannot express: a page photographed on a curved surface has bowed sides, and the
four-corner homography straightens the corners while leaving the bow in place.
"""

from __future__ import annotations

import numpy as np
import cv2

SIDES = ("top", "right", "bottom", "left")


def _resample(points: np.ndarray, n: int) -> np.ndarray:
    """n points evenly spaced along the polyline by arc length."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return np.repeat(pts[:1], n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return np.repeat(pts[:1], n, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(seg)]) / total
    want = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(want, cum, pts[:, 0]), np.interp(want, cum, pts[:, 1])], axis=1)


def _cubic_fit(points: np.ndarray, along: str) -> None:
    """Kept for parity with the paper's eq. 5: each side is a cubic in one coordinate.
    The Coons patch below interpolates the same curves exactly, so this exists to make
    the correspondence explicit and to let `side_polynomials` answer "what cubic is
    this edge" for diagnostics."""
    xs, ys = points[:, 0], points[:, 1]
    t = xs if along == "x" else ys
    return np.polyfit(t, ys if along == "x" else xs, 3) if len(points) >= 4 else None


def coons_grid(sides: dict[str, np.ndarray], out_w: int, out_h: int,
               steps: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Map a uniform output grid back into the source image.

    `sides` holds four polylines in source pixel coordinates, each running from one
    corner to the next in the order top: tl->tr, right: tr->br, bottom: br->bl,
    left: bl->tl. Returns (map_x, map_y) for cv2.remap.
    """
    top = _resample(sides["top"], steps)
    right = _resample(sides["right"], steps)
    bottom = _resample(sides["bottom"][::-1], steps)   # br->bl becomes bl->br
    left = _resample(sides["left"][::-1], steps)       # bl->tl becomes tl->bl

    c_tl, c_tr = top[0], top[-1]
    c_br, c_bl = bottom[-1], bottom[0]
    if np.linalg.norm(top[-1] - right[0]) > np.linalg.norm(top[-1] - right[-1]):
        right = right[::-1]
    if np.linalg.norm(bottom[-1] - right[-1]) > np.linalg.norm(bottom[-1] - right[0]):
        right = right[::-1]

    u = np.linspace(0.0, 1.0, steps)
    v = np.linspace(0.0, 1.0, steps)
    U, V = np.meshgrid(u, v)                          # (steps, steps)

    Tu = np.stack([np.interp(U[0], u, top[:, 0]), np.interp(U[0], u, top[:, 1])], axis=1)
    Bu = np.stack([np.interp(U[0], u, bottom[:, 0]), np.interp(U[0], u, bottom[:, 1])], axis=1)
    Lv = np.stack([np.interp(V[:, 0], v, left[:, 0]), np.interp(V[:, 0], v, left[:, 1])], axis=1)
    Rv = np.stack([np.interp(V[:, 0], v, right[:, 0]), np.interp(V[:, 0], v, right[:, 1])], axis=1)

    X = ((1 - V) * Tu[None, :, 0].repeat(steps, 0) + V * Bu[None, :, 0].repeat(steps, 0)
         + (1 - U) * Lv[:, None, 0].repeat(steps, 1) + U * Rv[:, None, 0].repeat(steps, 1)
         - ((1 - U) * (1 - V) * c_tl[0] + U * (1 - V) * c_tr[0]
            + (1 - U) * V * c_bl[0] + U * V * c_br[0]))
    Y = ((1 - V) * Tu[None, :, 1].repeat(steps, 0) + V * Bu[None, :, 1].repeat(steps, 0)
         + (1 - U) * Lv[:, None, 1].repeat(steps, 1) + U * Rv[:, None, 1].repeat(steps, 1)
         - ((1 - U) * (1 - V) * c_tl[1] + U * (1 - V) * c_tr[1]
            + (1 - U) * V * c_bl[1] + U * V * c_br[1]))

    map_x = cv2.resize(X.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(Y.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return map_x, map_y


def dewarp_by_edges(img: np.ndarray, sides: dict[str, np.ndarray],
                    max_side: int = 3200) -> np.ndarray:
    """Dewarp `img` so the four annotated boundary curves become the rectangle's edge."""
    top = np.asarray(sides["top"], np.float64).reshape(-1, 2)
    bottom = np.asarray(sides["bottom"], np.float64).reshape(-1, 2)
    left = np.asarray(sides["left"], np.float64).reshape(-1, 2)
    right = np.asarray(sides["right"], np.float64).reshape(-1, 2)

    width = 0.5 * ((np.linalg.norm(np.diff(top, axis=0), axis=1).sum())
                   + (np.linalg.norm(np.diff(bottom, axis=0), axis=1).sum()))
    height = 0.5 * ((np.linalg.norm(np.diff(left, axis=0), axis=1).sum())
                    + (np.linalg.norm(np.diff(right, axis=0), axis=1).sum()))
    scale = min(1.0, max_side / max(width, height, 1.0))
    out_w = max(64, int(round(width * scale)))
    out_h = max(64, int(round(height * scale)))

    map_x, map_y = coons_grid(sides, out_w, out_h)
    return cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def sides_from_annotation(entry: dict, w: int, h: int) -> dict[str, np.ndarray]:
    """Turn a `{corners, edges}` annotation in normalised coordinates into pixel sides."""
    corners = entry.get("corners") or []
    edges = entry.get("edges") or {}
    if len(corners) != 4:
        raise ValueError("annotation needs four corners")
    c = np.asarray(corners, np.float64) * np.array([w, h], np.float64)
    out = {}
    for i, side in enumerate(SIDES):
        pts = edges.get(side) or []
        pts = np.asarray(pts, np.float64).reshape(-1, 2) * np.array([w, h], np.float64) if len(pts) else np.zeros((0, 2))
        a, b = c[i], c[(i + 1) % 4]
        if len(pts) == 0:
            pts = np.stack([a, b])
        else:
            # keep the corner-to-corner order the four sides require
            if np.linalg.norm(pts[0] - b) < np.linalg.norm(pts[0] - a):
                pts = pts[::-1]
            pts = np.vstack([a, pts, b])
        out[side] = pts
    return out


def _tps_fit(points: np.ndarray, values_x: np.ndarray, values_y: np.ndarray,
             reg: float = 0.0):
    """Thin-plate-spline coefficients for the two coordinate functions."""
    n = len(points)
    d2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(d2 > 0, d2 * np.log(np.maximum(d2, 1e-12)), 0.0)
    K = K + reg * np.eye(n)
    P = np.hstack([np.ones((n, 1)), points])
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = K
    A[:n, n:] = P
    A[n:, :n] = P.T
    zero = np.zeros(3)
    cx = np.linalg.lstsq(A, np.concatenate([values_x, zero]), rcond=None)[0]
    cy = np.linalg.lstsq(A, np.concatenate([values_y, zero]), rcond=None)[0]
    return cx, cy


def _tps_eval(points: np.ndarray, query: np.ndarray, cx, cy, budget_mb: float = 64.0):
    """Evaluate the spline at `query`, in blocks.

    The kernel is dense -- one row per query point, one column per control point -- so evaluating the
    whole output grid at once costs `pixels * points * 2 * 8` bytes just to form the differences. At
    3600 x 2400 with 81 points that is 11 GB and the process is killed (measured: ~10 GB in one call on a
    19 GB box). Blocking the query keeps the working set near `budget_mb` with identical arithmetic.
    """
    n = len(points)
    qn = len(query)
    block = max(1024, int(budget_mb * 1e6 / max(n, 1) / 24.0))
    x = np.empty(qn, np.float64)
    y = np.empty(qn, np.float64)
    for s in range(0, qn, block):
        e = min(qn, s + block)
        q = query[s:e]
        diff = q[:, None, :] - points[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        with np.errstate(divide="ignore", invalid="ignore"):
            K = np.where(d2 > 0, d2 * np.log(np.maximum(d2, 1e-12)), 0.0)
        P = np.hstack([np.ones((len(q), 1)), q])
        x[s:e] = K @ cx[:n] + P @ cx[n:]
        y[s:e] = K @ cy[:n] + P @ cy[n:]
    return x, y


def tps_dewarp(img: np.ndarray, src_pts, dst_pts, out_size, regulariser: float = 0.0):
    """Thin-plate-spline dewarp through matched points.

    The spline is fitted on the **inverse** correspondence (destination -> source) and then
    sampled on the output grid, which is what a remap needs. An earlier version fitted the
    forward map and then tried to invert it by sampling, and never ran at all: it assigned a
    two-column target array into a one-column right-hand side.
    """
    src = np.asarray(src_pts, np.float64)
    dst = np.asarray(dst_pts, np.float64)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("thin-plate spline needs at least four matched points")
    h, w = img.shape[:2]
    # condition the fit on normalised coordinates, both sides in their own frame
    s_n = src / np.array([w, h], np.float64)
    d_n = dst / np.array([out_size[0], out_size[1]], np.float64)
    cx, cy = _tps_fit(d_n, s_n[:, 0], s_n[:, 1], reg=regulariser * len(src))
    gx, gy = np.meshgrid(np.linspace(0, 1, out_size[0]), np.linspace(0, 1, out_size[1]))
    q = np.stack([gx.ravel(), gy.ravel()], axis=1)
    mx, my = _tps_eval(d_n, q, cx, cy)
    map_x = (mx * w).reshape(out_size[1], out_size[0]).astype(np.float32)
    map_y = (my * h).reshape(out_size[1], out_size[0]).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def tps_from_grid(img: np.ndarray, grid_pts, rows: int, cols: int,
                  max_side: int = 2400, pad: float = 0.0,
                  aspect: float | None = None, inset: float = 0.02,
                  dst_cols=None, dst_rows=None) -> np.ndarray:
    """UV-unwrap the page: map its annotated lattice onto the page's canonical rectangle.

    The lattice *is* the page's pixels. Its outer ring is the paper boundary, so the ring becomes the
    rectangle's edge; the interior points say how the page's surface bends between those edges. Warping
    resamples the original image through that correspondence -- a UV unwrap at pixel level.

    The destination rectangle's shape is the page's predicted shape: its size is the ring's true extent
    (total length along each edge), and `aspect` may override its proportions with a known page format.
    Computing that size from the *median* knot spacing instead is wrong as soon as the knots are not evenly
    spaced, which is the whole point of adaptive density: it rendered IMG_20260506_225025 at 3.08:1 against a
    true 1.5:1. Unlike a perimeter walk, every
    interior point constrains the interior, so a bulge in the middle of the page is
    corrected rather than interpolated across.

    `grid_pts` is row-major, len == rows * cols, in source pixels. `aspect` (width/height
    of the true page, e.g. from the mask quad) overrides the size the lattice implies.

    `pad` must be zero when the lattice's outer ring is the page boundary: a padded frame
    is filled with flat colour, which measures as background (band median 0.91 with 2 %
    padding against 0.57 without, on the same pages).

    `dst_cols` / `dst_rows` place the lattice's columns and rows at explicit fractions of the
    output instead of evenly. This matters when a column sits on a feature that is not centred --
    a spread's fold, say: forcing the fold to 0.5 straightens the crease but widens one page and
    squeezes the other, and the text with it. Giving the fold its true fraction keeps each page's
    width and still makes the crease vertical.

    `inset` scales the lattice about its centroid before warping, i.e. crops that fraction
    from every side. Annotators put the ring on the paper edge, but the measured edge is
    usually a little outside it, so the frame carries a sliver of table and of the sheet
    beneath, and OCR pays for it: 2 % inset scored 102154 characters against 97233 (+5.1 %)
    on 76 pages, winning on 48 of them, with the band unchanged (0.61 against 0.60). 4 %
    inset was already worse, so 2 % is at or near the optimum.
    """
    pts = np.asarray(grid_pts, np.float64).reshape(rows, cols, 2)
    if not np.isfinite(pts).all():
        raise ValueError("non-finite lattice points")
    if inset:
        centre = pts.reshape(-1, 2).mean(axis=0)
        pts = centre + (pts - centre) * (1.0 - inset)
    # The output's size must be the page's actual extent, i.e. the total length along an edge -- NOT the
    # median knot spacing times the number of gaps. Those are equal only when the knots are evenly spaced;
    # with adaptive knots they are not, and the difference is severe: on IMG_20260506_225025 bunched rows made
    # the median spacing small, the height came out short, and the sheet rendered 3.08 wide against a true 1.5.
    seg_cols = np.linalg.norm(np.diff(pts, axis=1), axis=2)     # (rows, cols-1)
    seg_rows = np.linalg.norm(np.diff(pts, axis=0), axis=2)     # (rows-1, cols)
    width = float(0.5 * (seg_cols[0].sum() + seg_cols[-1].sum()))
    height = float(0.5 * (seg_rows[:, 0].sum() + seg_rows[:, -1].sum()))
    # A lattice extrapolated or mis-annotated can produce a huge or NaN span, and the
    # output allocation then takes the process down (measured: SIGKILL in 15 s). Refuse
    # anything that is not a sane fraction of the source instead.
    lim = 4.0 * max(img.shape[:2])
    if not (1 < width < lim) or not (1 < height < lim):
        raise ValueError(f"implausible lattice span {width:.0f}x{height:.0f}")
    if aspect:
        # The lattice's own spacing is a poor estimate of the page's shape: annotators
        # place points on features, not on a ruler, so the median spacing can be off by
        # tens of percent and the output comes out stretched. The page mask gives a much
        # better aspect ratio, so take the size from it and let the lattice supply only
        # the deformation.
        diag = float(np.hypot(width, height))
        height = diag / float(np.hypot(aspect, 1.0))
        width = aspect * height
    scale = min(1.0, max_side / max(width, height))
    out_w = max(32, int(round(width * scale * (1 + 2 * pad))))
    out_h = max(32, int(round(height * scale * (1 + 2 * pad))))
    mx, my = out_w * pad, out_h * pad
    inner_w, inner_h = out_w - 1 - 2 * mx, out_h - 1 - 2 * my
    if dst_cols is None:
        xs = np.linspace(mx, out_w - 1 - mx, cols)
    else:
        cf = np.asarray(dst_cols, np.float64).reshape(-1)
        if cf.size != cols:
            raise ValueError(f"dst_cols has {cf.size} entries, lattice has {cols} columns")
        xs = mx + inner_w * cf
    if dst_rows is None:
        ys = np.linspace(my, out_h - 1 - my, rows)
    else:
        rf = np.asarray(dst_rows, np.float64).reshape(-1)
        if rf.size != rows:
            raise ValueError(f"dst_rows has {rf.size} entries, lattice has {rows} rows")
        ys = my + inner_h * rf
    # row-major lattice: point k is at (row k // cols, column k % cols), so x must
    # advance fastest. Building it the other way round transposes and mirrors the
    # page -- caught by an annotator who ran the warp and saw mirrored text.
    dst = np.stack([np.tile(xs, rows), np.repeat(ys, cols)], axis=1)
    src = pts.reshape(-1, 2)
    return tps_dewarp(img, src, dst, (out_w, out_h))


def dewarp_with_control_points(img: np.ndarray, control_points, out_size=None,
                               max_side: int = 3200) -> np.ndarray:
    """Faithful port of Xie et al., "Document Dewarping with Control Points" (ICDAR 2021,
    github.com/gwxie/Document-Dewarping-with-Control-Points).

    That repository keeps only the *border* of its fiducial grid (`get_matric_edge`),
    spaces the reference points evenly on a rectangle, scatters the control points at
    those references with linear interpolation, and remaps. Two consequences matter
    here: the annotation is a closed polygon walk around the page edge, and uneven
    spacing between annotated points is harmless because the reference spacing is what
    the remap is built on.

    `control_points` is that closed polygon, (N, 2) in source pixels, ordered around
    the page; `out_size` is (w, h) of the reference rectangle.
    """
    from scipy.interpolate import griddata

    ctrl = np.asarray(control_points, np.float64).reshape(-1, 2)
    n = len(ctrl)
    if n < 8:
        raise ValueError("need at least eight control points around the page edge")

    if out_size is None:
        # the reference rectangle keeps the annotated polygon's aspect ratio
        lo, hi = ctrl.min(axis=0), ctrl.max(axis=0)
        bw, bh = max(hi[0] - lo[0], 1.0), max(hi[1] - lo[1], 1.0)
        scale = min(1.0, max_side / max(bw, bh))
        out_w, out_h = max(64, int(bw * scale)), max(64, int(bh * scale))
    else:
        out_w, out_h = out_size

    # reference points: the same count, evenly spaced around the rectangle
    perim = 2.0 * (out_w + out_h)
    dist = np.linspace(0.0, perim, n, endpoint=False)
    ref = np.zeros((n, 2))
    for i, d in enumerate(dist):
        d = d % perim
        if d < out_w:                       ref[i] = (d, 0.0)
        elif d < out_w + out_h:             ref[i] = (out_w, d - out_w)
        elif d < 2 * out_w + out_h:         ref[i] = (out_w - (d - out_w - out_h), out_h)
        else:                               ref[i] = (0.0, out_h - (d - 2 * out_w - out_h))

    gy, gx = np.mgrid[0:out_h, 0:out_w]
    # same construction as the repository: interpolate the source position at every
    # reference (target) pixel, then remap
    src_x = griddata(ref, ctrl[:, 0], (gx, gy), method="linear").astype(np.float32)
    src_y = griddata(ref, ctrl[:, 1], (gx, gy), method="linear").astype(np.float32)
    src_x = np.nan_to_num(src_x, nan=float(np.median(ctrl[:, 0])))
    src_y = np.nan_to_num(src_y, nan=float(np.median(ctrl[:, 1])))
    return cv2.remap(img, src_x, src_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def split_spread(sheet: np.ndarray, at: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Cut a rectified two-page sheet into its two pages at the gutter.

    A spread is one sheet of paper carrying two pages, so the lattice's outer ring is the whole
    sheet and the warp returns the whole sheet -- half the width per page. Cutting at the gutter
    gives each page its own image, which is what the mask quad produces as `_p1`/`_p2`, and it
    doubles the pixels behind each page's text.

    `at` is the gutter's position as a fraction of the width. It is 0.5 by construction when the
    lattice's middle column sits on the fold; the default assumes the fold is centred, which holds
    for a sheet whose outer ring is the paper edge.
    """
    w = sheet.shape[1]
    cut = int(round(w * at))
    if cut < 16 or w - cut < 16:
        raise ValueError(f"gutter at {at:.2f} leaves no page ({w} px wide)")
    return sheet[:, :cut], sheet[:, cut:]


def find_gutter(sheet: np.ndarray, search: tuple[float, float] = (0.35, 0.65),
                band: float = 0.6) -> float:
    """Locate the fold of a rectified two-page sheet, as a fraction of its width.

    The fold is a vertical crease: a dark line of shadow running the height of the sheet, with
    brighter paper either side. Averaging brightness down the middle `band` of the height suppresses
    text (which is sparse per row) and leaves the crease, which is present in every row.

    The search window is wide enough to hold a fold that the annotator's ring put off-centre, and
    narrow enough to exclude the sheet's own edges, which are also dark.
    """
    h, w = sheet.shape[:2]
    if h < 8 or w < 32:
        raise ValueError(f"sheet too small to locate a gutter ({w}x{h})")
    y0, y1 = int(h * (0.5 - band / 2)), int(h * (0.5 + band / 2))
    grey = cv2.cvtColor(sheet[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    profile = grey.mean(axis=0)
    k = max(3, w // 200) | 1
    profile = cv2.GaussianBlur(profile.reshape(1, -1), (k, 1), 0).ravel()
    lo, hi = int(w * search[0]), int(w * search[1])
    idx = lo + int(np.argmin(profile[lo:hi]))
    return float(idx) / w


def lattice_with_fold(frac16: np.ndarray, fold: float, size: tuple[int, int]) -> np.ndarray:
    """Expand a 4 x 4 lattice into 4 x 5 with its middle column on the measured fold.

    The fold is the one feature a lattice has never sampled: a 4 x 4 grid puts its columns at the
    thirds, so the crease at the middle of the sheet is interpolated, never constrained. Adding a
    column there -- and only there -- is what lets the warp straighten a crease that bows 10-40 px.

    The existing lattice is the image of a regular grid under (very nearly) one homography, so the
    homography fitted from the 16 points to their grid positions is inverted to place the new columns
    at sheet fractions 0, 1/4, `fold`, 3/4, 1. The fold column therefore lands at 1/2 of the output.

    `frac16` holds 16 points as fractions of the image, `size` is (width, height) in pixels.
    """
    w, h = size
    pts = np.asarray(frac16, np.float64).reshape(-1, 2)
    if pts.max() <= 1.5:
        pts = pts * np.array([w, h], np.float64)
    ideal = np.stack([np.tile(np.arange(4) / 3, 4), np.repeat(np.arange(4) / 3, 4)], axis=1)
    Hm, _ = cv2.findHomography(pts, ideal, 0)
    if Hm is None:
        raise ValueError("the 16 points do not admit a homography")
    fold = float(np.clip(fold, 0.2, 0.8))
    # source columns: each page split evenly between its edge and the fold
    src_cols = np.array([0.0, fold / 2, fold, (1 + fold) / 2, 1.0])
    rows = np.arange(4) / 3
    grid = np.array([[c, r] for r in rows for c in src_cols], np.float64)
    src = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), np.linalg.inv(Hm)).reshape(-1, 2)
    return src / np.array([w, h], np.float64)


def fold_columns(fold: float) -> np.ndarray:
    """Destination column fractions that keep a fold at `fold` of the sheet width.

    Pair with `lattice_with_fold`: the source columns sit at the fold's true position, so the
    destination must too, or the two pages are stretched to a 50/50 split they do not have.
    """
    f = float(np.clip(fold, 0.2, 0.8))
    return np.array([0.0, f / 2, f, (1 + f) / 2, 1.0])


def _fit_side(points: np.ndarray, samples: int) -> np.ndarray:
    """Smooth a side's points with a cubic in its dominant direction, resampled evenly.

    A side is a shallow curve, so `y = f(x)` (or `x = g(y)` for a near-vertical side) describes it
    without parameterisation trouble. Fitting a cubic through the annotated points removes the
    hand-placement noise that a polyline would carry straight into the warp, which is the difference
    between a straight-looking edge and a visibly wobbly one.
    """
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < 4:
        return _resample(p, samples)
    span_x = float(np.ptp(p[:, 0])); span_y = float(np.ptp(p[:, 1]))
    major_y = span_y >= span_x
    t = p[:, 1] if major_y else p[:, 0]
    t = (t - t.min()) / max(float(np.ptp(t)), 1e-9)
    try:
        coef = np.polyfit(t, p[:, 0] if major_y else p[:, 1], 3)
    except Exception:
        return _resample(p, samples)
    tt = np.linspace(0.0, 1.0, samples)
    minor = np.polyval(coef, tt)
    out = np.stack([minor, t.min() + tt * (p[:, 1].max() - p[:, 1].min())], axis=1) if major_y \
        else np.stack([t.min() + tt * (p[:, 0].max() - p[:, 0].min()), minor], axis=1)
    # keep the annotated ends so neighbouring sides still meet at the corners
    order = np.argsort(np.linalg.norm(out - p[0], axis=1))
    if order[0] > len(out) // 2:
        out = out[::-1]
    out[0], out[-1] = p[0], p[-1]
    return out


def smooth_ring_curves(sides: dict[str, np.ndarray], steps: int = 96) -> dict[str, np.ndarray]:
    """Spline through each side's annotated points instead of interpolating straight between them.

    Adaptive density is the point: the caller (or a VLM looking at zoomed crops) places more points where
    the edge bends, and `catmull_rom` follows each bend through them. The result is resampled evenly by arc
    length so the warp's parameterisation stays uniform.
    """
    return {k: _resample(catmull_rom(v, 24), steps) for k, v in sides.items()}


def ring_from_lattice(grid_pts: np.ndarray, rows: int, cols: int,
                      size: tuple[int, int]) -> dict[str, np.ndarray]:
    """The outer ring of a lattice as four corner-to-corner sides, in pixels."""
    w, h = size
    p = np.asarray(grid_pts, np.float64).reshape(rows, cols, 2)
    if p.max() <= 1.5:
        p = p * np.array([w, h], np.float64)
    return {
        "top": p[0, :],
        "right": p[:, -1],
        "bottom": p[-1, ::-1],      # br -> bl, the order `coons_grid` expects
        "left": p[::-1, 0],         # bl -> tl
    }


def catmull_rom(points: np.ndarray, per_segment: int = 24) -> np.ndarray:
    """Smooth curve through every annotated point, C1 continuous.

    A single cubic per side can bend only once, so it cannot follow a crease that kinks sharply near the
    fold. Catmull-Rom interpolates all the control points exactly -- nothing the annotator placed is
    averaged away -- and each extra point buys another segment, which is what makes adaptive density
    worthwhile: put points where the edge bends, and the curve follows it there.
    """
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < 3:
        return _resample(p, max(2, per_segment * max(1, len(p) - 1)))
    padded = np.vstack([p[0] + (p[0] - p[1]), p, p[-1] + (p[-1] - p[-2])])
    out = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        t = np.linspace(0.0, 1.0, per_segment, endpoint=i == len(padded) - 3)
        t2, t3 = t * t, t * t * t
        seg = (0.5 * ((2 * p1)[None, :]
                      + (-p0 + p2)[None, :] * t[:, None]
                      + (2 * p0 - 5 * p1 + 4 * p2 - p3)[None, :] * t2[:, None]
                      + (-p0 + 3 * p1 - 3 * p2 + p3)[None, :] * t3[:, None]))
        out.append(seg)
    curve = np.vstack(out)
    curve[0], curve[-1] = p[0], p[-1]
    return curve


def _arclen_frac(p: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return np.linspace(0.0, 1.0, len(p))
    return np.concatenate([[0.0], np.cumsum(seg)]) / total


def dst_fracs_from_ring(grid_pts, rows: int, cols: int):
    """Destination column and row fractions for a lattice whose spacing is *not* uniform.

    `tps_from_grid` normally spreads columns evenly. That is only correct when the annotated columns are
    evenly spaced along the paper. Once density is adaptive -- a column at the fold notch, spare rows over a
    straight run -- even spacing would stretch the dense region, so each column's destination is taken from
    its arc-length position along the top and bottom edges, and each row's from the left and right edges.

    Returns (cols_frac, rows_frac), both monotonic in [0, 1].
    """
    p = np.asarray(grid_pts, np.float64).reshape(rows, cols, 2)
    top = _arclen_frac(p[0, :])
    bottom = _arclen_frac(p[-1, :])
    cf = np.clip(0.5 * (top + bottom), 0.0, 1.0)
    left = _arclen_frac(p[:, 0])
    right = _arclen_frac(p[:, -1])
    rf = np.clip(0.5 * (left + right), 0.0, 1.0)
    cf[0], cf[-1], rf[0], rf[-1] = 0.0, 1.0, 0.0, 1.0
    return np.maximum.accumulate(cf), np.maximum.accumulate(rf)

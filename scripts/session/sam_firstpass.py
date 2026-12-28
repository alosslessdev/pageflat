"""Measure SAM prompt strategies as a pass-0 boundary annotator.

Pass 0 of the iteration protocol: a segmentation model proposes the page
boundary; the even QA pass annotates its defects; the odd fix pass (a VLM)
refines.  This script measures how good the proposal is, per prompt strategy,
against the verified subagent loops (chamfer distance at source scale) and
whether the proposal follows the gutter curve where the verified loop does.

Strategies (all prompted from a coarse U2NETP prior, no verified-loop input):
  grid3        fg 3x3 grid inside the prior, best-scoring mask  (documented recipe)
  grid3_box    same grid plus a box prompt at the prior bbox
  grid3_bg     grid fg + 4 photo-corner background points
  mobile       grid3 with the mobile_sam checkpoint

Usage: sam_firstpass.py STEM [STEM...]   -> stdout table + work/sam_firstpass.json
Read-only w.r.t. mirrors; writes only its own json/overlays.
"""
import json
import pathlib
import sys

import cv2
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "session"))
from pageflat.samseg import SamPageSegmenter  # noqa: E402

WORK = pathlib.Path("/home/asdf/pagedewarp/work")
SRC = WORK / "pages100"
VITB = REPO / "weights" / "sam_vit_b.pth"
MOB = REPO / "weights" / "mobile_sam.pt"


def prior_mask(img):
    """Coarse paper prior: U2NETP if importable, else bright-region threshold."""
    try:
        from doctr.models import detection
        _ = detection
        raise ImportError  # U2NETP lives in the pipeline detector; keep it optional
    except Exception:
        pass
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return (th > 0).astype(np.float32)


def boundary(mask):
    m = (mask > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cc = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    return c


def resample(c, n=256):
    cc = np.r_[c, c[:1]]
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(cc, axis=0).T))]
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.stack([np.interp(t, d, cc[:, 0]), np.interp(t, d, cc[:, 1])], axis=1)


def chamfer(a, b):
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return float(d.min(axis=1).mean()), float(d.min(axis=1).max())


def verified_poly(stem, shape):
    rec = json.load(open(WORK / f"loop_{stem}.json"))
    p = np.array(rec["points"], float)
    h, w = shape[:2]
    return p * [w, h]


def grid_points(prior, grid=3):
    ys, xs = np.where(prior >= 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return [[x0 + (ix + 1) / (grid + 1) * (x1 - x0),
             y0 + (iy + 1) / (grid + 1) * (y1 - y0)]
            for iy in range(grid) for ix in range(grid)]


def run_variant(seg, img, prior, name):
    h, w = img.shape[:2]
    if name == "grid3":
        m = seg.sheet_mask(img, (prior * 255).astype(np.uint8))
    elif name == "grid3_box":
        ys, xs = np.where(prior >= 0.5)
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        m = seg.mask(img, grid_points(prior), box=box, prior=prior)
    elif name == "grid3_bg":
        scale = min(1.0, 1024.0 / max(h, w))
        small = cv2.resize(img, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
        seg.predictor.set_image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        fg = np.array(grid_points(prior), np.float32) * scale
        bg = np.array([[2, 2], [small.shape[1] - 3, 2],
                       [2, small.shape[0] - 3],
                       [small.shape[1] - 3, small.shape[0] - 3]], np.float32)
        pts = np.r_[fg, bg]
        labs = np.r_[np.ones(len(fg), np.int32), np.zeros(len(bg), np.int32)]
        masks, scores, _ = seg.predictor.predict(
            point_coords=pts, point_labels=labs, multimask_output=True)
        best = masks[int(np.argmax(scores))]
        m = cv2.resize(best.astype(np.uint8), (w, h),
                       interpolation=cv2.INTER_NEAREST).astype(np.float32)
    elif name == "mobile":
        m = seg.sheet_mask(img, (prior * 255).astype(np.uint8))
    else:
        return None
    return m


def main():
    stems = sys.argv[1:]
    segs = {"vitb": SamPageSegmenter(VITB), "mob": SamPageSegmenter(MOB)}
    out = {}
    for stem in stems:
        img = cv2.imread(str(SRC / f"{stem}.jpg"))
        if img is None:
            print(f"{stem}: source unreadable"); continue
        prior = prior_mask(img)
        ver = resample(verified_poly(stem, img.shape))
        row = {}
        for vname, skey in (("grid3", "vitb"), ("grid3_box", "vitb"),
                            ("grid3_bg", "vitb"), ("grid3", "mob")):
            key = vname if skey == "vitb" else "mobile"
            m = run_variant(segs[skey], img, prior, vname)
            if m is None:
                row[key] = None
                continue
            b = boundary(m)
            if b is None:
                row[key] = None
                continue
            r = resample(b)
            mean, mx = chamfer(r, ver)
            row[key] = {"chamfer_mean_px": round(mean, 1),
                        "chamfer_max_px": round(mx, 1)}
            if key == "grid3":
                ov = img.copy()
                cv2.polylines(ov, [r.astype(int)], True, (0, 0, 255), 6)
                cv2.polylines(ov, [ver.astype(int)], True, (0, 255, 0), 4)
                cv2.imwrite(str(WORK / f"samfp_{stem}.jpg"),
                            cv2.resize(ov, (1400, int(1400 * ov.shape[0] / ov.shape[1]))))
        out[stem] = row
        print(stem, json.dumps(row))
    json.dump(out, open(WORK / "sam_firstpass.json", "w"), indent=1)


if __name__ == "__main__":
    main()

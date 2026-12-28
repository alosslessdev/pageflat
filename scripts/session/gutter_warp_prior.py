"""Prior for the gutter-warp class: page still warped near the fold.

Two independent signatures, either flags a spread for visual QA:

(a) loop-side: the top/bottom loop segments run STRAIGHT through the gutter
    window (+-0.18 of width around the pivot u) while real curled paper dips
    there.  Measured as max deviation of in-window points from the line fitted
    to the same segment's out-of-window points; < 2 px = straight-through.

(b) sheet-side: text lines in the INNER band of a delivered half (the 35 %
    next to the split) wobble much more than lines in the outer band.

Usage: gutter_warp_prior.py  -> work/gutter_warp_prior.json + stdout table.
Read-only: mirrors + flat_pages only.
"""
import json
import pathlib
import sys

import cv2
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "session"))
from line_straightness import line_wobble  # noqa: E402

MIRROR = pathlib.Path("/home/asdf/pagedewarp/work")
FLAT = MIRROR / "flat_pages"


def rot90cw(p):
    u, v = p[..., 0], p[..., 1]
    return np.stack([1.0 - v, u], axis=-1)


def readable_frame(pts, corners):
    """Rotate fraction points so corners read TL,TR,BR,BL; return pts,k."""
    for k in range(4):
        q = pts.copy()
        for _ in range(k):
            q = rot90cw(q)
        c = [q[i] for i in corners]
        if (c[0][1] < c[2][1] and c[1][1] < c[2][1] and c[3][1] < c[2][1]
                and c[0][0] < c[1][0] and c[3][0] < c[1][0]
                and c[0][0] < c[2][0] and c[3][0] < c[2][0]):
            return q, k
    return pts, 0


def seg_between(pts, i0, i1):
    n = len(pts)
    out = []
    i = i0
    while True:
        out.append(pts[i])
        if i == i1:
            break
        i = (i + 1) % n
    return np.array(out)


def line_fit_dev(seg, pivot_u, win=0.18):
    """Max px-scale deviation of in-window points from the out-of-window fit."""
    u = seg[:, 0]
    inside = np.abs(u - pivot_u) <= win
    outside = ~inside
    if inside.sum() < 2 or outside.sum() < 3:
        return 0.0, 0
    a, b = np.polyfit(u[outside], seg[outside, 1], 1)
    dev = np.abs(seg[inside, 1] - (a * u[inside] + b))
    return float(dev.max()), int(inside.sum())


def main():
    out = {}
    for mp in sorted(MIRROR.glob("loop_IMG_*.json")):
        stem = mp.name[5:-5]
        rec = json.load(open(mp))
        if rec.get("pages", 1) != 2 or rec.get("pivot") is None:
            continue
        pts = np.array(rec["points"], dtype=float)
        if pts.max() > 1.5:
            pts = pts / [pts[:, 0].max() + 1e-9, pts[:, 1].max() + 1e-9]
        corners = rec["corners"]
        q, _k = readable_frame(pts, corners)
        pv = rec["pivot"]
        if isinstance(pv, dict):
            if {"u", "v"} <= set(pv):
                pv = [pv["u"], pv["v"]]
            elif "index" in pv:
                pv = pts[int(pv["index"]) % len(pts)]
            elif "point" in pv or "uv" in pv or "xy" in pv:
                pv = pv.get("point") or pv.get("uv") or pv.get("xy")
            else:
                pv = list(pv.values())[0]
        pv = np.array(pv, dtype=float).ravel()
        if pv.size != 2:
            continue
        for _ in range(_k):
            pv = np.array([1.0 - pv[1], pv[0]])
        top = seg_between(q, corners[0], corners[1])
        bot = seg_between(q, corners[2], corners[3])
        dt, nt = line_fit_dev(top, pv[0])
        db, nb = line_fit_dev(bot, pv[0])
        straight = max(dt, db) < 0.0007 and nt and nb  # ~2 px at 3000 px
        # sheet-side
        inner, outer = [], []
        for half, side in (("_p1", "right"), ("_p2", "left")):
            f = FLAT / f"{stem}{half}.png"
            if not f.exists():
                continue
            img = cv2.imread(str(f))
            if img is None:
                continue
            h, w = img.shape[:2]
            if side == "right":
                ci, co = img[:, int(w * 0.65):], img[:, : int(w * 0.5)]
            else:
                ci, co = img[:, : int(w * 0.35)], img[:, int(w * 0.5):]
            ni, mi, _ = line_wobble(ci)
            no, mo, _ = line_wobble(co)
            if ni and not np.isnan(mi):
                inner.append((ni, mi))
            if no and not np.isnan(mo):
                outer.append((no, mo))
        im = float(np.median([m for _, m in inner])) if inner else float("nan")
        om = float(np.median([m for _, m in outer])) if outer else float("nan")
        sheet_warp = (not np.isnan(im) and not np.isnan(om)
                      and im > max(4.0, 2.0 * om))
        if straight or sheet_warp:
            out[stem] = {
                "straight_through_gutter": bool(straight),
                "dev_top_px_frac": round(dt, 5), "dev_bot_px_frac": round(db, 5),
                "inner_wobble": None if np.isnan(im) else round(im, 2),
                "outer_wobble": None if np.isnan(om) else round(om, 2),
                "sheet_warp_near_gutter": bool(sheet_warp),
            }
    json.dump(out, open(MIRROR / "gutter_warp_prior.json", "w"), indent=1)
    print(f"{len(out)} spreads flagged")
    for s, v in sorted(out.items()):
        print(f"  {s}  straight={v['straight_through_gutter']} "
              f"dev(top/bot)={v['dev_top_px_frac']}/{v['dev_bot_px_frac']} "
              f"inner={v['inner_wobble']} outer={v['outer_wobble']} "
              f"sheet_warp={v['sheet_warp_near_gutter']}")


if __name__ == "__main__":
    main()

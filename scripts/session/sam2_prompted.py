"""Evaluate prompted SAM2.1 (box / point-grid / grid+background / box+grid) as a
pass-0 page-boundary proposal on the 10-stem SAM3 suite.

No ground-truth loop is given to the model.  Prompts come from an Otsu prior.
Metrics: chamfer mean/max (source px) between the resampled SAM2 contour and the
verified loop, at original image scale.  Saves overlays for the best strategy.
"""
import json
import pathlib
import sys

import cv2
import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "session"))
sys.path.insert(0, str(REPO.parent / "repos" / "sam2"))
from sam3_variants import (  # noqa: E402  (reuse metric + prior helpers)
    chamfer,
    otsu_prior,
    resample,
    verified_poly,
)

WORK = pathlib.Path("/home/asdf/pagedewarp/work")
SRC = WORK / "pages100"
CKPT = "/mnt/vmroot/models/sam2/sam2.1_hiera_base_plus.pt"
CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
STRATEGIES = ["box", "grid", "grid_bg", "box_grid"]


def boundary_from_mask(m, small_shape, orig_shape):
    m = np.asarray(m).astype(np.uint8)
    if m.ndim > 2:
        m = m[0]
    m = cv2.resize(m, (small_shape[1], small_shape[0]),
                   interpolation=cv2.INTER_NEAREST)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cc = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    sx = orig_shape[1] / small_shape[1]
    sy = orig_shape[0] / small_shape[0]
    return np.stack([c[:, 0] * sx, c[:, 1] * sy], axis=1)


def grid_points(prior, n=3):
    ys, xs = np.where(prior)
    if len(xs) == 0:
        h, w = prior.shape
        return np.array([[w / 2, h / 2]], float)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    fx = np.linspace(0.18, 0.82, n)
    fy = np.linspace(0.18, 0.82, n)
    pts = []
    for cy in fy:
        for cx in fx:
            x = x0 + cx * (x1 - x0)
            y = y0 + cy * (y1 - y0)
            xi, yi = int(round(x)), int(round(y))
            if prior[min(max(yi, 0), prior.shape[0] - 1),
                     min(max(xi, 0), prior.shape[1] - 1)]:
                pts.append([x, y])
    if not pts:
        pts = [[(x0 + x1) / 2, (y0 + y1) / 2]]
    return np.array(pts, float)


def main():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2ImagePredictor(build_sam2(CFG, CKPT, device=device))

    stems = sys.argv[1:] or list(json.load(open(WORK / "sam_firstpass.json")))
    out = {}
    for stem in stems:
        img = cv2.imread(str(SRC / f"{stem}.jpg"))
        if img is None:
            print(stem, "unreadable")
            continue
        H, W = img.shape[:2]
        sc = min(1.0, 1400.0 / max(H, W))
        small = cv2.resize(img, (int(W * sc), int(H * sc)),
                           interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        prior = otsu_prior(small)
        ys, xs = np.where(prior)
        bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        box = np.array([bx0, by0, bx1, by1], float)
        pts = grid_points(prior)
        corners = np.array([[4, 4], [sw - 5, 4], [4, sh - 5], [sw - 5, sh - 5]],
                           float)

        predictor.set_image(rgb)
        ver = resample(verified_poly(stem, (H, W)))

        prompts = {
            "box": dict(box=box),
            "grid": dict(point_coords=pts,
                         point_labels=np.ones(len(pts), np.int32)),
            "grid_bg": dict(
                point_coords=np.vstack([pts, corners]),
                point_labels=np.r_[np.ones(len(pts), np.int32),
                                   np.zeros(4, np.int32)]),
            "box_grid": dict(box=box, point_coords=pts,
                             point_labels=np.ones(len(pts), np.int32)),
            "box_grid_bg": dict(
                box=box,
                point_coords=np.vstack([pts, corners]),
                point_labels=np.r_[np.ones(len(pts), np.int32),
                                   np.zeros(4, np.int32)]),
        }
        row = {"n_points": int(len(pts)), "box": [float(v) for v in box]}
        for name, kw in prompts.items():
            masks, scores, _ = predictor.predict(multimask_output=True, **kw)
            cands = []
            for m, s in zip(masks, scores):
                b = boundary_from_mask(m, (sh, sw), (H, W))
                if b is None:
                    continue
                mean, mx = chamfer(resample(b), ver)
                cands.append({"score": float(s), "mean": mean, "max": mx,
                              "bnd": b})
            if not cands:
                row[name] = {"n": 0}
                continue
            best_score = max(cands, key=lambda x: x["score"])
            best_match = min(cands, key=lambda x: x["mean"])
            row[name] = {"n": len(cands),
                         "top_score_mean": round(best_score["mean"], 1),
                         "top_score_max": round(best_score["max"], 1),
                         "top_score": round(best_score["score"], 3),
                         "best_match_mean": round(best_match["mean"], 1),
                         "best_match_max": round(best_match["max"], 1),
                         "best_match_score": round(best_match["score"], 3)}
            if name in STRATEGIES:
                row[name]["_bnd"] = best_score["bnd"]
        out[stem] = row
        # best strategy among the 4 specified, by top-score chamfer mean
        best_name = min((k for k in STRATEGIES if "_bnd" in row.get(k, {})),
                        key=lambda k: row[k]["top_score_mean"])
        b = row[best_name].pop("_bnd")
        for k in STRATEGIES:
            row.get(k, {}).pop("_bnd", None)
        row["best_strategy"] = best_name
        ov = img.copy()
        cv2.polylines(ov, [b.astype(int)], True, (0, 0, 255), 8)
        cv2.polylines(ov, [ver.astype(int)], True, (0, 255, 0), 5)
        cv2.imwrite(str(WORK / f"sam2fp_{stem}.jpg"),
                    cv2.resize(ov, (1400, int(1400 * ov.shape[0] / ov.shape[1]))))
        print(stem, best_name,
              {k: row[k].get("top_score_mean") for k in STRATEGIES},
              "oracle",
              min(row[k].get("best_match_mean", 1e9) for k in STRATEGIES))
        json.dump(out, open(WORK / "sam2_prompted_results.json", "w"), indent=1)
    print("saved", WORK / "sam2_prompted_results.json")


if __name__ == "__main__":
    main()

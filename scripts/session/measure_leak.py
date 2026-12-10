"""Measure how far non-page background reaches in from each frame side, given a background seed.

A threshold cannot tell a dark board from dark print, and a model's "about 60 px" is a guess. So the model
only has to say where the background IS -- one small box on it -- and this measures, per row or column, how
deep that colour reaches from the frame. Precision comes from the pixels; meaning comes from the model.

Usage: measure_leak.py SHEET.png "x0,y0,x1,y1" [--tol 26]
"""
import argparse, json
import cv2
import numpy as np


def bg_model(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    patch = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    return np.median(patch, axis=0)


def leak_depths(img: np.ndarray, colour: np.ndarray, tol: float = 26.0):
    """Per-side depth: how many frame-adjacent pixels on each row/column match the background."""
    h, w = img.shape[:2]
    dist = np.linalg.norm(img.astype(np.float32) - colour.reshape(1, 1, 3), axis=2) < tol

    def run(mask_1d):
        d = 0
        for v in mask_1d:
            if v: d += 1
            else: break
        return d

    top = np.array([run(dist[:, x]) for x in range(w)])
    bottom = np.array([run(dist[::-1, x]) for x in range(w)])
    left = np.array([run(dist[y, :]) for y in range(h)])
    right = np.array([run(dist[y, ::-1]) for y in range(h)])
    return {'top': top, 'bottom': bottom, 'left': left, 'right': right}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sheet')
    ap.add_argument('seed', help='"x0,y0,x1,y1" box of plain background')
    ap.add_argument('--tol', type=float, default=26.0)
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args()
    img = cv2.imread(a.sheet)
    if img is None:
        raise SystemExit(f'cannot read {a.sheet}')
    box = tuple(int(v) for v in a.seed.split(','))
    colour = bg_model(img, box)
    depths = leak_depths(img, colour, a.tol)
    out = {}
    for side, arr in depths.items():
        out[side] = {
            'mean_px': round(float(arr.mean()), 2),
            'max_px': int(arr.max()),
            'frac_rows_leaking': round(float((arr > 3).mean()), 3),
            'deeper_than_20px': round(float((arr > 20).mean()), 3),
        }
    if a.json:
        print(json.dumps({'seed_colour': [round(float(c), 1) for c in colour], **out}, indent=1))
    else:
        for side, v in out.items():
            print(f"{side:7} mean {v['mean_px']:6.2f}px  max {v['max_px']:4d}px  "
                  f"rows leaking {v['frac_rows_leaking']*100:5.1f}%  >20px {v['deeper_than_20px']*100:5.1f}%")


if __name__ == '__main__':
    main()

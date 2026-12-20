"""Probe-free straightness of a rectified sheet: how wavy are its text lines?

The standing benchmark goal is that text blocks come out rectangular. Earlier probes needed a hand-traced printed
edge per page (probe_straightness.py) or a lattice map (qa_distortion.py); neither scales to the loop sheets. This
measures the output itself: binarise the ink, merge words into lines with a horizontal close, and for every line
wide enough to judge, fit a straight line to its top-edge profile and take the residual RMS. A faithful
rectification leaves printed lines straight (small RMS); a warp that chords across a curl leaves them wavy.

Usage: line_straightness.py IMAGE [IMAGE ...]
Prints per image: lines judged, median RMS px, worst RMS px.
"""
import sys
import numpy as np
import cv2


def line_wobble(img_bgr) -> tuple[int, float, float]:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    ink = (g < cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[0]).astype(np.uint8)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 40), 3))
    lines = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kern)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
    rms = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < 0.25 * w or not (8 <= bh <= 0.15 * h) or area < 200:
            continue
        m = (lab[y:y + bh, x:x + bw] == i)
        cols = np.where(m.any(axis=0))[0]
        if len(cols) < 40:
            continue
        tops = np.array([np.argmax(m[:, c]) if m[:, c].any() else np.nan for c in cols], float)
        ok = ~np.isnan(tops)
        if ok.sum() < 40:
            continue
        cx, cy = cols[ok], tops[ok]
        # robust: fit, drop 10 % worst, refit
        p = np.polyfit(cx, cy, 1)
        r = np.abs(cy - np.polyval(p, cx))
        keep = r <= np.quantile(r, 0.9)
        if keep.sum() < 30:
            continue
        p = np.polyfit(cx[keep], cy[keep], 1)
        rms.append(float(np.sqrt(np.mean((cy[keep] - np.polyval(p, cx[keep])) ** 2))))
    if not rms:
        return 0, float('nan'), float('nan')
    return len(rms), float(np.median(rms)), float(np.max(rms))


def main() -> None:
    for path in sys.argv[1:]:
        im = cv2.imread(path)
        if im is None:
            print(f'{path}: unreadable')
            continue
        n, med, worst = line_wobble(im)
        print(f'{path.split("/")[-1]:44} lines {n:3}  median {med:5.2f} px  worst {worst:5.2f} px')


if __name__ == '__main__':
    main()

"""Render a warped sheet's four frame sides as zoomed strips, for visual QA.

A pixel threshold cannot tell a wavy paper edge from print that reaches the edge -- both are dark. The
judgement needs to see the cardboard. This makes one image per side, magnified, with the frame line drawn,
so a model (or a person) can say what is leaking and how far in.
"""
import sys, argparse
from pathlib import Path
import cv2
import numpy as np


def strips(path: Path, out: Path, depth: int = 90, zoom: int = 3) -> None:
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"cannot read {path}")
    h, w = img.shape[:2]
    d = min(depth, h // 3, w // 3)
    parts = {
        'TOP': img[:d, :],
        'BOTTOM': img[-d:, :],
        'LEFT': img[:, :d],
        'RIGHT': img[:, -d:],
    }
    tiles = {}
    for name, part in parts.items():
        if name in ('LEFT', 'RIGHT'):
            part = cv2.rotate(part, cv2.ROTATE_90_CLOCKWISE)
        # scale so the strip is a comfortable width and the picture deep enough to judge
        s = 1500 / part.shape[1]
        big = cv2.resize(part, (1500, max(60, int(part.shape[0] * s * zoom / 3))))
        col = (0, 0, 255) if name in ('TOP', 'LEFT') else (255, 0, 0)
        cv2.line(big, (0, 2 if name in ('TOP', 'LEFT') else big.shape[0] - 3),
                 (big.shape[1], 2 if name in ('TOP', 'LEFT') else big.shape[0] - 3), col, 2)
        cv2.putText(big, f"{name}  (frame edge = coloured line)", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        tiles[name] = big
    order = ['TOP', 'BOTTOM', 'LEFT', 'RIGHT']
    wid = max(t.shape[1] for t in tiles.values())
    canvas = np.full((sum(t.shape[0] + 14 for t in tiles.values()) + 14, wid + 14, 3), 255, np.uint8)
    y = 7
    for name in order:
        t = tiles[name]
        canvas[y:y + t.shape[0], 7:7 + t.shape[1]] = t
        y += t.shape[0] + 14
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('sheet')
    ap.add_argument('out')
    ap.add_argument('--depth', type=int, default=90)
    a = ap.parse_args()
    strips(Path(a.sheet), Path(a.out), a.depth)

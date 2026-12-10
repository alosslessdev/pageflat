"""Render the exported OBJ with a triangle rasteriser and compare it against cv2.remap.

If the mesh is a faithful representation of the warp, per-triangle affine texture mapping must reproduce the remap
output. This is the check that the 3D-program representation (vertices + UVs + faces) carries the same page.
"""
import sys
import numpy as np
import cv2

def load_obj(path):
    V, VT, F = [], [], []
    for line in open(path):
        p = line.split()
        if not p: continue
        if p[0] == 'v': V.append([float(x) for x in p[1:4]])
        elif p[0] == 'vt': VT.append([float(x) for x in p[1:3]])
        elif p[0] == 'f':
            idx = [q.split('/') for q in p[1:]]
            F.append(([int(q[0]) - 1 for q in idx], [int(q[1]) - 1 for q in idx]))
    return np.array(V), np.array(VT), F

def render(obj, tex_path, W, H):
    V, VT, F = load_obj(obj)
    tex = cv2.imread(tex_path)
    th, tw = tex.shape[:2]
    out = np.zeros((H, W, 3), np.uint8); mask = np.zeros((H, W), np.uint8)
    xs, ys = V[:, 0], V[:, 1]
    x0, x1 = xs.min(), xs.max(); y0, y1 = ys.min(), ys.max()
    def dst_xy(i):
        # OBJ is y-up and image rows are y-down: map the largest y to row 0, not row H-1. Getting this
        # backwards renders the page upside down and looks like a 60/255 mismatch rather than a flip.
        return ((V[i, 0] - x0) / (x1 - x0) * (W - 1), (y1 - V[i, 1]) / (y1 - y0) * (H - 1))
    for vi, ti in F:
        src = np.float32([[VT[t][0] * (tw - 1), (1 - VT[t][1]) * (th - 1)] for t in ti])
        dst = np.float32([dst_xy(i) for i in vi])
        M = cv2.getAffineTransform(src, dst)
        warp = cv2.warpAffine(tex, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, np.round(dst).astype(np.int32), 1)
        out[m > 0] = warp[m > 0]; mask[m > 0] = 1
    return out, mask

if __name__ == '__main__':
    obj, tex, ref, W, H = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    out, mask = render(obj, tex, W, H)
    r = cv2.imread(ref)
    r = cv2.resize(r, (W, H))
    d = cv2.absdiff(out, r)
    covered = mask > 0
    print(f"rendered mesh {W}x{H}, {covered.mean()*100:.1f}% covered | mean |diff| vs remap {d[covered].mean():.2f}/255")
    s = 700 / W
    cv2.imwrite('/home/asdf/Downloads/mesh_render.png', cv2.resize(out, (int(W*s), int(H*s))))

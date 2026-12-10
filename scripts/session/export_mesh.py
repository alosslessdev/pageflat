"""Export a page's warp as a textured mesh (OBJ + MTL), the way a 3D program represents it.

The concepts map one-to-one:
  * the source photograph is the texture;
  * every output pixel grid cell is a quad, split into two triangles;
  * each vertex carries a UV that points into the photograph;
  * the vertices sit on the output rectangle, so rendering the mesh flat IS the dewarp.

Blender, or any rasteriser, will reproduce the same page from the OBJ, which makes the warp inspectable outside this
codebase -- and lets the same mesh be deformed, subdivided or rendered by a GPU.

Usage: export_mesh.py STEM LOOP.json OUT.obj [--fold F] [--cells N]
"""
import sys, json
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
from pageflat.edges import coons_grid

stem, loop_path, out_obj = sys.argv[1], sys.argv[2], sys.argv[3]
fold = float(sys.argv[sys.argv.index('--fold') + 1]) if '--fold' in sys.argv else 0.5
cells = int(sys.argv[sys.argv.index('--cells') + 1]) if '--cells' in sys.argv else 24

im = cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg'); h, w = im.shape[:2]
d = json.load(open(loop_path))
poly = np.asarray(d['points'], float).reshape(-1, 2)
if poly.max() <= 1.5: poly = poly * np.array([w, h])
i0, i1, i2, i3 = d['corners']
n = len(poly)
def between(a, b):
    out = []; i = a
    while True:
        out.append(i)
        if i == b: break
        i = (i + 1) % n
    return poly[out]
sides = {'top': between(i0, i1), 'right': between(i1, i2),
         'bottom': between(i2, i3), 'left': between(i3, i0)}
mx, my = coons_grid(sides, cells, cells)          # source pixel sampled at each grid vertex

oh = max(8, int(round(cells * h / w)))
aspect = (oh / cells) * (cells / cells)           # output rectangle: same proportions as the sheet
verts, uvs, tris = [], [], []
for j in range(cells):
    for i in range(cells):
        verts.append((i / (cells - 1), -(j / (cells - 1)) * (oh / cells), 0.0))
        uvs.append((mx[j, i] / w, 1.0 - my[j, i] / h))
for j in range(cells - 1):
    for i in range(cells - 1):
        a = j * cells + i; b = a + 1; c = a + cells; e = c + 1
        tris.append((a + 1, b + 1, c + 1)); tris.append((b + 1, e + 1, c + 1))

with open(out_obj, 'w') as f:
    f.write(f"# {stem} dewarp mesh: {cells}x{cells} vertices, 2 triangles per cell\n")
    f.write(f"mtllib {stem}.mtl\no {stem}\n")
    for v in verts: f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for t in uvs: f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
    f.write("usemtl page\n")
    for a, b, c in tris: f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")

mtl = out_obj.rsplit('.', 1)[0] + '.mtl'
with open(mtl, 'w') as f:
    f.write(f"newmtl page\nKa 1 1 1\nKd 1 1 1\nd 1\nillum 1\nmap_Kd {stem}.jpg\n")
tex = out_obj.rsplit('/', 1)[0] + f'/{stem}.jpg'
cv2.imwrite(tex, im)
print(f"{out_obj}: {len(verts)} vertices, {len(tris)} triangles, texture {stem}.jpg ({w}x{h})")

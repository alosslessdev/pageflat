import sys, json, glob, os
sys.path.insert(0,'/home/asdf/pagedewarp/work'); sys.path.insert(0,'.')
import numpy as np, cv2
from loop_warp import sides_from_loop, pivot_u_from_map
from pageflat.edges import coons_grid, dewarp_by_edges, split_spread
der=json.load(open('/home/asdf/pagedewarp/work/lat45_derived.json'))
seen={}
for f in sorted(glob.glob('/home/asdf/pagedewarp/work/loops_r*.json')):
    for k,v in json.load(open(f)).items(): seen[k]=v
print(f"{'page':22} {'stored':>7} {'pivot':>7} {'delta':>7}  note")
for stem,v in sorted(seen.items()):
    im=cv2.imread(f'/home/asdf/pagedewarp/work/pages100/{stem}.jpg')
    if im is None: continue
    h,w=im.shape[:2]
    poly=np.asarray(v['points'],float).reshape(-1,2)
    poly=poly*np.array([w,h]) if poly.max()<=1.5 else poly
    pv=v.get('pivot'); at=pv.get('at') if isinstance(pv,dict) else None
    idx=int(at[0]) if isinstance(at,(list,tuple)) and at else (int(at)%len(poly) if at is not None else None)
    stored=der[stem]['fold']
    best=None
    for k in range(4):
        cs=list(v['corners'])[k:]+list(v['corners'])[:k]
        sd=sides_from_loop(poly,cs)
        oh=max(8,int(round(3000*h/w)))
        mx,my=coons_grid(sd,3000,oh)
        if idx is not None: src=(float(poly[idx][0]),float(poly[idx][1]))
        else: src=(pv['x']*w,pv['y']*h)
        u,_=pivot_u_from_map(mx,my,src)
        if best is None or abs(u-stored)<abs(best[0]-stored): best=(u,cs)
    d=best[0]-stored
    print(f"{stem[-6:]:22} {stored:7.3f} {best[0]:7.3f} {d:+7.3f}  {'pivot' if pv else 'NO PIVOT'}")

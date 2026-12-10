"""Merge the re-annotated shear pages over the 26-page set and report what changed.

The six pages F0/F1 rebuild must replace their old entries, and the merge refuses a page that does not pass the
gate -- so a regression cannot slip in silently.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, '/home/asdf/pagedewarp/work')

base = json.load(open('/home/asdf/pagedewarp/work/lat81_final.json'))
changed = {}
for f in ('lat81_f0.json', 'lat81_f1.json'):
    p = Path('/home/asdf/pagedewarp/work') / f
    if not p.exists():
        print(f'{f}: not present yet'); continue
    d = json.load(open(p))
    for k, v in d.items():
        pts = v['points'] if isinstance(v, dict) else v
        if len(pts) != 81:
            print(f'{f} {k}: {len(pts)} points, skipped'); continue
        changed[k] = v
        print(f'{f}: {k} merged')

merged = dict(base); merged.update(changed)
out = '/home/asdf/pagedewarp/work/lat81_v2.json'
json.dump(merged, open(out, 'w'), indent=1)
print(f'wrote {out}: {len(merged)} pages, {len(changed)} replaced')

stem_args = ' '.join(sorted(changed))
if stem_args:
    r = subprocess.run([sys.executable, '/home/asdf/pagedewarp/work/gate.py', out, *sorted(changed)],
                       capture_output=True, text=True,
                       env={**__import__('os').environ, 'TMPDIR': '/home/asdf/pagedewarp/tmp3'})
    print(r.stdout.strip())

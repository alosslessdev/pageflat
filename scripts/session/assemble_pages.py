"""Assemble the flat-scan deliverable from the annotated loops.

For every stem with a loop mirror, the deliverable pages are the rectified sheet split at its gutter (pages 2) or
the sheet itself (pages 1). loop_out already holds both shapes from the annotators' verification warps; this only
re-warps stems whose mirror is newer than their outputs, then copies the pages to work/flat_pages with a manifest
recording provenance, split and orientation.

Usage: assemble_pages.py [--warp-stale]
"""
import sys, json, glob, os, shutil, subprocess

W = '/home/asdf/pagedewarp/work'
FLAT = f'{W}/flat_pages'
os.makedirs(FLAT, exist_ok=True)
env = {**os.environ, 'TMPDIR': '/home/asdf/pagedewarp/tmp3'}
warp_stale = '--warp-stale' in sys.argv

manifest = {}
for lp in sorted(glob.glob(f'{W}/loop_IMG_*.json')):
    stem = os.path.basename(lp)[len('loop_'):-len('.json')]
    d = json.load(open(lp))
    pages = int(d.get('pages') or (1 if d.get('pivot') is None else 2))
    out = f'{W}/loop_out'
    sheet = f'{out}/{stem}_sheet.jpg'
    need = warp_stale and (not os.path.exists(sheet) or os.path.getmtime(lp) > os.path.getmtime(sheet))
    if need:
        subprocess.run([sys.executable, '/home/asdf/pagedewarp/repo/scripts/session/loop_warp.py',
                        stem, lp, '--fold', '0.5', '--out', out, '--mask'],
                       capture_output=True, env=env)
    if not os.path.exists(sheet):
        manifest[stem] = {'status': 'missing sheet'}
        continue
    entry = {'pages': pages, 'order': d.get('order'), 'pivot': d.get('pivot'), 'files': []}
    if pages == 2:
        for i in (1, 2):
            src = f'{out}/{stem}_p{i}.png'
            if not os.path.exists(src):
                entry['status'] = f'missing p{i}'
                continue
            dst = f'{FLAT}/{stem}_p{i}.png'
            shutil.copyfile(src, dst)
            entry['files'].append(os.path.basename(dst))
    else:
        dst = f'{FLAT}/{stem}_p1.png'
        shutil.copyfile(sheet, dst)
        entry['files'].append(os.path.basename(dst))
    manifest[stem] = entry

json.dump(manifest, open(f'{W}/flat_manifest.json', 'w'), indent=1)
npages = sum(len(e.get('files', [])) for e in manifest.values())
print(f'{len(manifest)} stems, {npages} flat pages in {FLAT}')

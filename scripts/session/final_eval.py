"""All 27 spreads: loop + pivot against the 4x5 ring and the mask quad.

Drives loop_warp.py as a subprocess so its corner-convention inference is the only one in the codebase -- the
earlier partial_eval re-implemented it and disagreed, which skipped five pages.
"""
import sys, json, glob, os, subprocess
sys.path.insert(0, '/home/asdf/pagedewarp/repo')
import cv2
from pageflat.pipeline import ocr_text

W = '/home/asdf/pagedewarp/work'
env = {**os.environ, 'TMPDIR': '/home/asdf/pagedewarp/tmp3'}
out = f'{W}/final_loop_out'
os.makedirs(out, exist_ok=True)
bench = json.load(open(f'{W}/bench_stems.json'))
spreads = [s for s in bench if os.path.exists(f'{W}/final_mask/{s}_p1.png')]
if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    keep = set(json.load(open(sys.argv[1])))
    spreads = [s for s in spreads if s[-6:] in keep or s in keep]

rows = []
tl = t4 = tq = 0
for stem in spreads:
    lp = f'{W}/loop_{stem}.json'
    if not os.path.exists(lp):
        # find it in a batch file
        for f in glob.glob(f'{W}/loops_*.json'):
            try: d = json.load(open(f))
            except Exception: continue
            if stem in d:
                json.dump(d[stem], open(lp, 'w')); break
    if not os.path.exists(lp):
        rows.append(f'{stem[-6:]:8} no loop'); continue
    r = subprocess.run([sys.executable, '/home/asdf/pagedewarp/repo/scripts/session/loop_warp.py',
                        stem, lp, '--fold', '0.5', '--out', out, '--mask'],
                       capture_output=True, text=True, env=env)
    line = (r.stdout.strip().splitlines() or [''])[-1]
    a = cv2.imread(f'{out}/{stem}_p1.png'); b = cv2.imread(f'{out}/{stem}_p2.png')
    if a is None or b is None:
        rows.append(f'{stem[-6:]:8} warp failed: {line[:80]}'); continue
    cl = len(ocr_text(a, max_side=3000)[0]) + len(ocr_text(b, max_side=3000)[0])
    a4 = cv2.imread(f'{W}/final_pages/{stem}_p1.png'); b4 = cv2.imread(f'{W}/final_pages/{stem}_p2.png')
    c4 = (len(ocr_text(a4, max_side=3000)[0]) + len(ocr_text(b4, max_side=3000)[0])) if a4 is not None and b4 is not None else 0
    qs = sorted(glob.glob(f'{W}/final_mask/{stem}_p*.png'))
    cq = sum(len(ocr_text(cv2.imread(x), max_side=3000)[0]) for x in qs)
    tl += cl; t4 += c4; tq += cq
    split = ''
    if 'split at' in line:
        split = line.split('split at')[1].split()[0]
    rows.append(f'{stem[-6:]:8} split {split:6}  loop {cl:5}  4x5 {c4:5}  quad {cq:5}  (loop-4x5 {cl-c4:+5})')
rows.append(f'TOTAL {len(spreads)} pages: loop+pivot {tl}  4x5 {t4} ({tl-t4:+})  quad {tq} ({tl-tq:+})')
out_txt = f'{W}/final_eval_out.txt' if len(sys.argv) <= 1 else f'{W}/final_eval_subset.txt'
open(out_txt, 'w').write('\n'.join(rows))
print('\n'.join(rows[-3:]))

"""Single pages: the loop warp against the mask quad, one page per photo.

A single is ONE page: the loop sheet is the deliverable, never a split half. The quad path produced one file per
single at work/final_mask/<STEM>.png (or _p1.png when it wrongly saw a spread); both shapes are accepted.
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
singles = [s for s in bench if not os.path.exists(f'{W}/final_mask/{s}_p1.png')]

rows = []
tl = tq = 0
# Line-at-a-time: an earlier run wrote only at the end and lost everything to its deadline under CPU contention.
outf = open(f'{W}/singles_eval_out.txt', 'w', buffering=1)
def emit(line: str) -> None:
    rows.append(line)
    outf.write(line + '\n')
for stem in singles:
    lp = f'{W}/loop_{stem}.json'
    if not os.path.exists(lp):
        emit(f'{stem[-6:]:8} no loop yet'); continue
    r = subprocess.run([sys.executable, '/home/asdf/pagedewarp/repo/scripts/session/loop_warp.py',
                        stem, lp, '--fold', '0.5', '--out', out, '--mask'],
                       capture_output=True, text=True, env=env)
    sheet = cv2.imread(f'{out}/{stem}_sheet.jpg')
    if sheet is None:
        emit(f'{stem[-6:]:8} warp failed'); continue
    cl = len(ocr_text(sheet, max_side=3000)[0])
    qs = sorted(glob.glob(f'{W}/final_mask/{stem}_p*.png')) or sorted(glob.glob(f'{W}/final_mask/{stem}.png'))
    cq = sum(len(ocr_text(cv2.imread(x), max_side=3000)[0]) for x in qs)
    tl += cl; tq += cq
    emit(f'{stem[-6:]:8} loop {cl:5}  quad {cq:5}  (loop-quad {cl-cq:+5})')
emit(f'TOTAL {sum(1 for r in rows if "loop " in r)} singles: loop {tl}  quad {tq} ({tl-tq:+})')
outf.close()
print('\n'.join(rows[-3:]))

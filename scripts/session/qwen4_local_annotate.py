#!/usr/bin/env python3
"""Ask local llama-server (Qwen4-35B-A3B) to annotate a page photo; warp with loop_warp.py.

Usage: qwen4_local_annotate.py STEM [--port 8139] [--side 1400] [--max-tokens 1200]
Writes work/qwen4_out/<STEM>_llm.json and the warp into work/qwen4_out/.
"""
import base64, json, os, re, subprocess, sys, time, urllib.request
import cv2

ROOT = '/home/asdf/pagedewarp'
STEM = sys.argv[1]
port = sys.argv[sys.argv.index('--port') + 1] if '--port' in sys.argv else '8139'
side = int(sys.argv[sys.argv.index('--side') + 1]) if '--side' in sys.argv else 1400
max_tokens = int(sys.argv[sys.argv.index('--max-tokens') + 1]) if '--max-tokens' in sys.argv else 1200
outdir = f'{ROOT}/work/qwen4_out'
os.makedirs(outdir, exist_ok=True)

img = cv2.imread(f'{ROOT}/work/pages100/{STEM}.jpg')
h, w = img.shape[:2]
sc = side / max(h, w)
small = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
_, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 90])
b64 = base64.b64encode(buf).decode()
print(f'{STEM}: view {small.shape[1]}x{small.shape[0]}')

PROMPT = """You are annotating a photograph of printed page(s) for document dewarping. Look at the image carefully.

What to annotate: the top-most complete printed page, OR if the photo shows a two-page spread (two pages joined at a gutter/crease) annotate BOTH pages together as ONE sheet - the gutter is INCLUDED, do not trace it as a boundary. Never annotate a page that is partly covered, or copies beneath the top sheet. If several separate pages lie far apart, annotate them as separate loops.

Return ONLY a JSON object, no prose, in this exact shape:
{"points": [[x,y], ...],
 "corners": [i_tl, i_tr, i_br, i_bl],
 "printed": "upright" | "rotated90cw" | "rotated180" | "rotated90ccw",
 "pivot": {"x": ..., "y": ..., "at": [i]} | null,
 "pages": 1 | 2}

Rules:
- "points": a closed loop of 16-30 [x,y] pairs, in normalized image coordinates (x = 0..1 left to right across the image width, y = 0..1 top to bottom down the image height).
- Order the loop CLOCKWISE around the outer paper edge IN THE READABLE ORIENTATION (so point 0 starts at the page's top-left corner as a reader sees it). If the text in the photo is rotated, the loop still starts at the readable top-left - which is a different image corner - and "printed" tells which rotation is needed to make the text upright ("upright" = text already upright).
- "corners": indices into "points" giving the top-left, top-right, bottom-right, bottom-left corners of the paper in the readable orientation, in that order.
- Put MANY points where the paper edge bends (around corners, creases, at the two ends of a gutter, anywhere the edge curves) and only 2 points along a straight run - the loop must follow the paper's own edge.
- "pivot": for a two-page spread, the point where the two pages meet (the crease/gutter apex at the outer edge of the loop, where the two page edges meet in a V); give its image-fraction x,y and "at": [index into points nearest to it]. Otherwise null.
- "pages": 2 if it is a spread with a gutter, else 1."""

body = {
    'model': 'qwen4',
    'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': PROMPT},
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
    ]}],
    'max_tokens': max_tokens,
    'temperature': 0.0,
    'chat_template_kwargs': {'enable_thinking': False},
}
req = urllib.request.Request(
    f'http://127.0.0.1:{port}/v1/chat/completions',
    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
t0 = time.time()
with urllib.request.urlopen(req, timeout=3000) as r:
    out = json.load(r)
dt = time.time() - t0
msg = out['choices'][0]['message'].get('content') or ''
u = out.get('usage', {})
print(f'elapsed {dt:.1f}s | prompt {u.get("prompt_tokens")} completion {u.get("completion_tokens")}')
print(msg[:800])
open(f'{outdir}/{STEM}_llm_raw.txt', 'w').write(msg)

m = re.search(r'\{.*\}', msg, re.S)
if not m:
    print('NO JSON'); sys.exit(1)
try:
    d = json.loads(m.group(0))
except Exception as e:
    print('BAD JSON:', e); sys.exit(1)
pts = [[float(p[0]), float(p[1])] for p in d['points']]
d['points'] = pts
d.setdefault('order', 'readable')
json.dump(d, open(f'{outdir}/{STEM}_llm.json', 'w'), indent=1)
print('points', len(pts), 'corners', d.get('corners'), 'printed', d.get('printed'), 'pivot', d.get('pivot'), 'pages', d.get('pages'))

r = subprocess.run([f'{ROOT}/.venv/bin/python', f'{ROOT}/repo/scripts/session/loop_warp.py', STEM,
                    f'{outdir}/{STEM}_llm.json', '--out', outdir, '--mask'],
                   capture_output=True, text=True, env={**os.environ, 'TMPDIR': f'{ROOT}/tmp3'})
print(r.stdout[-600:], r.stderr[-400:])

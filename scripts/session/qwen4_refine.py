#!/usr/bin/env python3
"""Second-pass test: show the model its own loop drawn on the photo and ask to fix the points."""
import base64, json, re, sys, time, urllib.request
import cv2, numpy as np

ROOT = '/home/asdf/pagedewarp'
STEM = sys.argv[1]
port = sys.argv[sys.argv.index('--port') + 1] if '--port' in sys.argv else '8139'
loop_path = sys.argv[sys.argv.index('--in') + 1] if '--in' in sys.argv else f'{ROOT}/work/qwen4_out/{STEM}_llm_fixed.json'
out_path = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else f'{ROOT}/work/qwen4_out/{STEM}_llm_refined.json'

img = cv2.imread(f'{ROOT}/work/pages100/{STEM}.jpg')
h, w = img.shape[:2]
sc = 1400 / max(h, w)
small = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
sh, sw = small.shape[:2]
d = json.load(open(loop_path))
pts = np.asarray(d['points'], float)
pv = (pts * [sw, sh]).astype(np.int32)
vis = small.copy()
cv2.polylines(vis, [pv.reshape(-1, 1, 2)], True, (0, 0, 255), 3)
for i, p in enumerate(pv):
    cv2.circle(vis, tuple(p), 5, (0, 255, 255), -1)
    cv2.putText(vis, str(i), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
for i in d.get('corners', []):
    cv2.circle(vis, tuple(pv[i]), 9, (0, 255, 0), 3)
cv2.imwrite(f'{ROOT}/work/qwen4_out/{STEM}_overlay.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
_, buf = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
b64 = base64.b64encode(buf).decode()

PROMPT = f"""This image is the photo with your previous page-boundary annotation drawn on it: the red closed polyline through the yellow numbered points (green circles = corner indices {d.get('corners')}). The yellow numbers are the point indices.

Below are your previous points in normalized image coordinates (x=0..1, y=0..1):
{json.dumps([[round(float(x),4), round(float(y),4)] for x,y in d['points']])}

Look carefully at where the red line lies relative to the actual PAPER EDGE along every side: where the red line is INSIDE the paper (missing paper / cutting content), where it is OUTSIDE on the table/background, and where it cuts across a corner or a curved edge.

Return ONLY JSON, no prose:
{{"points": [[x,y], ...], "corners": [i_tl, i_tr, i_br, i_bl]}}
with the corrected loop (closed, clockwise around the outer paper edge in READABLE orientation, 16-30 points, in the same normalized image coordinates). Keep the same numbering convention: point 0 is the readable top-left corner and the loop proceeds clockwise. Put more points where the edge bends (curves, corners, creases, gutter ends). Do not include background or shadow beyond the paper; do not cut into the paper."""

body = {'model': 'qwen4', 'messages': [{'role': 'user', 'content': [
    {'type': 'text', 'text': PROMPT},
    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}}]}],
    'max_tokens': 1200, 'temperature': 0.0, 'chat_template_kwargs': {'enable_thinking': False}}
req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(),
                             headers={'Content-Type': 'application/json'})
t0 = time.time()
out = json.load(urllib.request.urlopen(req, timeout=3000))
dt = time.time() - t0
msg = out['choices'][0]['message'].get('content') or ''
print(f'elapsed {dt:.1f}s | completion {out.get("usage", {}).get("completion_tokens")}')
print(msg[:600])
open(f'{ROOT}/work/qwen4_out/{STEM}_llm_refine_raw.txt', 'w').write(msg)
m = re.search(r'\{.*\}', msg, re.S)
if not m:
    print('NO JSON'); sys.exit(1)
try:
    nd = json.loads(m.group(0))
except Exception as e:
    print('BAD JSON', e); sys.exit(1)
nd['points'] = [[float(p[0]), float(p[1])] for p in nd['points']]
nd.setdefault('order', 'readable'); nd.setdefault('pivot', None); nd.setdefault('pages', 1)
json.dump(nd, open(out_path, 'w'), indent=1)
print('new points', len(nd['points']), 'corners', nd.get('corners'))

"""Recover lattice annotations from the session transcript.

Agent results are delivered into the conversation, and the conversation is journalled as
JSONL, so a result whose short-term delivery has expired is still recoverable there.
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, '/home/asdf/pagedewarp/work')
from collect_uv import parse_any

SESSION = Path(sys.argv[1])
out_path = Path(sys.argv[2])
bench = json.load(open('/home/asdf/pagedewarp/work/bench_stems.json'))

merged = {}
for f in ('uv_lattices2.json', 'uv_validate.json'):
    p = Path('/home/asdf/pagedewarp/work') / f
    if p.exists():
        for k, v in json.load(open(p)).items():
            merged[k] = v if isinstance(v, dict) else {"printed": "unknown", "points": v}

lines = 0
with SESSION.open(errors="ignore") as fh:
    for line in fh:
        if "IMG_" not in line:
            continue
        lines += 1
        try:
            rec = json.loads(line)
        except Exception:
            continue
        blob = json.dumps(rec)
        # structured payloads
        for m in re.finditer(r'\{\s*"stem"\s*:\s*"(IMG_[0-9_]+)".*?"points"\s*:\s*(\[\[.*?\]\])', blob):
            pass
        # free text (prose answers and task-result bodies)
        text = blob.replace('\\n', '\n').replace('\\"', '"')
        got = parse_any(text)
        if not got:
            continue
        # a result that names exactly one orientation means it for all of its pages
        seen = {l for l in ("upright", "upside_down", "rotated_cw", "rotated_ccw")
                if l in text.lower()}
        only = next(iter(seen)) if len(seen) == 1 else None
        for k, v in got.items():
            prev = merged.get(k)
            if prev is None or prev.get('printed') == 'unknown':
                if v.get('printed') == 'unknown' and only:
                    v['printed'] = only
                merged[k] = v

out_path.write_text(json.dumps(merged, indent=1))
miss = [s for s in bench if s not in merged]
print(f"scanned {lines} lines | merged {len(merged)}/100 | unknown {sum(1 for v in merged.values() if v['printed']=='unknown')}")
print("missing:", len(miss), miss[:10])

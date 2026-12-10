"""Merge lattice annotations from agent outputs, whatever shape they arrive in.

Seen so far: structured JSON with a `pages` array; `### STEM — printed: lab` headers with
`(x,y)` pairs; `## STEM` headers with `[x,y]` arrays; and labels in a markdown table with
bold stems and `(x,y)` pairs. The parser therefore keys on the stem itself, takes the
segment that contains sixteen pairs, and looks for a label near the stem.
"""
import json, re, sys
from pathlib import Path

STEMANY = re.compile(r"IMG_[0-9]{8}_[0-9]{6}")
LABELS = ("upright", "upside_down", "rotated_cw", "rotated_ccw")
PAIR_B = re.compile(r"\[\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*\]")
PAIR_P = re.compile(r"\(\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*\)")
# bare pairs, as in "row1: 0.8100,0.8380  0.5767,0.8280 ...": a decimal is required so that
# page numbers and counts in prose are not mistaken for coordinates
PAIR_RAW = re.compile(r"(?<![\[\(])(\d*\.\d+)\s*,\s*(\d*\.\d+)(?![\]\)])")


def parse_any(text: str) -> dict:
    out = {}
    marks = [(m.start(), m.end(), m.group(0)) for m in STEMANY.finditer(text)]
    for idx, (s, e, stem) in enumerate(marks):
        end = marks[idx + 1][0] if idx + 1 < len(marks) else len(text)
        body = text[e:end]
        pairs = PAIR_B.findall(body) or PAIR_P.findall(body) or PAIR_RAW.findall(body)
        if len(pairs) < 16:
            continue
        pts = [[round(float(a), 5), round(float(b), 5)] for a, b in pairs[:16]]
        # the label can precede the stem (an orientation table first, then the points),
        # so look back as well as forward, stopping at the previous stem
        start = marks[idx - 1][1] if idx else max(0, s - 2000)
        window = text[max(0, start if idx else s - 2000):e + 400].lower()
        label = next((l for l in LABELS if l in window), None)
        if label is None:
            for m in re.finditer(re.escape(stem) + r"[^\n]{0,160}", text):
                hit = next((l for l in LABELS if l in m.group(0).lower()), None)
                if hit:
                    label = hit
                    break
        out[stem] = {"printed": label or "unknown", "points": pts}
    return out


def collect(ids):
    merged = {}
    for f in ('uv_lattices2.json', 'uv_validate.json'):
        p = Path('/home/asdf/pagedewarp/work') / f
        if p.exists():
            for k, v in json.load(open(p)).items():
                merged[k] = v if isinstance(v, dict) else {"printed": "unknown", "points": v}
    problems = []
    for aid in ids:
        try:
            raw = output(aid)
        except Exception:
            problems.append(aid); continue
        if not raw:
            problems.append(aid); continue
        data = None
        try:
            data = json.loads(raw)
        except Exception:
            data = None
        if isinstance(data, dict) and data.get("pages"):
            for p in data["pages"]:
                if len(p.get("points") or []) == 16:
                    merged[p["stem"].strip()] = {"printed": p.get("printed", "unknown"),
                                                 "points": p["points"]}
        else:
            merged.update(parse_any(raw))
    return merged, problems


if __name__ == "__main__":
    ids = sys.argv[2:]
    merged, problems = collect(ids)
    Path(sys.argv[1]).write_text(json.dumps(merged, indent=1))
    bench = json.load(open('/home/asdf/pagedewarp/work/bench_stems.json'))
    miss = [s for s in bench if s not in merged]
    print(f"total {len(merged)}/100 | no output {len(problems)} | missing {len(miss)}")
    print("unknown orientation:", sum(1 for v in merged.values() if v['printed'] == 'unknown'))

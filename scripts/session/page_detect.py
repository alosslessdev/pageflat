"""Second-chance page detector: does this photo contain a document page?

The automatic pipeline's content gate rejects photo-heavy or rotated pages on textured
backgrounds (measured 2 of 6 sampled rejections were real pages). This gives every
gate-rejected photo one binary vision-model vote; the YES set is reprocessed with a
relaxed gate. Runs against any OpenAI-compatible endpoint (llama-server).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.request

PROMPT = ("Look at this photograph. Does it contain a document page - a sheet of paper or an "
          "open book/magazine spread carrying printed text or a printed layout? Answer with a "
          "single word: yes or no.")


def ask(url: str, path: str, timeout: int = 300) -> str:
    with open(path, 'rb') as fh:
        b64 = base64.b64encode(fh.read()).decode()
    body = json.dumps({
        "model": "page-detect",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
        "max_tokens": 4,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(f'{url}/v1/chat/completions', data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.load(resp)
    text = out["choices"][0]["message"]["content"].strip().lower()
    iy, inn = text.find("yes"), text.find("no")
    if iy == -1 and inn == -1:
        return f"?{text[:40]}"
    if iy == -1:
        return "no"
    if inn == -1:
        return "yes"
    return "yes" if iy < inn else "no"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = {}
    for i, p in enumerate(args.images):
        try:
            rows[p] = ask(args.url, p)
        except Exception as exc:  # noqa: BLE001
            rows[p] = f"error:{exc}"
        print(f"[{i + 1}/{len(args.images)}] {rows[p]:<10} {p.split('/')[-1]}", flush=True)
    if args.out:
        with open(args.out, 'w') as fh:
            json.dump(rows, fh, indent=1)
    yes = sum(1 for v in rows.values() if v == "yes")
    print(f"yes {yes} / {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""OCR engine pilot for flattened page images.

Evaluates tesseract (spa; spa+chi_sim), EasyOCR (es+en), and mindee/doctr
(CRNN and PARSeq recognition backbones) on ten flattened pages.

Writes:
  - /home/asdf/pagedewarp/work/ocr_pilot_out.txt   (summary + excerpts)
  - /home/asdf/pagedewarp/work/ocr_pilot_texts/    (full transcriptions)
  - /home/asdf/pagedewarp/work/ocr_pilot_results.json (machine-readable results)

Usage:  TMPDIR=/home/asdf/pagedewarp/tmp3 .venv/bin/python \
          scripts/session/ocr_pilot.py [--reuse]
--reuse reuses existing ocr_pilot_results.json/full texts without re-running models.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/asdf/pagedewarp")
PAGES_DIR = ROOT / "work" / "flat_pages"
OUT_TXT = ROOT / "work" / "ocr_pilot_out.txt"
OUT_TEXTS = ROOT / "work" / "ocr_pilot_texts"
OUT_JSON = ROOT / "work" / "ocr_pilot_results.json"
TESSDATA_CUSTOM = str(ROOT / "tessdata")

TARGET_PAGES = [
    ("IMG_20260506_225038_p1", "Spanish text-heavy (DIAaDIA article/graphic)"),
    ("IMG_20260506_225038_p2", "Spanish text-heavy (MEDIO AMBIENTE continuation)"),
    ("IMG_20251229_122504_p1", "Spanish text-heavy (newspaper article)"),
    ("IMG_20260506_224611_p1", "Spanish text-heavy (DIAaDIA INTERNET/FTP)"),
    ("IMG_20260506_225734_p1", "Spanish text-heavy (La cocina / Mamita SAMSUNG)"),
    ("IMG_20260104_124522_p1", "Chinese-Spanish (photo + Chinese company/calendar)"),
    ("IMG_20260506_224522_p1", "Photo-heavy Spanish (PANAFOTO flyer)"),
    ("IMG_20260506_224440_p1", "Photo-heavy Spanish (Indurama catalog)"),
    ("IMG_20260506_225057_p1", "Photo-heavy Spanish (DIAaDIA recycling graphic)"),
    ("IMG_20260506_225057_p2", "Photo-heavy Spanish (MEDIO AMBIENTE / Ahorros Verde)"),
]


def count_words_chars(text: str) -> tuple[int, int]:
    toks = text.split()
    words = sum(1 for t in toks if any(ch.isalnum() for ch in t))
    chars = len(re.sub(r"\s+", "", text))
    return words, chars


def count_cjk(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def clean_lines(text: str) -> list[str]:
    out = []
    for ln in text.replace("\x0c", "\n").splitlines():
        ln = " ".join(ln.split())
        if ln:
            out.append(ln)
    return out


def make_excerpt(text: str, n: int = 5) -> str:
    return "\n".join(clean_lines(text)[:n])


# ---------------------------------------------------------------- tesseract
class TesseractEngine:
    def __init__(self, name: str, lang: str, tessdata_prefix: str | None):
        self.name = name
        self.lang = lang
        self.env = os.environ.copy()
        if tessdata_prefix is None:
            self.env.pop("TESSDATA_PREFIX", None)
        else:
            self.env["TESSDATA_PREFIX"] = tessdata_prefix

    def warm(self):
        # one throwaway run to warm page cache / tesseract process
        p = str(PAGES_DIR / "IMG_20260506_225038_p1.png")
        subprocess.run(["tesseract", p, "stdout", "-l", self.lang, "--psm", "3"],
                       env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def transcribe(self, path: str) -> str:
        r = subprocess.run(
            ["tesseract", path, "stdout", "-l", self.lang, "--psm", "3"],
            env=self.env, capture_output=True, text=True, timeout=180,
        )
        return r.stdout.strip("\n")


# ---------------------------------------------------------------- EasyOCR
def easyocr_lines(results) -> list[str]:
    """Reconstruct sensible reading-order lines from EasyOCR box output."""
    if not results:
        return []
    items = []
    for bbox, txt, conf in results:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        txt = " ".join(str(txt).split())
        if txt:
            items.append([x0, y0, x1, y1, txt, (y0 + y1) / 2.0, max(1.0, y1 - y0)])
    if not items:
        return []
    # group by vertical overlap / center closeness, then sort lines by y and boxes by x
    items.sort(key=lambda it: (it[5], it[0]))
    med_h = sorted(it[6] for it in items)[len(items) // 2]
    lines: list[list] = []
    line_meta: list[float] = []
    for it in items:
        cy, h = it[5], it[6]
        placed = False
        # find existing line whose y-range overlaps substantially
        for idx in range(len(lines) - 1, -1, -1):
            lcy = line_meta[idx]
            if abs(cy - lcy) <= max(8.0, 0.55 * max(h, med_h)):
                lines[idx].append(it)
                # update mean cy
                line_meta[idx] = sum(x[5] for x in lines[idx]) / len(lines[idx])
                placed = True
                break
        if not placed:
            lines.append([it])
            line_meta.append(cy)
    # merge near-duplicate line buckets that ended up adjacent
    order = sorted(range(len(lines)), key=lambda i: line_meta[i])
    out = []
    for i in order:
        boxes = sorted(lines[i], key=lambda it: it[0])
        out.append(" ".join(b[4] for b in boxes))
    return out


class EasyOCREngine:
    def __init__(self, name: str, langs: list[str]):
        import easyocr
        self.name = name
        self.langs = langs
        self.reader = easyocr.Reader(langs, gpu=True, verbose=False)

    def warm(self):
        import cv2
        im = cv2.imread(str(PAGES_DIR / "IMG_20260506_225038_p1.png"))
        if im is not None:
            h, w = im.shape[:2]
            im = cv2.resize(im, (max(32, w // 3), max(32, h // 3)))
            self.reader.readtext(im, detail=1, paragraph=False, decoder="greedy")

    def transcribe(self, path: str) -> str:
        import cv2
        im = cv2.imread(path)
        res = self.reader.readtext(im, detail=1, paragraph=False, decoder="greedy")
        return "\n".join(easyocr_lines(res))


# ---------------------------------------------------------------- doctr
class DoctrEngine:
    def __init__(self, name: str, reco_arch: str):
        import torch
        from doctr.models import ocr_predictor
        self.name = name
        self.reco_arch = reco_arch
        self.predictor = ocr_predictor(pretrained=True, reco_arch=reco_arch)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # doctr's predictor doesn't expose a device argument; move its models directly
        self.predictor.det_predictor.model.to(self.device)
        self.predictor.reco_predictor.model.to(self.device)
        self.predictor.det_predictor.model.eval()
        self.predictor.reco_predictor.model.eval()

    def warm(self):
        import cv2
        im = cv2.imread(str(PAGES_DIR / "IMG_20260506_225038_p1.png"))[:, :, ::-1]
        h, w = im.shape[:2]
        small = cv2.resize(im, (max(32, w // 3), max(32, h // 3)))
        self.predictor([small])

    def transcribe(self, path: str) -> str:
        import cv2
        im = cv2.imread(path)
        if im is None:
            raise RuntimeError(f"cannot read {path}")
        im = im[:, :, ::-1]
        doc = self.predictor([im])
        lines = []
        for page in doc.pages:
            for block in page.blocks:
                for line in block.lines:
                    ln = " ".join(w.value for w in line.words)
                    ln = " ".join(ln.split())
                    if ln:
                        lines.append(ln)
        return "\n".join(lines)


def build_engines():
    specs = [
        (TesseractEngine, ("tesseract_spa", "spa", None)),
        (TesseractEngine, ("tesseract_spa_chi_sim", "spa+chi_sim", TESSDATA_CUSTOM)),
        (EasyOCREngine, ("easyocr_es_en", ["es", "en"])),
        (DoctrEngine, ("doctr_crnn_vgg16_bn", "crnn_vgg16_bn")),
        (DoctrEngine, ("doctr_parseq", "parseq")),
    ]
    engines = []
    for cls, args in specs:
        t0 = time.perf_counter()
        eng = cls(*args)
        eng.load_s = time.perf_counter() - t0
        engines.append(eng)
    return engines


def describe_env():
    lines = []
    lines.append(f"python: {sys.version.split()[0]}")
    try:
        import torch
        lines.append(f"torch: {torch.__version__}, cuda_available={torch.cuda.is_available()}"
                     + (f", gpu={torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    except Exception as e:
        lines.append(f"torch: unavailable ({e})")
    try:
        v = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
        lines.append(f"tesseract: {v}")
    except Exception as e:
        lines.append(f"tesseract: unknown ({e})")
    try:
        import easyocr
        lines.append(f"easyocr: {easyocr.__version__} (models cached in ~/.EasyOCR/model)")
    except Exception as e:
        lines.append(f"easyocr: unavailable ({e})")
    try:
        import doctr
        lines.append(f"doctr: {doctr.__version__}")
    except Exception as e:
        lines.append(f"doctr: unavailable ({e})")
    return lines


def main():
    reuse = "--reuse" in sys.argv
    OUT_TEXTS.mkdir(parents=True, exist_ok=True)

    if reuse and OUT_JSON.exists():
        data = json.loads(OUT_JSON.read_text())
        results = data["results"]
        meta = data.get("meta", {})
    else:
        engines = build_engines()
        results: dict[str, dict[str, dict]] = {}
        meta: dict[str, dict] = {"env": describe_env(), "engines": {}}
        for eng in engines:
            t_init = time.perf_counter()
            try:
                eng.warm()
            except Exception as e:
                print(f"WARNING warm-up failed for {eng.name}: {e}", file=sys.stderr)
            warm_s = time.perf_counter() - t_init
            meta["engines"][eng.name] = {
                "load_s": round(getattr(eng, "load_s", 0.0), 3),
                "warm_s": round(warm_s, 3),
                "kind": type(eng).__name__,
            }
            res_eng = {}
            print(f"Running {eng.name} ...", flush=True)
            for page, category in TARGET_PAGES:
                path = str(PAGES_DIR / f"{page}.png")
                t0 = time.perf_counter()
                try:
                    text = eng.transcribe(path)
                    err = None
                except Exception as e:
                    text = ""
                    err = f"{type(e).__name__}: {e}"
                dt = time.perf_counter() - t0
                words, chars = count_words_chars(text)
                (OUT_TEXTS / f"{eng.name}__{page}.txt").write_text(text)
                res_eng[page] = {
                    "time_s": round(dt, 3),
                    "words": words,
                    "chars": chars,
                    "cjk": count_cjk(text),
                    "excerpt": make_excerpt(text, 5),
                    "error": err,
                }
            results[eng.name] = res_eng
        data = {"meta": meta, "results": results}
        OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=1))

    # -------- write report
    lines: list[str] = []
    lines.append("OCR ENGINE PILOT — flattened pages")
    lines.append("=" * 78)
    for l in meta.get("env", describe_env()):
        lines.append(l)
    lines.append("")
    lines.append("Timing: warm per-page wall time, model load/init excluded. "
                 "See meta for warm-up/load timings.")
    lines.append("Word count: whitespace tokens containing at least one alphanumeric char.")
    lines.append("Pages:")
    for p, cat in TARGET_PAGES:
        lines.append(f"  {p}  [{cat}]")
    lines.append("")
    lines.append("Engine load / warm-up timings (excluded from per-page timing):")
    for ename, em in meta.get("engines", {}).items():
        lines.append(f"  {ename}: load={em.get('load_s')} s, warm-up={em.get('warm_s')} s")
    lines.append("")

    for ename, per_page in results.items():
        lines.append("=" * 78)
        lines.append(f"ENGINE: {ename}")
        lines.append("=" * 78)
        lines.append(f"{'page':26s} {'time_s':>8s} {'words':>6s} {'chars':>6s} {'cjk':>4s}  error")
        for page, cat in TARGET_PAGES:
            r = per_page[page]
            lines.append(f"{page:26s} {r['time_s']:8.2f} {r['words']:6d} "
                         f"{r['chars']:6d} {r['cjk']:4d}  {r.get('error') or ''}")
        lines.append("")
        for page, cat in TARGET_PAGES:
            r = per_page[page]
            lines.append(f"--- {page}   ({r['time_s']:.2f}s, {r['words']} words, {r['chars']} chars, {r['cjk']} CJK)")
            lines.append(r["excerpt"] if r["excerpt"].strip() else "(empty)")
            lines.append("")

    lines.append("=" * 78)
    lines.append("SUMMARY")
    lines.append("=" * 78)
    lines.append(f"{'engine':26s} {'mean_s/page':>12s} {'median_s':>9s} {'mean_words':>10s} {'total_words':>11s} {'cjk_total':>9s}")
    for ename, per_page in results.items():
        times = sorted(per_page[p]["time_s"] for p, _ in TARGET_PAGES)
        mean_t = sum(times) / len(times)
        med_t = times[len(times) // 2]
        words = [per_page[p]["words"] for p, _ in TARGET_PAGES]
        cjk = sum(per_page[p]["cjk"] for p, _ in TARGET_PAGES)
        lines.append(f"{ename:26s} {mean_t:12.2f} {med_t:9.2f} {sum(words)/len(words):10.1f} "
                     f"{sum(words):11d} {cjk:9d}")
    lines.append("")

    OUT_TXT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_TXT}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

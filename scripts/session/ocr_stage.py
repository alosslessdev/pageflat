#!/usr/bin/env python3
"""OCR stage for flattened page images.

For every page in work/flat_manifest.json:
  1. Run one tesseract spa+chi_sim pass on a max-side-1600 copy of the page.
     If CJK characters > 5% of non-space characters, route to EasyOCR ch_sim+en;
     otherwise route to mindee/doctr PARSeq.
  2. Run the chosen engine on GPU, writing work/ocr_text/<page_stem>.txt and
     recording stem, page file, engine, route reason, words, wall time (and
     supporting route/engine details) in work/ocr_manifest.json.
  3. No accent or orthography restoration is applied here; doctr text is
     recorded as produced.
  4. Idempotent: pages whose .txt is newer than the page .png are skipped,
     reusing their prior manifest entry (use --force to re-run everything).

Usage:
  TMPDIR=/home/asdf/pagedewarp/tmp3 .venv/bin/python \
      scripts/session/ocr_stage.py [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/home/asdf/pagedewarp")
FLAT_MANIFEST = ROOT / "work" / "flat_manifest.json"
PAGES_DIR = ROOT / "work" / "flat_pages"
TEXT_DIR = ROOT / "work" / "ocr_text"
MANIFEST_OUT = ROOT / "work" / "ocr_manifest.json"
REPORT_OUT = ROOT / "work" / "ocr_stage_report.txt"

TESSDATA_PREFIX = str(ROOT / "tessdata")
ROUTE_PSM = "3"
ROUTE_MAX_SIDE = 1600
CJK_THRESHOLD = 0.05  # > 5 % of non-space characters
ENGINE_DEFAULT = "doctr_parseq"
ENGINE_CJK = "easyocr_ch_sim_en"

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
NONSPACE_RE = re.compile(r"\S")


def count_cjk(text: str) -> int:
    return len(CJK_RE.findall(text))


def count_nonspace(text: str) -> int:
    return len(NONSPACE_RE.findall(text))


def count_words_chars(text: str) -> tuple[int, int]:
    """Words = whitespace tokens with at least one alphanumeric character."""
    toks = text.split()
    words = sum(1 for t in toks if any(ch.isalnum() for ch in t))
    chars = len(re.sub(r"\s+", "", text))
    return words, chars


# ---------------------------------------------------------------- doctr PARSeq
class DoctrParSeqEngine:
    name = ENGINE_DEFAULT

    def __init__(self):
        import torch
        from doctr.models import ocr_predictor
        self.predictor = ocr_predictor(pretrained=True, reco_arch="parseq")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.predictor.det_predictor.model.to(self.device)
        self.predictor.reco_predictor.model.to(self.device)
        self.predictor.det_predictor.model.eval()
        self.predictor.reco_predictor.model.eval()

    def warm(self, path: str):
        import cv2
        im = cv2.imread(path)
        if im is None:
            return
        im = im[:, :, ::-1]
        h, w = im.shape[:2]
        scale = min(1.0, 700.0 / max(h, w))
        if scale < 1.0:
            im = cv2.resize(im, (max(32, int(w * scale)), max(32, int(h * scale))))
        self.predictor([im])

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


# ---------------------------------------------------------------- EasyOCR
def easyocr_lines(results) -> list[str]:
    """Reconstruct reading-order lines from EasyOCR box output."""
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
    items.sort(key=lambda it: (it[5], it[0]))
    med_h = sorted(it[6] for it in items)[len(items) // 2]
    lines: list[list] = []
    line_meta: list[float] = []
    for it in items:
        cy, h = it[5], it[6]
        placed = False
        for idx in range(len(lines) - 1, -1, -1):
            if abs(cy - line_meta[idx]) <= max(8.0, 0.55 * max(h, med_h)):
                lines[idx].append(it)
                line_meta[idx] = sum(x[5] for x in lines[idx]) / len(lines[idx])
                placed = True
                break
        if not placed:
            lines.append([it])
            line_meta.append(cy)
    order = sorted(range(len(lines)), key=lambda i: line_meta[i])
    return [" ".join(b[4] for b in sorted(lines[i], key=lambda it: it[0])) for i in order]


class EasyOCRChineseEngine:
    name = ENGINE_CJK

    def __init__(self):
        import easyocr
        self.reader = easyocr.Reader(["ch_sim", "en"], gpu=True, verbose=False)

    def warm(self, path: str):
        import cv2
        im = cv2.imread(path)
        if im is None:
            return
        h, w = im.shape[:2]
        scale = min(1.0, 700.0 / max(h, w))
        if scale < 1.0:
            im = cv2.resize(im, (max(32, int(w * scale)), max(32, int(h * scale))))
        self.reader.readtext(im, detail=1, paragraph=False, decoder="greedy")

    def transcribe(self, path: str) -> str:
        import cv2
        im = cv2.imread(path)
        if im is None:
            raise RuntimeError(f"cannot read {path}")
        res = self.reader.readtext(im, detail=1, paragraph=False, decoder="greedy")
        return "\n".join(easyocr_lines(res))


# ---------------------------------------------------------------- routing pass
class CjkRouter:
    """One tesseract spa+chi_sim pass on a max-side-1600 copy of the page."""

    def __init__(self, tmpdir: str):
        self.tmpdir = Path(tmpdir)
        self.tmpdir.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.tmpdir / "_ocr_stage_route.png"
        self.env = os.environ.copy()
        self.env["TESSDATA_PREFIX"] = TESSDATA_PREFIX

    def route(self, page_path: Path) -> dict:
        import cv2
        t0 = time.perf_counter()
        im = cv2.imread(str(page_path))
        if im is None:
            raise RuntimeError(f"cannot read page image {page_path}")
        h, w = im.shape[:2]
        max_side = max(h, w)
        if max_side > ROUTE_MAX_SIDE:
            scale = ROUTE_MAX_SIDE / float(max_side)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(self.tmp_path), im):
                raise RuntimeError(f"failed to write route temp image {self.tmp_path}")
            route_input = str(self.tmp_path)
        else:
            route_input = str(page_path)
        proc = subprocess.run(
            ["tesseract", route_input, "stdout", "-l", "spa+chi_sim", "--psm", ROUTE_PSM],
            env=self.env, capture_output=True, text=True, timeout=180,
        )
        text = proc.stdout.replace("\x0c", "\n")
        route_time = time.perf_counter() - t0
        cjk = count_cjk(text)
        nonspace = count_nonspace(text)
        ratio = (cjk / nonspace) if nonspace > 0 else 0.0
        if ratio > CJK_THRESHOLD:
            engine = ENGINE_CJK
            reason = (f"tesseract spa+chi_sim @max_side {ROUTE_MAX_SIDE}: "
                      f"CJK {cjk}/{nonspace} nonspace = {ratio:.4%} > {CJK_THRESHOLD:.1%} -> {ENGINE_CJK}")
        else:
            engine = ENGINE_DEFAULT
            reason = (f"tesseract spa+chi_sim @max_side {ROUTE_MAX_SIDE}: "
                      f"CJK {cjk}/{nonspace} nonspace = {ratio:.4%} <= {CJK_THRESHOLD:.1%} -> {ENGINE_DEFAULT}")
        return {
            "engine": engine,
            "route_reason": reason,
            "route_time_s": round(route_time, 3),
            "route_cjk_chars": cjk,
            "route_nonspace_chars": nonspace,
            "route_cjk_ratio": round(ratio, 6),
        }

    def cleanup(self):
        try:
            self.tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def iter_manifest_pages(flat_manifest: dict):
    """Yield (stem, page_file) in deterministic manifest order."""
    for stem in flat_manifest:  # JSON object order is stable
        entry = flat_manifest[stem]
        for fname in entry.get("files", []):
            yield stem, fname


def load_old_manifest() -> dict[str, dict]:
    if not MANIFEST_OUT.exists():
        return {}
    try:
        data = json.loads(MANIFEST_OUT.read_text())
    except Exception:
        return {}
    pages = data.get("pages", [])
    if isinstance(pages, dict):
        return pages
    out = {}
    for e in pages:
        if isinstance(e, dict) and "page_file" in e:
            out[e["page_file"]] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run pages even if txt is newer than png")
    args = ap.parse_args()

    script_t0 = time.perf_counter()
    tmpdir = os.environ.get("TMPDIR") or "/home/asdf/pagedewarp/tmp3"
    os.environ["TMPDIR"] = tmpdir
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    flat_manifest = json.loads(FLAT_MANIFEST.read_text())
    page_list = list(iter_manifest_pages(flat_manifest))
    total_pages = len(page_list)

    old_entries = load_old_manifest()
    entries: list[dict] = []
    pending: list[tuple[int, str, str, Path, Path]] = []

    skipped = 0
    for idx, (stem, page_file) in enumerate(page_list):
        page_path = PAGES_DIR / page_file
        page_stem = Path(page_file).stem
        text_path = TEXT_DIR / f"{page_stem}.txt"
        if (not args.force) and text_path.exists() and old_entries.get(page_file):
            png_mtime = page_path.stat().st_mtime_ns
            txt_mtime = text_path.stat().st_mtime_ns
            if txt_mtime > png_mtime:
                entries.append(dict(old_entries[page_file]))
                skipped += 1
                continue
        pending.append((idx, stem, page_file, page_path, text_path))

    print(f"OCR stage: {total_pages} pages, {skipped} skipped by freshness, {len(pending)} to process", flush=True)

    router = CjkRouter(tmpdir)
    doctr_engine = None
    easyocr_engine = None
    engine_init = {}
    processed = 0
    run_wall_sum = 0.0
    route_time_sum = 0.0
    engine_time_sum = 0.0
    errors = []

    def get_doctr():
        nonlocal doctr_engine
        if doctr_engine is None:
            t = time.perf_counter()
            doctr_engine = DoctrParSeqEngine()
            load_s = time.perf_counter() - t
            t = time.perf_counter()
            # warm on first pending page
            if pending:
                try:
                    doctr_engine.warm(str(pending[0][3]))
                except Exception as e:
                    print(f"WARNING doctr warmup failed: {e}", file=sys.stderr)
            warm_s = time.perf_counter() - t
            engine_init["doctr_parseq"] = {"load_s": round(load_s, 3), "warm_s": round(warm_s, 3)}
            print(f"doctr_parseq ready (load {load_s:.2f}s, warm {warm_s:.2f}s)", flush=True)
        return doctr_engine

    def get_easyocr(first_page_path: Path):
        nonlocal easyocr_engine
        if easyocr_engine is None:
            t = time.perf_counter()
            easyocr_engine = EasyOCRChineseEngine()
            load_s = time.perf_counter() - t
            t = time.perf_counter()
            try:
                easyocr_engine.warm(str(first_page_path))
            except Exception as e:
                print(f"WARNING easyocr warmup failed: {e}", file=sys.stderr)
            warm_s = time.perf_counter() - t
            engine_init["easyocr_ch_sim_en"] = {"load_s": round(load_s, 3), "warm_s": round(warm_s, 3)}
            print(f"easyocr_ch_sim_en ready (load {load_s:.2f}s, warm {warm_s:.2f}s)", flush=True)
        return easyocr_engine

    def write_manifest():
        # preserve manifest page order; skipped entries already inserted; pending processed entries keyed by page_file
        by_file = {e["page_file"]: e for e in entries}
        ordered = [by_file[f] for _, f in page_list if f in by_file]
        meta = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "routing": {
                "engine": "tesseract_spa_chi_sim",
                "tessdata_prefix": TESSDATA_PREFIX,
                "psm": ROUTE_PSM,
                "max_side": ROUTE_MAX_SIDE,
                "cjk_threshold": CJK_THRESHOLD,
            },
            "engines": {"default": ENGINE_DEFAULT, "cjk": ENGINE_CJK},
            "total_pages": total_pages,
            "processed_pages": processed,
            "skipped_pages": skipped,
            "engine_init": engine_init,
        }
        MANIFEST_OUT.write_text(json.dumps({"meta": meta, "pages": ordered}, ensure_ascii=False, indent=1))

    # process pending pages in manifest order; write text + manifest after each page
    for k, (idx, stem, page_file, page_path, text_path) in enumerate(pending):
        p_t0 = time.perf_counter()
        route = None
        init_elapsed = 0.0
        try:
            route = router.route(page_path)
            engine_name = route["engine"]
            if engine_name == ENGINE_CJK:
                init_t0 = time.perf_counter()
                eng = get_easyocr(page_path)
                init_elapsed = time.perf_counter() - init_t0
            else:
                init_t0 = time.perf_counter()
                eng = get_doctr()
                init_elapsed = time.perf_counter() - init_t0
            e_t0 = time.perf_counter()
            text = eng.transcribe(str(page_path))
            engine_time = time.perf_counter() - e_t0
            error = None
        except Exception as exc:
            # keep going on per-page failures; record empty text and error in manifest
            if route is None:
                route = {
                    "engine": ENGINE_DEFAULT, "route_reason": "routing failed",
                    "route_time_s": 0.0, "route_cjk_chars": 0,
                    "route_nonspace_chars": 0, "route_cjk_ratio": 0.0,
                }
            engine_name = route.get("engine", ENGINE_DEFAULT)
            text = ""
            engine_time = 0.0
            error = f"{type(exc).__name__}: {exc}"
            errors.append({"page_file": page_file, "error": error})
            print(f"ERROR {page_file}: {error}", flush=True)
        wall_time = time.perf_counter() - p_t0 - init_elapsed
        words, chars = count_words_chars(text)
        text_path.write_text(text, encoding="utf-8")
        entry = {
            "stem": stem,
            "page_file": page_file,
            "text_file": f"work/ocr_text/{text_path.name}",
            "engine": engine_name,
            "route_reason": route["route_reason"],
            "words": words,
            "wall_time_s": round(wall_time, 3),
            "engine_time_s": round(engine_time, 3),
            "route_time_s": route["route_time_s"],
            "route_cjk_chars": route["route_cjk_chars"],
            "route_nonspace_chars": route["route_nonspace_chars"],
            "route_cjk_ratio": route["route_cjk_ratio"],
            "chars": chars,
            "cjk_chars": count_cjk(text),
        }
        if error:
            entry["error"] = error
        entries.append(entry)
        processed += 1
        run_wall_sum += wall_time
        route_time_sum += route["route_time_s"]
        engine_time_sum += engine_time
        write_manifest()
        if processed % 10 == 0 or k == len(pending) - 1:
            print(f"  processed {processed}/{len(pending)} (last: {page_file} -> {engine_name}, "
                  f"{words} words, {wall_time:.2f}s)", flush=True)

    router.cleanup()
    # final manifest (also refreshes skipped entries / meta when everything was skipped)
    write_manifest()

    script_wall = time.perf_counter() - script_t0

    # summary: engine split and low-word pages (manifest order)
    by_file = {e["page_file"]: e for e in entries}
    ordered_final = [by_file[f] for _, f in page_list if f in by_file]
    engine_split: dict[str, int] = {}
    for e in ordered_final:
        engine_split[e["engine"]] = engine_split.get(e["engine"], 0) + 1
    total_manifest_wall = sum(float(e.get("wall_time_s", 0.0)) for e in ordered_final)
    total_manifest_route = sum(float(e.get("route_time_s", 0.0)) for e in ordered_final)
    total_manifest_engine = sum(float(e.get("engine_time_s", 0.0)) for e in ordered_final)
    low_words = [e for e in ordered_final if e.get("words", 0) < 10]

    report = []
    report.append("OCR STAGE REPORT")
    report.append("=" * 72)
    report.append(f"generated_at: {datetime.now().isoformat(timespec='seconds')}")
    report.append(f"total pages in flat_manifest: {total_pages}")
    report.append(f"processed this run: {processed}, skipped by freshness: {skipped}, errors: {len(errors)}")
    report.append(f"script wall time (this run): {script_wall:.2f} s")
    report.append(f"sum per-page wall_time_s (processed this run): {run_wall_sum:.2f} s")
    report.append(f"sum route_time_s (processed this run): {route_time_sum:.2f} s")
    report.append(f"sum engine_time_s (processed this run): {engine_time_sum:.2f} s")
    report.append(f"all-manifest sum wall_time_s: {total_manifest_wall:.2f} s "
                  f"(route {total_manifest_route:.2f} s, engine {total_manifest_engine:.2f} s)")
    report.append(f"engine split: {engine_split}")
    report.append("Note: per-page wall_time_s excludes engine load/warm-up (init/warm recorded under engine init).")
    report.append(f"engine init: {engine_init}")
    report.append(f"routing: tesseract spa+chi_sim psm {ROUTE_PSM}, max_side {ROUTE_MAX_SIDE}, "
                  f"CJK > {CJK_THRESHOLD:.0%} of non-space -> {ENGINE_CJK}; else {ENGINE_DEFAULT}")
    report.append("")
    report.append(f"Pages with < 10 words ({len(low_words)}):")
    for e in low_words:
        report.append(f"  - {e['page_file']} | {e['stem']} | engine={e['engine']} | words={e['words']} | "
                      f"chars={e.get('chars', 0)} | route_nonspace={e.get('route_nonspace_chars', 0)} | "
                      f"route_cjk={e.get('route_cjk_chars', 0)}")
    if not low_words:
        report.append("  (none)")
    if errors:
        report.append("")
        report.append("Page errors:")
        for err in errors:
            report.append(f"  - {err['page_file']}: {err['error']}")

    REPORT_OUT.write_text("\n".join(report) + "\n")
    print()
    print("\n".join(report))
    print(f"\nWrote manifest: {MANIFEST_OUT}")
    print(f"Wrote report:   {REPORT_OUT}")


if __name__ == "__main__":
    main()

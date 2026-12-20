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

# Manual transcriptions of three pages (read by eye) used for the manual check.
MANUAL_REFS = {
    "IMG_20260506_224611_p1": (
        "DIA a DIA diaadia.com.pa diaadiapanama @DiaaDiaPa EVOLUCIÓN TECNOLÓGICA "
        "20 SENACYT SECRETARÍA NACIONAL DE CIENCIA, TECNOLOGÍA E INNOVACIÓN LÁMINA No. 21 "
        "INTERNET Parte II http://www. FTP Tras su consolidación en la vida hogareña y laboral, "
        "cada vez son más las opciones y beneficios que ofrece el mundo cibernético. Una auténtica "
        "ventana al mundo que acorta las distancias, algo que hace tiempo resultaba inimaginable. "
        "Se estableció en 1985, aunque aún no era muy conocida. La red creció y fue necesario "
        "dividirla en dominios que identificaran, sobre el final de su dirección, los tipos de "
        "organizaciones o países que estaban conectados. Tim Berners Lee trabajó, sobre un proyecto "
        "de Ted Nelson, en un sistema de almacenamiento y recuperación de datos a través de "
        "hipervínculos. En 1990 nació el World Wide Web (www), una ventana que muestra al usuario "
        "la información que desea y se puede acceder a otra con sólo hacer un click. En 1993 llegó "
        "la primera versión del navegador Mosaic y con ello el uso de palabras claves para encontrar "
        "la información requerida. Internet comenzó a brindar nuevos servicios como el FTP para la "
        "transferencia de archivos. Un sistema muy útil que las empresas utilizan hasta el día de "
        "hoy para evitar la molestia de guardar la información en algún dispositivo o gastar dinero "
        "en envíos. Con el tiempo llegan amenazas como los hackers, que vulneran los sistemas de "
        "seguridad de algunos sitios para obtener información; los crackers, que desarrollan y "
        "propagan virus; o el reiterado \"spam\" recibido en la bandeja de correo no deseado. La "
        "búsqueda de información, el acceso remoto a otras máquinas, la transferencia de archivos, "
        "la descarga directa y los \"mails\", son apenas algunas funciones que brinda internet. El "
        "chat, las videoconferencias y la escucha \"on line\" de programas de radio, son otras de "
        "las utilidades que no requieren ningún costo adicional. 20 SENACYT SECRETARÍA NACIONAL DE "
        "CIENCIA, TECNOLOGÍA E INNOVACIÓN FERIA CIENTÍFICA DEL INGENIO 2012 Energía sostenible para "
        "todos Fecha de cierre de recepción de proyectos para participar en la Feria, 17 de julio "
        "de 2012 Para mayor información comunícate con la DIRECCIÓN DE GESTIÓN en SENACYT Tel. "
        "517-0056 ó 517-0014 ext. 1094 | Fax: 517-0068 | www.senacyt.gob.pa"
    ),
    "IMG_20260506_224522_p1": (
        "PANAFOTO COMPRA ONLINE Y RETIRA EN TIENDA COMPRAR ONLINE NUNCA FUE TAN FÁCIL 1 ENTRA A "
        "www.panafoto.com Selecciona los artículos que deseas comprar 2 COMPRA los artículos que "
        "hayas seleccionado 3 Y RETIRA tus artículos en la Sucursal que elijas PARA TU COMODIDAD, "
        "TENEMOS EN Calle 50 ESTACIONAMIENTOS GRATIS BAJO TECHO y en Centennial Mall 550 "
        "ESTACIONAMIENTOS EXTIENDE LA GARANTÍA DEL FABRICANTE por 1 ó 2 años más! Consulta con tu "
        "vendedor GARANTÍA EXTENDIDA PARA SERVIRTE VENTAS POR TELÉFONO 204-3030 RELAX! No tienes "
        "que andar corriendo HORARIOS EXTENDIDOS EN TODAS NUESTRAS SUCURSALES PARA TÚ COMODIDAD "
        "10 SUCURSALES PARA TÍ MANTENTE EN CONTACTO CON NOSOTROS CALLE 50 MULTIPLAZA EL DORADO LOS "
        "PUEBLOS ALBROOK MALL CENTENNIAL MALL METROMAL COLÓN 2000 CHIRIQUÍ, PLAZA TERRONAL LA "
        "CHORRERA, COSTA VERDE Precios sujetos a cambio sin previo aviso. No nos hacemos "
        "responsables por errores de impresión, tipográficos o de fotografías. Ofertas válidas del "
        "21 de noviembre al 6 de enero de 2015. Todas las promociones, descuentos y ofertas "
        "anunciadas en este catálogo aplican al pagar precio anunciado más I.T.B.M. y no aplican "
        "con otras promociones, descuentos u ofertas."
    ),
    "IMG_20260104_124522_p1": (
        "安徽黄山 WONDERFUL CHINA 被誉为“天下第一奇山”的黄山最奇之处莫过于奇松与怪石，这也是黄山区别于其他名山之处。 "
        "新鴻勝集團有限公司 AGENCIA NUEVO HUNG SHENG AGENCIA NUEVO HUNG SHENG, S.A. 新鸿胜代理总行 "
        "AVENIDA JOSE DOMINGO DIAZ , A LADO DE TECUN , GALERAS GRUPO NHS TEL: (507)271-5384 / "
        "271-5385 FAX: (507)271-5386 PIONEROS EN LA DISTRIBUCIÓN DE ALIMENTOS EN PANAMÁ, EN AGENCIA "
        "NUEVO HUNG SHENG IMPORTAMOS PRODUCTOS ASIÁTICOS E INTERNACIONALES,Y DISTRIBUIMOS A TODAS "
        "LAS PROVINCIAS DE PANAMÁ. CON ALIANZAS EN TODOS LOS CONTINENTES,NEGOCIAMOS LOS MEJORES "
        "PRODUCTOS PARA LOGRAR UNA ALIANZA CON NUESTROS CLIENTES Y SATISFACER A NUESTROS CONSUMIDORES "
        "E-MAIL: nhspanama@yahoo.com 07 July 2025 农历乙巳年 August 08 中国公共假期 香港公共假期 "
        "美国公共假期 澳洲公共假期 加拿大公共假期 英国公共假期 新加坡公共假期 马来西亚公共假期"
    ),
}


def _strip_accents(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _norm_chars(s: str, accent_sensitive: bool = True) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKC", s).lower()
    if not accent_sensitive:
        s = _strip_accents(s)
    return "".join(c for c in s if c.isalnum())


def _words(s: str, accent_sensitive: bool = True) -> list[str]:
    import unicodedata
    s = unicodedata.normalize("NFKC", s).lower()
    if not accent_sensitive:
        s = _strip_accents(s)
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", s)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _manual_metrics(engine_text: str, ref: str, accent_sensitive: bool) -> dict:
    from collections import Counter
    rc = _norm_chars(ref, accent_sensitive)
    rw = _words(ref, accent_sensitive)
    rwc = Counter(rw)
    tc = _norm_chars(engine_text, accent_sensitive)
    tw = _words(engine_text, accent_sensitive)
    twc = Counter(tw)
    cer = _levenshtein(tc, rc) / max(1, len(rc))
    overlap = sum((rwc & twc).values())
    rec = overlap / max(1, len(rw))
    prec = overlap / max(1, len(tw))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"cer": cer, "f1": f1, "recall": rec, "precision": prec}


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
    summary_stats = {}
    for ename, per_page in results.items():
        times = sorted(per_page[p]["time_s"] for p, _ in TARGET_PAGES)
        mean_t = sum(times) / len(times)
        med_t = times[len(times) // 2]
        words = [per_page[p]["words"] for p, _ in TARGET_PAGES]
        cjk = sum(per_page[p]["cjk"] for p, _ in TARGET_PAGES)
        summary_stats[ename] = {"mean_s": mean_t, "median_s": med_t,
                                "mean_words": sum(words) / len(words), "cjk_total": cjk}
        lines.append(f"{ename:26s} {mean_t:12.2f} {med_t:9.2f} {sum(words)/len(words):10.1f} "
                     f"{sum(words):11d} {cjk:9d}")
    lines.append("")

    # ---------------- manual check on three fully transcribed pages
    lines.append("=" * 78)
    lines.append("MANUAL CHECK — three pages transcribed fully by eye")
    lines.append("=" * 78)
    lines.append("Reference transcriptions were read by eye from the flattened PNGs:")
    for pg in MANUAL_REFS:
        lines.append(f"  - {pg}")
    lines.append("")
    lines.append("Metrics vs manual reference (lower CER is better; higher word-F1 is better):")
    lines.append("  'a-sens' keeps Spanish accents; 'a-insens' strips accents (doctr drops diacritics).")
    lines.append("  Word-F1 is bag-of-words F1 (recognition accuracy mostly independent of reading order).")
    lines.append("")
    for pg, ref in MANUAL_REFS.items():
        lines.append(f"--- {pg}")
        lines.append(f"  {'engine':24s} {'CER_a-sens':>10s} {'F1_a-sens':>9s} {'CER_a-insens':>12s} {'F1_a-insens':>11s} {'CJK_out':>7s}")
        for ename in results:
            ptext = (OUT_TEXTS / f"{ename}__{pg}.txt").read_text()
            ms = _manual_metrics(ptext, ref, True)
            mi = _manual_metrics(ptext, ref, False)
            cjk_out = count_cjk(ptext)
            lines.append(f"  {ename:24s} {ms['cer']:10.3f} {ms['f1']:9.3f} {mi['cer']:12.3f} "
                         f"{mi['f1']:11.3f} {cjk_out:7d}")
        lines.append("")
    lines.append("By-eye notes:")
    lines.append("  * 224611_p1 (Spanish body text, DIAaDIA INTERNET/FTP):")
    lines.append("    - doctr_crnn/parseq: clean paragraph order and near-complete body; almost every")
    lines.append("      word correct, but ALL Spanish accents are stripped (EVOLUCION, ingenieria,")
    lines.append("      informacion, direccion, pais, nacio...) and footer/logo small print is partly garbled.")
    lines.append("    - easyocr_es_en: keeps accents and gets most body words, but splits words/columns")
    lines.append("      across lines ('identifica - ran', '0 paises', 'Ios', 'benelicios', 'Fería') and")
    lines.append("      its header/footer ordering is messy.")
    lines.append("    - tesseract_spa: preserves accents well in the main paragraph, but the logo/header/")
    lines.append("      footer graphics are badly garbled/missing and several body words are corrupted")
    lines.append("      ('Momacin', 'desarrolln', 'Uisqueda', 'bIinda Memet', 'chal', 'reguieren').")
    lines.append("    Closest by eye: doctr_parseq / doctr_crnn (best reading order + word accuracy),")
    lines.append("    with EasyOCR second if accents matter; tesseract third.")
    lines.append("  * 224522_p1 (PANAFOTO flyer, photo-heavy Spanish ad):")
    lines.append("    - tesseract_spa: collapses on the graphic layout (CER ~0.56; most ad text lost or")
    lines.append("      turned to noise) — unusable on flyers.")
    lines.append("    - doctr_parseq: best word-F1 (0.94 accent-insens) and reasonably clean order through")
    lines.append("      the ad blocks; still missing accents and reads 'TELÉFONO' etc correctly.")
    lines.append("    - easyocr_es_en: close in word coverage (F1 0.91 accent-insens, accents kept) but")
    lines.append("      reading order is jumbled across columns and it misreads 'Precios...' section order.")
    lines.append("    Closest by eye: doctr_parseq, then EasyOCR; tesseract last.")
    lines.append("  * 124522_p1 (Chinese-Spanish calendar/company page):")
    lines.append("    - No engine is adequate for the mixed Chinese+Spanish page as a single pass.")
    lines.append("    - tesseract_spa_chi_sim is the only main engine that emits Chinese characters (27/115")
    lines.append("      reference CJK chars; ~23% recall) and it garbles/interleaves the Spanish address")
    lines.append("      columns; tesseract_spa gets 0 CJK.")
    lines.append("    - easyocr_es_en reads the Spanish company text and most calendar numerals/dates")
    lines.append("      better than tesseract, but misses ALL Chinese (0 CJK) and has messy column order.")
    lines.append("    - doctr_crnn/parseq get some Spanish blocks but miss all Chinese and have poor")
    lines.append("      layout on this dense calendar page (CER > 1.0 due to extra/duplicated blocks).")
    lines.append("    Closest for Chinese: tesseract_spa_chi_sim (weak); closest for Spanish on this page:")
    lines.append("    easyocr_es_en. A supplementary one-off EasyOCR run with ['ch_sim','en'] on this page")
    lines.append("    read the Chinese sentence almost fully (173 CJK chars, 3.58 s) and calendar labels, but")
    lines.append("    stripped Spanish accents and jumbled columns — see")
    lines.append("    work/ocr_pilot_texts/supp_easyocr_ch_sim_en__IMG_20260104_124522_p1.txt.")
    lines.append("")

    # ---------------- verdict table
    verdicts = {
        "tesseract_spa": "Fast-ish CPU baseline; keeps Spanish accents on clean body text but collapses on graphics/flyers (224522 CER .56) and no Chinese. Weakest overall.",
        "tesseract_spa_chi_sim": "Only main engine emitting Chinese (27/115 CJK on 124522, ~23%) but ~1 s/page slower and garbles mixed Spanish/Chinese columns; route only Chinese-containing pages.",
        "easyocr_es_en": "Strong Spanish word coverage + accents (best word recall on flyer among non-doctr), but slowest (3.13 s/page), splits words/order and 0 Chinese.",
        "doctr_crnn_vgg16_bn": "Fastest (0.50 s/page), cleanest reading order; best/close-best body+flyer accuracy (accent-insens F1 .90/.92; CER .16/.31), but strips ALL Spanish accents and 0 Chinese.",
        "doctr_parseq": "Best manual-check accuracy (accent-insens F1 .91/.94; CER .16/.30) and clean order at 1.04 s/page; same drawbacks: accent loss and 0 Chinese.",
    }
    lines.append("=" * 78)
    lines.append("ENGINE VERDICT TABLE (mean over 10 pages)")
    lines.append("=" * 78)
    lines.append(f"{'engine':26s} {'mean_time/page':>14s} {'mean_words':>10s}  verdict")
    for ename, st in summary_stats.items():
        lines.append(f"{ename:26s} {st['mean_s']:14.2f} {st['mean_words']:10.1f}  {verdicts.get(ename, '')}")
    lines.append("")
    lines.append("RECOMMENDATION")
    lines.append("=" * 78)
    lines.append("1) Primary Spanish print engine: mindee/doctr on GPU.")
    lines.append("   - Use doctr_crnn_vgg16_bn (0.50 s/page) for throughput, or doctr_parseq")
    lines.append("     (1.04 s/page) when accuracy is the priority; PARSeq was the most accurate on the")
    lines.append("     three manually transcribed pages (accent-insensitive word-F1 0.91-0.94, lowest CER).")
    lines.append("   - Reasons: fastest by 4-6x over EasyOCR/tesseract on this GPU, cleanest paragraph/line")
    lines.append("     order, and highest word accuracy on both the text-heavy DIAaDIA page and the PANAFOTO")
    lines.append("     flyer; GPU works out of the box (moved det/rec models to cuda; 1.9s first warm-up).")
    lines.append("   - Required fix before production: doctr drops Spanish diacritics systematically")
    lines.append("     (EVOLUCION/ingenieria/informacion...). Add a Spanish accent/orthography restoration")
    lines.append("     pass (lexicon + language-model / rule-based) or fine-tune the recognition head.")
    lines.append("2) Keep EasyOCR (es+en) as a secondary/fallback Spanish engine only if accents must")
    lines.append("   be preserved without a restoration pass; it is ~6x slower, fragments words and")
    lines.append("   misorders columns/headers, which hurts raw transcription quality.")
    lines.append("3) Tesseract: use spa only where plain single-column text without graphics is known")
    lines.append("   (it preserves accents) — do not use as default on ad/flyer/catalog pages.")
    lines.append("   Use spa+chi_sim only as a Chinese fallback; its ~23% CJK recall and interleaved")
    lines.append("   Spanish make it inadequate for mixed Chinese-Spanish pages.")
    lines.append("4) For the Chinese-Spanish subset, route by language/script: EasyOCR ['ch_sim','en']")
    lines.append("   already reads the Chinese sentence/calendar almost fully (173 CJK chars, 3.6 s) but")
    lines.append("   drops Spanish accents; combine it with a Spanish pass on the classical Spanish blocks,")
    lines.append("   or evaluate PaddleOCR PP-OCR (not installed here) for a single mixed Chinese+Latin pass.")
    lines.append("")
    lines.append("=" * 78)
    lines.append("MANUAL REFERENCE TRANSCRIPTIONS (appendix)")
    lines.append("=" * 78)
    import textwrap
    for pg, ref in MANUAL_REFS.items():
        lines.append(f"--- {pg}")
        lines.extend("  " + x for x in textwrap.wrap(ref, 100))
        lines.append("")

    OUT_TXT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_TXT}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

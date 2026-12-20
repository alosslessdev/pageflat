# pageflat

Turn photographs of printed pages — catalogs, newspapers, posters, manuals, calendars — into flat,
scanner-like images, then into OCR text and one PDF per document.

```
photo  ──▶  VLM-annotated paper boundary (closed loop + gutter pivot)
       ──▶  Coons-patch dewarp to the rectangle, mask outside the loop
       ──▶  split spreads at the gutter apex  ──▶  flat page (PNG, native resolution)
       ──▶  per-page VLM quality assurance  ──▶  OCR (doctr PARSeq / EasyOCR for CJK)
       ──▶  grouping by session + printed page evidence  ──▶  one PDF per document
```

## The deliverable pipeline (`scripts/session/`)

| stage | script | what it does |
|---|---|---|
| annotate | `docs/ANNOTATION.md` is the contract; VLM agents produce `loop_<STEM>.json` | a closed loop of 20–30 points on the outer paper edge of the top-most complete page(s), corners in readable order, plus an explicit gutter pivot for flat spreads |
| dewarp | `loop_warp.py` | Coons patch (the Laplace solution for four-sided boundary data) stretches the loop to the rectangle; everything outside the loop is filled with the nearest inside pixel so the bicubic kernel cannot bleed the stack into the edge |
| split | `loop_warp.py` | a pivot drives the split only from the gutter apex (top/bottom edge, mid-width); otherwise the stored fold does — a side-edge crease notch is a surface deformation, not a split line |
| deliver | `assemble_pages.py` | copies sheets/halves to `flat_pages/` with a manifest |
| QA | VLM agents, nine batches | per-page inspection at full view and 1:1; 50 fixes across the corpus (mis-marked spreads, background strips, copy slivers, sliced print) |
| measure | `line_straightness.py` | probe-free wobble of printed lines in the output: median 2.68 px on 3000 px sheets |
| OCR | `ocr_stage.py` | doctr PARSeq primary; EasyOCR `ch_sim+en` routed for Chinese-Spanish pages by a recorded CJK-ratio test; tesseract spa fallback |
| group | `documents.json` | shoot session first, printed page evidence second, LLM judgement on OCR text third |
| publish | `make_pdfs.py` | one PDF per document at native resolution (img2pdf; `--lossless` for unchanged PNGs) |

Measured on the 100-photo benchmark corpus (151 pages): text-line wobble median 2.68 px with every worst case
a photo-merge artifact of the probe; OCR 151/151 pages, zero errors, 6.75 min on one GPU; 11 documents assembled.
Against the automatic baseline the annotation route ties on singles (−0.5 % characters at equal resolution),
leads the lattice route on spreads (+1.3 %), and trails the baseline's raw character count on spreads (−5.5 %)
where part of the baseline's count is neighbouring-copy text inside its frame — while the baseline cuts 35 pages
and leaves spreads unsplit. See `docs/RESULTS.md` for every number, including the rejected approaches.

## The automatic baseline (`pageflat/`)

The learned route remains in the package: U2NETP page mask → quadrilateral → edge-snapped perspective
correction → DocTr GeoTr or UVDoc dewarping → illumination flattening → spine split. It is fast and needs no
annotation, and it is what the numbers above compare against. Its measured defects (cut pages on piles,
unsplit spreads, over-fitted flow on pages unlike its training set) are why the deliverable uses annotated
boundaries. `scripts/session/final_eval.py` and `singles_eval.py` score any route against it at equal OCR
resolution.

## Layout

- `pageflat/` — the package: edges (Coons/TPS warps), pipeline (baseline stages, OCR helpers), score, nested
  zoom renders, tiles, gutter tools.
- `scripts/session/` — the deliverable pipeline and every measurement script; each carries its result and its
  caveats in the docstring or in `docs/RESULTS.md`.
- `docs/` — `ANNOTATION.md` (the operative annotation contract), `RESULTS.md` (every number and dead end),
  `RECTIFIERS.md`, `STATE.md`.
- `tests/` — the package's static checks.

## Running the checks

```
TMPDIR=<a directory with room> python -m pytest -q
```

OCR and warp stages write temporary images; point TMPDIR at a filesystem with free space or they fail
silently.

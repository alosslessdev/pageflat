{
  "deliverable": "/home/asdf/Downloads/result.json (47 entries; copy at /tmp/result.json)",
  "sample": "47 v3 PNGs frozen when the dir held ~55 files (batch has since reached 308): all 9 sampled split pairs (18 halves) + 29 singles spanning 2025-08..2026-07, incl. every hash-suffix duplicate pair",
  "methods": {
    "upright": "Tesseract OSD (psm 0) + 4-rotation OCR scoring (psm 6, word-conf weighted) + per-file visual check of 780-880px contact sheets; source photos inspected for reference orientation and split correctness",
    "background_pct": "visual estimate backed by Lab page-region segmentation (largest component within 25 dE of the modal page colour, holes filled); the raw 'saturation>60 outside page' rule was reported/kept as a cross-check but under-reports grey cloth/table",
    "baseline_spread_px": "p95-p5 of refine._line_offset_samples residual offsets (per-line slope removed), rescaled to full-resolution pixels; null when <40 line samples",
    "spread_unsplit": "gutter in the central 28-72% column band of the line mask + two separated column clusters of long-line boxes, then visually confirmed",
    "blank": "quality.ink_fraction < 0.0015, or <0.004 with <2 rules, then visually confirmed"
  },
  "totals": {
    "upright_yes": 31,
    "upright_no": 10,
    "upright_unknown": 6,
    "background_ge_10pct": 14,
    "baseline_spread_ge_35px": 9,
    "baseline_spread_ge_25px": 18,
    "spread_unsplit": 1,
    "blank_or_unusable": 6,
    "oversplit_outputs": 16,
    "content_clipped_outputs": 16,
    "hashed_duplicate_files_in_v3": 14
  },
  "key_findings": [
    "spine.split_spread over-fires: 8 single-page sources were cut into p1/p2 (chart sheet, notebook page, loose notes, small cards, torn scrap); ink at the cut border is 0.11-0.38 where content is chopped",
    "the only genuine two-page spread in the sample (IMG_20251214_115751) was left unsplit and its rightmost column is cut",
    "orientation: 2 outputs upside down (one from an upright source photo), 8 sideways; OSD 'Rotate:' was wrong for every sampled result below ~4 confidence and detect_rotation silently returns 0 when OSD says 'Too few characters', which is why handwriting pages keep their rotation",
    "strictly increasing: crops that land inside the page produce mid-word clipping (16 outputs) including a 3508x1525 band and a half-width strip",
    "straighten() leaves curved handwriting/ruling uncorrected (up to 64px p95-p5 baseline spread)",
    "6 outputs unusable: blank pink card white-balanced to solid cyan, blown-out white page, and 3 non-page photos (blue gradient, striped fabric, night scene) accepted because fabric creases satisfy looks_like_page()",
    "14 hash-suffixed duplicates exist for re-processed chunks and the duplicate crops differ -> non-deterministic output"
  ],
  "limitations": [
    "background_pct is a judged estimate anchored on segmentation; shadow/curl at a page edge counts as background, coloured page fill is reported separately as 'fill not neutralised'",
    "upright was judged on the *output* (is text readable without rotating); a few sources were themselves written sideways, which the defect_note states explicitly",
    "sample predates the last ~250 files of the still-running batch"
  ]
}
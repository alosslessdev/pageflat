# Reusable discoveries (subagent harvest)

Everything here was found by a subagent during annotation/repair/acceptance work,
measured, and codified somewhere in this repo. This index exists so the knowledge
survives without re-deriving it. Attribution is the agent that first produced the
evidence.

## Geometry techniques

| discovery | agent | codified in |
|---|---|---|
| Traced interior curve recipe: an intermediate constraint must be a *traced body line* with `lambda=1e-3`, aniso ~1.09. Boundary-projected stations distort print. Closes the interior-bulge class (225048 5.16→2.00 px, 124612 15.9→1.31 px body lines). | StrB, transferred by StrA | `loop_warp.py:soft_loop_warp`; contract "interior curves" |
| Boundary-replication rule: `coons_grid` clamps the last ~16 output rows/cols to the boundary curve, so a loop 1–3 px outside the paper prints a 12–16 px background band. Place every side 5–8 px *into* the paper. | AccA | contract "placement"; RESULTS.md border wave |
| A vertex where the real edge curves is a defect: insert 2–3 points along the curve (224412: 30→32 points, kink gone). | user → AccB2 | contract "curves" |
| Per-half sag matching (developable surface): readable-top and readable-bottom sag profiles of the same half-page match to 0.0002–0.0008 of sheet height on curled pages; predicts hidden stretches under blown-out white within 2 px of independent extrapolation; localizes double pivots per half. Whole-width matching does NOT discriminate (perspective + fold). | StrB validated; user's Ishikawa idea | `developable_fix.py --check/--predict` |
| Margin-norm evidence beats extrapolation: each page has a measurable margin-width norm (0.006–0.02 frac); extrapolated edges beyond it sit on stack/bag curves. LAB b/sat separates page margin band from cream under-copies. | AccA2 | contract "hidden margins" |
| Under-copy fans masquerade as the page's own print (224716's yellow tab was a fan, not the poster banner); deep pulls (135–370 px) are correct when content checks pass (225350, 224602 verified by eye). | FixB3 | RESULTS.md fix wave |

## Measurement & verification methods

- **Probe-artifact classification** (StrB): garland bands, display lettering and merged
  photo blocks read as >5 px "wobble" while genuine text on the same sheet is 1.2–3.0 px.
  Judge text-like components only. Used to close 225624, 124541, 224637-class sheets.
- **Two-sided edge classifier** (StrB): defect vs acceptable inside-margin vs irreducible
  invisible-edge, validated against known loops (pre-fix bag pivot → defect; StrA margin
  points → inside-margin). Final audit: 3 irreducible points of 100 stems.
  `check_loop_edges.py`.
- **Border audit by crops + judgement** (AccD2): per-border crop, classify
  background / replicated band / full-bleed print. Negative result recorded: a hue-only
  classifier flags 91/101 sheets because the corpus's own print is yellow (wood signature).
- **Exception protocol** (FixB1): full-bleed print at an edge → never pull; document with
  RGB evidence. Six closures stand on it (e.g. 224418 green/red header borders).
- **Second-opinion yield is measurable**: 1-in-10 and 5-in-9 trims had sliced print;
  overpull audit found none extra. Keep the layer.
- **Interior-only straightness probe** as adjudicator: when full-sheet wobble disagrees
  before/after a fix, probe inside the decorative bands (225624: 0.52 → 0.48 px interior,
  "regression" was probe component churn).
- **Residual-warp-driven edge correction**: the wobble profile localizes which boundary
  segment is misplaced; adjust outward onto paper, never crop; re-warp; repeat.
  (user's iteration strategy, proven by the acceptance wave)

## Corpus semantics (what a "page" is here)

- **Top-most complete page wins on overlapping stacks** (T1): December spreads are
  singles; the sheet beneath is background.
- **Partition comes from the annotator's `pages` field, never from the automatic route's
  output** (T2): quad-derived "singles" contained three unsplit spreads (224416/18/27).
- **A spread without a pivot must not be split at the default 0.50** (QA wave: 49 fixes,
  the dominant failure class).
- **Printed sidebars with page tabs are content** (user + FixEdges2); **gold footer strips
  are not always margin** (AccA: the loop sat outside them, on the underlying sheet).

## Agent-engineering rules (earned by deaths)

- **Write-early**: pass-0 batch claim + mirror write per stem — after T6/T1/T3 died at
  ~1M context with zero writes.
- **Model overrides need an effort the fallback accepts** (`:high`), else the chain dies
  on "effort low not supported".
- **Never blanket `git add -A` in a shared tree**: it committed AccB's 37 MB scratch dir
  and StrA's loop_warp rewrite (which had deleted `soft_loop_warp`). Use selective commit;
  `work/` is gitignored since `f8e7dea`.
- **llama-server vision: one slot** — 4 slots corrupted state (HTTP 500).
- **Context-lean discipline**: view renders, don't re-read them; agents die at ~1M context
  otherwise.

## Model / tooling facts for future runs

- **MiniMax M3.1 matches verified loops**: 0.28–0.80 % mean boundary deviation over four
  pages including the hard 225606 spread; ~1.5 h/page, quota-bound (M3 pilot).
- **Local Qwen4-35B-A3B is unusable for annotation**: 4-bit decodes ~1.2 tok/s (BF16 0.7,
  Q8 1.2 prompt-bound); Unsloth flags (`--fit`, `--moe-cache-mib`,
  `-ot per_layer_token_embd=CPU`, `--lazy-mode`) work on 6 GB VRAM but don't fix
  throughput. Numbers in `work/qwen4_bench.md`.
- **OCR routing table** (T11): doctr PARSeq primary (es), CRNN for throughput,
  EasyOCR ch_sim+en for CJK pages, tesseract only plain single-column; `--psm 3` returns
  0 words on photo-heavy spreads (psm 11 fallback in `ocr_text`).
- **Qwen3.5-4B vision as page gatekeeper** works (yes/no per photo) but needs
  `--min-tokens`/image-token floor and a single slot.

## Standing negative results (do not retry)

- Mechanical gutter/pivot detectors failed three times (white-band, notch heuristic, hue):
  the judgement stays with the VLM.
- Automatic (SAM/quad) route as corpus pipeline: 35/127 pages cut, spreads unsplit — it is
  a comparison arm and fallback only.
- Whole-width developable matching as a gate: does not discriminate good from bad loops.
- Word-count comparison between differently sized renders: noise floor 0.69–0.86 recall.

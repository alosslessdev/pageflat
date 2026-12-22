# pageflat — working state

Last updated: after the adaptive-density round and the three-failure diagnosis. Repo
`/home/asdf/pagedewarp/repo`, remote `github.com/alosslessdev/pageflat`, branch `master`, last push `573f5f1`.
Always `gh auth switch --user alosslessdev` before pushing.

## The pipeline

Photographs of printed spreads (one sheet, two pages, a fold between them) in
`/home/asdf/pagedewarp/work/pages100/` (100 sources). Task: rectify, crop, split into two page images.

Subsystem: `pageflat/edges.py`
- `tps_from_grid(img, grid_pts, rows, cols, max_side, pad, aspect, inset, dst_cols, dst_rows)` — the main
  warp. `grid_pts` in source pixels or fractions; maps the lattice to a uniform destination.
- `inset` (default 0.02) scales the lattice about its centroid = crops that fraction per side.
- `dst_cols` / `dst_rows` — explicit destination fractions. Needed whenever knot spacing is non-uniform.
- `aspect` — forces output width/height while preserving the diagonal. **This is the hook for "stretch to the
  predicted page shape" and is the current experiment.**
- `fold_columns(fold)` — destination columns 0, f/2, f, (1+f)/2, 1 that keep the crease at its true fraction.
- `dst_fracs_from_ring(grid, rows, cols)` — destination fractions from arc length along the ring; makes
  non-uniform knot spacing free without distortion.
- `lattice_with_fold(frac16, fold, size)` — expand 4x4 to 4x5 with column 3 on the crease.
- `split_spread(sheet, at)` — cut the rectified sheet into its two pages at the gutter.
- `find_gutter(sheet)` — brightness-based fold locator. **Superseded, keep opt-in only**: it cut 4.5% into a
  page and severed a headline on 122528. Splitting at 0.5 / the annotator's fold is correct.
- `coons_grid` / `dewarp_by_edges` — dense boundary polylines (well-posed boundary-only warp).
- `catmull_rom` / `smooth_ring_curves` — C1 spline through annotated points.
- `_tps_eval` is **chunked** (64 MB budget); 81 points at max_side 3600 was 10 GB and got killed, now 1.65 GB
  and bit-identical.

CLI: `python -m pageflat.lattice IMG OUTDIR --lattice json [--fold f] [--split-at f] [--detect-fold]`.
`pageflat/lattice.py::grid_shape` knows 16=4x4, 20=4x5, 45=5x9, 81=9x9, 117=9x13.

Lattice data (work/, not in repo):
- `lat45_verified.json` — 26 spreads x 20 points (4x5), VLM-verified. **The reliable baseline.**
- `lat81_final.json` — 26 spreads x 81 points (9x9 adaptive), merged from r0/r1/b0..b4.
- `gutter_all.json` — 26 annotated folds, median 1.1 % off centre, max 3.7 %.
- `quad_aspect.json` — 100 page aspects from the mask quad, median 0.733. Predicted sheet = 2x that.

QA tools (work/): `edge_gradient.py` (frame-on-edge gradient medians per side; ~3 s/page),
`edge_strips.py` (zoomed per-side strips), `measure_leak.py` (model-seeded background leak),
`qa_lattice.py` (aspect + orientation), `qa_distortion.py` (Jacobian anisotropy), `adaptive_eval.py`,
`fair_eval.py` (fixed source scale), `compare_pages.py`, `final_compare.py`.

## KEY BUG FIXED (do not regress)

`tps_from_grid` sized the output as median knot spacing x gaps, which is the page's extent only for evenly
spaced knots. Adaptive knots are not: 225025 rendered 3.08:1 against a true 1.5:1. Size now comes from the total
length along each edge. Test: `tests/test_geom.py::test_tps_from_grid_output_shape_comes_from_edge_extent_not_knot_density`.
Two lattices of the same page must agree on aspect (122504 1.14/1.14, 225101 1.17/1.17, 225300 1.31/1.32).
Totals moved: 4x5 44453 -> 45504, adaptive 40400 -> 42154. All numbers below predate the fix.

## Key numbers (all at inset=0, flush framing, "nothing cropped")

| comparison | result |
|---|---|
| 4x5 ring vs mask quad, 26 spreads | 44 453 vs 44 486 — **parity** |
| adaptive 9x9 vs 4x5, 26 spreads, fixed scale | 39 853 vs 45 873 — **worse, 9x9 wins 8 of 26** |
| adaptive 9x9 vs 4x5, 8 refined pages, fixed scale | 14 056 vs 13 634 — **+3.1 %** |
| mask quad on those 8 pages | 12 718 — so adaptive was +4.9 % there |

## Corrections already made (do not re-litigate)

1. The 4x5's "+9.1 % over the quad" was the **2 % inset crop**, not rectification. At flush framing it is parity.
2. `max_side` cap **biases text toward cropping**: at fixed cap a tighter ring upscales the page and OCR gains.
   Same lattices: 13 343 capped vs 13 634 fixed scale. It flipped R0 (+684 → −17) and R1 (−295 → +439).
   **Always compare at fixed source scale.**
3. The lattices are **homographies** (median residual 0.078 % of the page diagonal) on single pages — parity
   there is structural, not accidental.
4. The 2 % inset survives verified rings (22 029 vs 20 405 on 14 pages), but see (1): it is a crop.
5. Boundary-only TPS **swirls the interior** (699 → 340 chars on 224210); that is what Coons is for. No folds.
6. **No lattice self-intersects** — 0 inverted cells in all 26. Degenerate-cell counts are useless (fire on 18
   of 26). The real defect is **shear**, caught by Jacobian anisotropy.

## The adaptive shortfall is six bad lattices

Fixed scale, 26 spreads: 9x9 loses 6 020 chars to the 4x5, and **5 641 of that is six pages**:

| page | 4x5 | 9x9 | delta | defect |
|---|---|---|---|---|
| 225038 | 3 284 | 272 | −3 012 | shear: anisotropy p95 25x, area 64x |
| 225029 | 3 036 | 2 218 | −818 | anisotropy 4.7 |
| 225025 | 1 387 | 617 | −770 | rows bunched, fold column diagonal → aspect 1.95x |
| 225311 | 1 937 | 1 392 | −545 | aspect 1.26x |
| 225252 | 1 351 | 1 091 | −260 | anisotropy 2.1 |
| 202806 | 1 279 | 1 043 | −236 | anisotropy 3.6 |

Root cause: the agents' acceptance metric was the **frame-edge gradient**, which samples only the border. A page
can be upside down, squashed or sheared and still score a perfect frame. Three mechanical gates fix it:
aspect vs the 4x5 ring, Jacobian anisotropy/area, and orientation by OCR vs its 180° turn (**only reliable at
full resolution** — at 1600 px it false-positived on two pages that actually won).

Failure illustrations: `/home/asdf/Downloads/cmp_225025.png`, `cmp_225318.png`, `cmp_225038.png`,
`cmp_225358.png`, and grids `grid_225025.png`, `grid_225318.png`, `grid_225038.png`.

## DECIDED

- **4x5 (boundary + fold) ships.** Adaptive 9x9 tied the quad and lost to the 4x5 (12/14, net -461, median
  delta 84 chars = noise). 81 points add no information, only freedom to wander.
- **Minimal sufficient annotation: 4 edge curves + 1 fold curve.** Boundary-only Coons scores 43980 against 45504
  for boundary+fold, so the fold is the only useful interior constraint (a curvature discontinuity a smooth
  extension cannot infer).
- **Output size = the ring's edge extent**, never median knot spacing (that bug rendered 225025 at 3.08:1 for a
  true 1.5:1). Test pins it.
- **Orientation: all 26 upright** (VLM, two independent passes). OCR counts cannot detect 180 degrees.

## CURL WORK (done for one page, in flight for others)

225038: 5 rows x 17 cols, 17 points on the curled edge, Coons interior -> probe deviation 20.9 px -> **3.4 px**,
gate PASS, text unchanged (-30). Technique that made it possible: where colour cannot separate poster from the
stack (same yellow), trace the **shadow the lifted edge casts on the copy below**; refine the 17 heights by
Gauss-Newton until the printed band edge straightens.

In flight: S0 (225048, 225112, 225358, 202806) and S1 (225025, 225318, 225556, 225606) applying the same method.

### Tools fixed during this
- `probe_straightness.py` evaluated the dst->source TPS at *source* points (a straight line scored 138 px). Now
  solves the preimage by Newton. All earlier straightness numbers are void.
- `gate.py` crashed on any shape but 9x9; now derives the shape (4x4/4x5/5x17/9x9) and splits at cf[cols//2].

## STATE SNAPSHOT 2026-12-20d (ROUND CLOSED)

Final post-QA numbers recorded in docs/RESULTS.md "Closing numbers": spreads loop 51958 (+2.4 % over 4x5,
-4.5 % over quad), matched singles -1.7 % (parity), wobble gate met at 2.68 px median, OCR 151/151 zero errors,
11 PDFs at native resolution in work/pdfs with work/pdf_manifest.json, grouping in work/documents.json +
documents_report.md (11 documents, every page exactly once, duplicates recorded).

Pipeline published: README rewritten (b01059f), all stages in scripts/session/, every measurement and dead end
in docs/RESULTS.md, contract in docs/ANNOTATION.md. Repo pushed through c1ad935+.

Open threads if work resumes: (1) accent/orthography restoration for doctr text belongs to an LLM flow stage
not yet built; (2) the ~7000-page corpus beyond the 100-photo benchmark has not been run through this pipeline
(the user's wider goal); (3) interior surface deformation (the 225048/225606 class) remains the open algorithmic
frontier - boundary-only warps cannot reach it; (4) four pages return no judgeable text line to
line_straightness (photo-only pages), which is a probe limit.

## STATE SNAPSHOT 2026-12-20c (gate met, OCR stage running, final rescore pending)

**Standing gate MET (651461d):** line_straightness over all 151 flat pages: median-of-medians 2.68 px on 3000 px
sheets; 111/147 measurable under 5 px; all ten worst are photo/graphic merge artifacts (genuine text lines on
those pages 0.6-2.9 px); no residual warp curvature or boundary defect among them.

**QA wave:** 50 fixes across nine batches + second opinions + sweep (table in docs/RESULTS.md). In flight at
snapshot: T13 (batch 7), T12 (batch-4 cross-check of sliced print), T11 (ocr_stage.py full 151-page run).

**OCR stage (ef5bbfe pilot):** doctr PARSeq primary (F1 .94 accent-insensitive, 1.0 s/page GPU), EasyOCR ch_sim+en
routed for CJK pages by a recorded tesseract spa+chi_sim >5 % CJK test, tesseract spa fallback; accents deferred
to the LLM flow stage. ocr_stage.py writes work/ocr_text/<STEM>_p<N>.txt + work/ocr_manifest.json, idempotent.

**After the three agents land:** final post-QA rescore of 27 spreads (final_eval.py, no args, 3000 px) and 73
singles (singles_eval.py), refresh assemble_pages.py, commit+push, then the flow/grouping stage (LLM page order,
one PDF per document) remains as the pipeline's last stage.

## STATE SNAPSHOT 2026-12-20b (QA wave, mirror incident, rescore running)

**Mirror precedence incident and fix (b738934):** final_eval was reading stale-round mirrors - V0/V1 wrote pivots
only to batch files, so 20 of 27 spreads split at blind 0.5000. Mirrors rebuilt from the NEWEST batch entry per
stem (a first sync that preferred "batch has pivot" over recency pulled stale spread pivots into verified singles
and was replaced). Never run bulk mirror writes while QA agents edit (one QA agent caught a brief revert and
re-applied; verified consistent afterwards).

**3000 px totals so far:** spreads (pivots stale, pre-rescore): loop 50624, 4x5 50740, quad 54426. Rescore of the
21 corrected spreads running as python3-14 (subset file work/final_eval_subset.txt when done; merge into the
table then). Singles at 3000 px, ~55 scored: loop -3.7 % overall, 19 wins of 48; part of the quad edge is
neighbouring-copy contamination (8fa868c: 60-86 quad-only words from stack copies on 224637/224619).

**QA wave (per-page VLM evaluation, the user's standing request):** batches 1-5 done: 49 pass, 12 fixed (7 of them
the systematic class: flat spreads mis-marked pages 1 splitting blind at 0.50; plus black-bg slivers, corner
notches, table-shadow bands, yellow slivers, all with quantitative before/after). Batches 6-9 in flight (T7, T4,
T11, T12, T8, T9) covering every remaining finished stem; T9 also re-verifies T8's refinements. After T10's
repairs land, one last mini-batch for 224210/224351/225025/225029.

**Deliverable:** work/flat_pages now holds 100 stems / 149 pages with work/flat_manifest.json; refresh with
scripts/session/assemble_pages.py after QA fixes (copy-only; --warp-stale re-warps).

**Dead-weight deleted:** the white-band gutter detector (third mechanical gutter attempt; its own positive case
is a shadowed crease at grey ~170). Loop arc aspect verified correct (0.772 = letter paper) against the quad's
stretched 0.855.

Agent deaths at 1M ctx: T1, T3, T2, T5 (all respawned; mirrors made write-early by contract cb411df). T10 still
repairing 224210/224351/225025/225029 (two traced and verified).

## STATE SNAPSHOT 2026-12-20 (corpus fully assigned, assembly step live)

**The whole 100-page corpus is assigned or annotated.** Queue work/singles_rest.json is empty; in flight at the
snapshot: T4 (224741 done, 225042 spread, 225057), T5 (225125 mirrored, 225234/225242), T7 (225339/46/50 +
225734), T8 (verifying T1's mid-pass 224729/31/35), T9 (225624/32/49), T10 (repairing the four stale skipped
loops 224210/224351/225025/225029 whose pivots resolved to the frame edge), T2 on QA batch 1 (twelve finished
sheets, fix-what-fails), T3 dead at 1M ctx after writing nothing of its tail slice (T9 respawned it).

**assemble_pages.py is the deliverable step** (scripts/session/): copies each stem's rectified sheet (pages 1) or
split halves (pages 2) from loop_out into work/flat_pages with work/flat_manifest.json (pages, order, pivot,
files). First run: 96 stems, 118 flat pages; incomplete = the four stale stems (T10) plus T9's in-progress 225624.
Re-warp with --warp-stale when mirrors are newer than outputs.

**line_straightness.py** (771f5c2): probe-free wobble gate on rectified sheets; loop sheets 2-8 px median on
3000 px, quad straighter on 6 of 8 - residual is interior surface deformation, the open frontier (225048 lesson).
Cross-arm deltas carry a comparability caveat (different component sets per arm).

Contract now requires writing the per-stem mirror as each pass verifies (cb411df) - two agents died at 1M ctx
with traced pages and nothing on disk.

## STATE SNAPSHOT 2026-12-19g (singles partials, CJK stems)

Singles at 3000 px, first eight scored: loop wins 4 (124421 +29, 124541 +11, 124615 +200, 202334 +56), loses 4
(124434 -31, 124452 -80, 124612 -153, 124522 -434). 124522 inspected: a Chinese-Spanish calendar poster, sheet
upright/complete/paper-only; the deficit is language coverage (ocr_lang is spa, the Chinese half is invisible to
it) plus render sharpness on the Spanish blocks - not a warp failure. Decision: the benchmark stays spa for
cross-wave consistency; chi_sim joins at the OCR stage, where the corpus needs it anyway (this calendar and the
Chinese-in-Panama book).

T6 died at 1M ctx mid-slice leaving nothing; T7 respawned on 224637/224643/224646 with a context-leaniness clause
added to the contract. T3b came back as three correct spreads with pivots. Queue: 25 unassigned.

## STATE SNAPSHOT 2026-12-19f (pivot drops, detector rejected)

Agents keep writing spreads with pivot null (T5: 224218/224356, T6: 224517); both were sent back to add the
gutter apex and pages 2. A mechanical detector (notch points at matching u on top and bottom edges of pages:1
loops) was tried as a gate: it flagged 1 stem (233715) which is a FALSE POSITIVE - a single physical worksheet
folded in four, correctly one landscape sheet on a flatbed - and missed all three real spreads. Rejected as a
gate, third rejection of mechanical gutter detection on this task; correction stays with report review. Rule of
thumb now in the reassignment messages: fold notches/V on top+bottom edge = spread with pivot; seam with one page
ON the other = single top page; one physical sheet however folded = single.

## STATE SNAPSHOT 2026-12-19e (singles benchmark semantics)

The singles loop-vs-quad char comparison mixes page sets on overlapping spreads: T1 traced only the TOP page
(where one page lies on the other at the seam, per contract) while the quad reference for those stems is an
UNSPLIT spread render carrying both pages' text (122443: 444 vs 1287 is one page against two, not a warp failure).
On true singles the loop wins (124421: 774 vs 745 at 3000 px). Rule already on the books applies: never compare
different page sets. The per-stem lines in singles_eval_out.txt stay valid; the matched-set TOTAL is computed
offline from the annotator's `pages` field against the quad arm's file count (1 file = unsplit, 2 = split).
T5 was sent back to add gutter pivots to 224218/224356 (spreads written as pages 1); T2 found 224416/18/27 to be
spreads the quad never split. Deliverable semantics: overlapping spread -> top-most complete page; flat spread ->
whole spread with pivot; single -> single.

## STATE SNAPSHOT 2026-12-19d (OCR resolution fix, spread contamination)

**The 1600 px OCR default was scoring the metric, not the pages (dfc6029).** On 124421 the loop sheet reads 239
chars at max_side 1600 vs the quad's 654, and 774 vs 745 at 3000: Coons-resampled small print falls below
tesseract's threshold at half resolution. Both scorers now OCR every arm at 3000 px; the biased runs were killed
and relaunched (python-final-3, python-singles-3, no deadline). The old +1135/+707 totals are a LOWER BOUND for
the loop, not an estimate.

**The singles list is contaminated with unsplit spreads.** It was derived from what the quad split
(final_mask/<STEM>_p1.png exists => spread); 224416/224418/224427 are two-page spreads the quad never split, and
T2 annotated them as spreads with pivots (pages 2) per contract. The final corpus partition must come from the
annotators' `pages` field, not the quad's output. Expect more of these as the wave proceeds; they are not errors.

Wave status: done T2 (3 singles) + T2b (3 spreads), T3 (3), T4 (3), T6 (3) + T6b (3); in flight T1, T3b, T4b, T5,
T6c, T2c. Queue work/singles_rest.json: 37 unassigned.

## STATE SNAPSHOT 2026-12-19c (singles wave progress)

Singles wave 1 on alibaba deepseek (T agents): T2 done (124421/124434/124452), T6 done (224359/224404/224412),
both reassigned to follow-up slices (T2: 224416/224418/224427 - 224416 looks like a spread, contract covers it;
T6: 224440/224449/224457). T1/T3/T4/T5 mid-wave. Queue of unassigned singles: work/singles_rest.json (49 left;
next 224505, 224508, 224512). Reassign each finisher to the next three from that file and remove them from it.

The 27-page rerun (python-final) died at its 3400 s deadline under CPU contention with six annotators; relaunched
as python-final-2 with no deadline. singles_eval (python-singles) scores the singles whose loops are on disk from
_sheet.jpg against the quad; it writes work/singles_eval_out.txt only at the end, so a deadline hit loses it -
if it timed out, relaunch once contention drops.

Contract check on disk loops: all satisfy 16-40 pts, valid corners, pivot null, pages 1, order present (the one
44-point file was an in-progress pass).

## STATE SNAPSHOT 2026-12-19b (adjudication closed, model switch, disk freed)

**Fold adjudication closed (0047500):** only 225038 and 225112 disagree by >0.02 between pivot and stored fold;
splitting the same sheet at each and OCRing, the pivot keeps 3734 vs 984 and 2236 vs 2113. The pivot rule is right
where it diverges from the old estimate.

**Model switch, persisted globally:** annotation was silently landing on alibaba-token-plan/qwen3.8-max because
retry.fallbackChains mapped every primary (minimax, opencode, deepseek, default) to it. Now
task.agentModelOverrides.task = alibaba-token-plan/deepseek-v4.1-flash-1214:high and every fallback chain points at
the same deepseek; qwen3.8-max is unreachable as a fallback. The six S annotators were killed mid-pass and
respawned as T1-T6 on the same 18 singles; verified in T4/T6 session records that they run the alibaba deepseek.
T agents continue per-stem loop files the S wave left on disk.

**Contract updated (5022bfd):** the rotation-search section replaced by the measured truth (stored corner order
upright on 27/27; every selector fails somewhere, listed with its numbers) plus the single-page contract
(pivot null, pages 1, sheet is the deliverable) and the 225343 single->spread correction.

**Disk:** root hit 100 % with 2.6 G free while three jobs write there - the same condition that once made
cv2.imwrite fail silently. Freed ~0.9 G (band_b, r4, sheets, mask_* experiment dirs, fix606 diagnostics, stale
nest/view/tmp3 files); 3.8 G free. final_mask (quad reference) and final_pages (4x5 reference) kept; loop_out and
final_loop_out are live write targets, never delete.

**In flight:** final_eval rerun (python-final), singles_eval on the 12 loops already on disk (python-singles),
T1-T6 annotators. Next: record rerun totals, record singles totals, spawn wave 2 on the next 18 singles
(IMG_20260506_224416 onward), commit+push.

## STATE SNAPSHOT 2026-12-19 (225606 fixed, singles wave 1 running)

**225606 fixed and pushed (e567a53).** The instability was never the annotation: the stored corner order was
upright on all 27 pages. What broke the page was (a) rotating away from the stored order and (b) splitting at a
pivot that is not a gutter apex. Measured failures of every selector tried: aspect score cannot discriminate
rotations at all (same point set); a fold near 0.5 ties the 0/180 pair exactly (u vs 1-u, iteration order decided:
the 0.4628/0.5372 flip); mean word confidence INVERTS on price-heavy pages (30.7 upright vs 51.1 sideways on
225606 - digits read plausibly sideways); tesseract OSD returns nothing or 0.07-confidence garbage; a readability
guard flipped 225038 upside-down (at 900 px its upright small print reads 6 words vs 34 garbage words at 180).
Now: sides = stored corner order, always; a pivot drives the split only from the top/bottom edge mid-width
(gutter apex); otherwise the stored fold. 225606: 164 -> 761 chars (4x5 948; remainder is its diagonal fold, a
surface deformation no boundary-only warp reaches).

**ocr_quality got the psm 11 fallback ocr_text has** - without it, psm 3 silence on photo-heavy spreads made
every confidence 0.0 (which is how the confidence experiment looked broken before it looked inverted).

**In flight:** full 27-page rerun of scripts/session/final_eval.py (job python-final, log work/final_eval_log2.txt,
results work/final_eval_out.txt). Singles wave 1: agents S1-2, S2, S3, S4, S5, S6 annotating 18 of the 73 single
pages (loop = top-most page, corners readable, pivot null, pages 1), each writing work/loops_<name>.json plus
per-stem work/loop_<STEM>.json. 55 singles remain for later waves.

**Next after the rerun lands:** record the 27-page totals (expect 225606 +597 vs the previous run); adjudicate the
December folds by OCR at pivot-split vs stored-fold on the pages where they differ by >0.02; score singles from
loop_out/<STEM>_sheet.jpg (singles are ONE page - never p1/p2); commit and push.

## STATE SNAPSHOT 2026-12-17 (blockers cleared, round resuming)

**Blockers:** corpus volume reconnected (readable again), both providers back, disk 12 GB free.
**Running:** `V0` (225318, 225358, 225419) and `V1` (225430, 225556, 225343) -- the last 6 of 27 pages, on
`task` overridden to minimax-code/MiniMax-M3.1-Flash (override persisted globally).
**Corpus:** 21 of 27 annotated with pivots; these 6 complete it.

### Headline result so far (11 pages, pivot-driven split)

| | chars |
|---|---|
| **loop + pivot** | **22 646** |
| 4x5 ring | 20 693 (loop +9.4 %) |
| mask quad | 21 219 (loop +6.7 %) |

Nine wins of eleven; largest +562 (225038). First measured text win for the loop boundary.

### Just implemented, NOT yet measured

`loop_warp.py --mask`: the loop is a **mask** -- fill everything outside it with the nearest inside pixel before
warping, because remap's bicubic kernel reads just outside the polygon and the stack bleeds 1-2 px into the page
edge. **Next action: measure it** on the 11 working pages (frame-edge gradient + OCR, masked vs unmasked).

### Known tooling bug to fix next

`scripts/session/partial_eval.py` re-implements the corner-order choice and **disagrees with `loop_warp.py`**
(225606: 0.4628 vs 0.993), which skipped 5 pages (224210, 224351, 225025, 225029, 225606). Make it call
`loop_warp.py` instead of duplicating the convention logic -- that alone takes the comparison from 11 to 16 pages.

### Environment notes

- Corpus volume `/dev/sda4` (UUID 94d5d3c6) disconnects between sessions; `udisksctl mount -b /dev/sda4` restores it.
  If a run says "cannot read", check this first.
- Disk filled to 36 KB once and silently killed a PNG write; cleared ~12 GB of render scratch.
- All subagent kinds were pinned to the exhausted `opencode-go` account; the `task` kind is now overridden to
  minimax-code (persisted). Both providers have since hit limits at various points -- check before long rounds.

## PAUSE 2026-12-22 (after showing examples; corpus route decided)

**User decision on resume:** the automatic pipeline is OBSOLETE as the corpus route - it is the baseline the
deliverable is measured against (35/127 cut, unsplit spreads), nothing more. The wide automatic run launched
earlier today was killed at ~130/4260; `work/wide/` holds its superseded sheets (comparison arm only).
The corpus route is the annotation route: detector gatekeeper -> per-page VLM annotation waves (contract in
docs/ANNOTATION.md) -> loop_warp --mask -> QA waves -> ocr_stage -> grouping -> make_pdfs. Examples of that
route's output: work/loop_out/exA.jpg, exB.jpg (shown to the user 2026-12-22).

**Detector (stage 0 gatekeeper) state:** llama-server BUILT at /home/asdf/llama.cpp/build/bin/llama-server
(CUDA, took 25 min; rebuild only if the tree changes). Model /home/asdf/pagedewarp/vlm/Qwen3.5-4B-Q4_K_M.gguf
+ mmproj-F16.gguf. Client scripts/session/page_detect.py (parser now accepts yes/no anywhere in the reply).
Validation list work/detect_val.txt = 40 probe rejects + 10 accepted pages (first 40 expect no except the two
known missed pages; last 10 expect yes). NOT yet validated: the CPU 4-slot server gave garbage answers and
slot-corruption 500s; the fix (GPU, --slots 1) was started but stopped for this pause.
Resume command:
  llama-server -m .../Qwen3.5-4B-Q4_K_M.gguf --mmproj .../mmproj-F16.gguf --port 8091 --ctx-size 4096
               --n-gpu-layers 99 --slots 1 --image-min-tokens 1024 --jinja
then page_detect.py over detect_val.txt, score it, then over work/wide_list.txt (4260 photos).

**Fixed and pushed this resume:** --jpeg-quality + resume glob incl. _sN/_pN (e17ba1f); GPU batch-shape
fallback (8075eeb). Probe numbers: 200 photos, 154 accepted, 40 gate-rejected (of 6 sampled, 4 true non-pages,
2 missed real pages), 6 batch-shape errors (4 recovered by the fallback, 2 need a --gpu-batch 1 sweep).

**To resume:** mount sda4 if needed; start the detector as above; validate; detect all 4260; then annotation
waves over the YES set (6 agents x 3 pages, mirrors written per verified pass), QA waves after, then the
OCR/grouping/PDF stages already built. Benchmark deliverable (151 pages, 11 PDFs) untouched throughout.

## PAUSE 2026-12-21 (corpus drive undergoing partition move)

**Why:** the TOSHIBA EXT volume (`94d5d3c6-83b3-4220-acb2-7dfd199fe2af`, source of `work/pages100/*.jpg`) is
being repartitioned by the user. Do NOT mount, probe or read it until the user says the move is done.

**State at pause - everything else is closed and pushed (`9732e5d`):**
- 100/100 stems annotated, QA'd (54 fixes), integrity-swept (100/100 mirrors consistent, 0 stale sheets).
- Deliverable: 151 flat pages in `work/flat_pages`, 151/151 OCR'd (`work/ocr_text`, manifest `work/ocr_manifest.json`),
  11 documents (`work/documents.json`), 11 PDFs in `work/pdfs`.
- Gate met: median line wobble 2.68 px over all 151 pages; spreads loop 51 958 vs lattice 50 740 (+2.4 %),
  matched singles at parity (-1.7 %).
- Session transcript published via git-lfs at `archive/omp-archive-2026-12-20_*.zip` (refreshed `9732e5d`).

**To resume after the partition move:**
1. Wait for the user's word; then `lsblk -o NAME,UUID,MOUNTPOINT` and mount the volume (UUID may have changed
   with the new partition table - re-point `work/pages100` symlinks if the mount path changed).
2. Verify: `test -e work/pages100/IMG_20260506_225343.jpg`.
3. Open threads, in order: (a) the ~7 000-page corpus beyond the 100-page benchmark through the same pipeline;
   (b) accent restoration for doctr text at the LLM flow stage; (c) interior surface deformation (225048/225606
   bulge class) - the only remaining warp frontier; (d) re-run `assemble_pages.py` + `make_pdfs.py` if any
   mirror changed meanwhile.

## CURRENT ROUND: contract annotation (Q0-Q5, 26 pages)

Running the round specified by `docs/ANNOTATION.md`: annotate the **top-most complete page(s) as one boundary
including the gutter**, density following curvature (many points through every bend near the crease, two on a
straight run), global view first then zoomed local passes, accepted on **content** not on the frame-edge gradient.

Outputs `work/loops_q0..q5.json`. Previous round's loops (`loops_p0..p5.json`) are kept for comparison — their
known failure was chording across the bend near the gutter and cropping the curve.

## BOUNDARY MODEL (current) — closed loop

The page boundary is a **closed loop of points** (16-28), split at four corners into sides of arbitrary point
counts, then stretched into the rectangle by `dewarp_by_edges` (Coons). No lattice structure is required.

- The four corners define a **homography**; for four-sided boundary data the Coons patch *is* the Laplace
  solution, and per-pixel two-triangle rendering is the same field rasterised. So the machinery is not the limit.
- **Deviation from a rectangle measures the extra stretch**: on 225038, Coons vs the 4-corner homography is
  **55 px median / 129 px max** in a 9248-px image. Near-rectangular polygon -> homography suffices, machinery inert.
- A hand-rolled harmonic grid (`work/loop_dewarp.py`) was written and **rejected**: unseeded perimeter cells pinned
  at zero corrupt the solve (interior 1.5 px beside 8227 px; output mean 8/255).

Tool: `work/loop_warp.py STEM LOOP.json --fold F --out DIR` -> p1/p2/sheet + frame-edge gradient medians per side.
Loop file: `{"points": [[x,y]...], "corners": [tl,tr,br,bl]}` in image fractions, clockwise in readable orientation.

### Loop round COMPLETE: 26 of 26 pages

`loops_p0..p5.json`. Every page has a loop (24-28 points, four corners) and was verified with `loop_warp.py`.
Grades: 22 pages all four sides >15; 225045 top 9.0 and 225112 left 13.3 below target, both **correctly placed** on
paper-on-copy or yellow-on-yellow steps where no position scores higher (P2 swept +-200 px to confirm).

**The round's best finding (P2):** on 225101 and 225112 the bulge was **in the boundary all along** -- the paper's
bottom edge dips to y~0.93 near the fold and climbs to 0.845 at the corner, and the straight lattice cut across it.
Following it took the bottom side from **4 to 23-25** and the sheet aspect from 1.61 to 1.46. So the soft interior
constraint solved a problem the boundary could address; where a loop is available, trace the bulge rather than add
an interior curve.

**Still open:** the three stale folds (122504/122517/122522) -- the crease lies between the stored value and P0's
estimate, unadjudicated; and thin neighbouring-sheet strips at 225038's bottom and 225048's right, both kept because
pulling them in drops the gradient to ~10.

### Earlier loop results (P0, P1, P3, P4, P5)

`loops_p0.json` adds 122504, 122517, 122522, 122528, 202756 -- all four sides >15 (top 30-66, bottom 30-93, left
24-111, right 18-48). P0 also reports that **the stored fold values are stale for three Dec pages** (122522: says
0.489, P0 measures the visible gutter ~0.57). I rendered both lines on the rectified sheet: the crease sits
**between** them, near the middle, so the stored value is likely stale AND P0's estimate is not exact -- **not
adjudicated**, do not trust either number for those pages. A correct fold for 122522/122517/122504 needs measuring
directly on the rectified sheet.

Also recorded by P0: 122528's left side lands on a printed frame line just inside the paper edge (score 111 -- a
print edge, not the cut edge), which is exactly the gaming failure mode, and it says so.

### Earlier round results (P1, P3, P4, P5, 16 pages)

Delivered: `loops_p1.json` (202806, 224210, 224351, 225025, 225029), `loops_p3.json` (225128, 225252, 225300,
225304, 225311), `loops_p4.json` (225318, 225358, 225419, 225430, 225556), `loops_p5.json` (225606).
Verified spot checks reproduce the agents' gradients exactly.

Content comparison against the 4x5 so far: **comparable on every checked page, as a different crop rather than
better geometry** -- 202806 (loop keeps a little more margin), 225304 (loop keeps border the 4x5 clips), 225311 and
225606 (shifted crop, and 225606's loop is worse: background wedge at the left, content cut at the right).

### Original round notes (P3, P4, P5)

Delivered: `work/loops_p3.json` (225128, 225252, 225300, 225304, 225311), `loops_p4.json` (225318, 225358, 225419,
225430, 225556), `loops_p5.json` (225606). P0/P1/P2 still running (15 pages).

**The gradient acceptance bar is wrong** (recorded): P5's loop scored 20.9/23.9/24.4/43.9 yet includes a background
wedge at the left and cuts content the 4x5 keeps, corners agreeing to 0.09 deg. Frame-edge contrast measures "the
frame is on some edge", not "on the paper" -- stack edges score high too.

**The inverse is also true**: P3 and P4 both found correct edges scoring 4-11 where the paper lies against a light
wooden table or on another copy (50-100 px soft luminance ramp). Both agents refused to move loops onto interior
print lines to game the score, and P4 instead placed the line on the shadow ridge, leaving a ~1 % strip of the copy
inside. So a low gradient is not evidence of a bad loop, and a high one is not evidence of a good one.

**Adjudication must be content-based**: no background inside the frame, no page content cut. On 225304 and 225311
(both all-sides-pass) the loop compares with the 4x5 as *different crop*, not better geometry; 225304's loop keeps
border the 4x5 clips.

### In flight: the loop annotation round
Six agents (P0-P5) tracing tight loops on all 26 spreads, paper edge only, acceptance = every frame-side gradient
above 15 and no stack inside the frame. Outputs `work/loops_p*.json`. The loop used for the first test came from
the lattice ring and **included the stack**, which is why its OCR (3757) was framing, not quality.

## SHIPPED CONFIGURATION (applied)

`work/final_pages/<stem>_p1.png`, `_p2.png` for all 26 spreads (52 images), produced by `work/produce_final.py`:
- 4x5 ring (boundary + fold) by default;
- 5x17 dense boundary on 225038 and 225358 (long edge curls);
- 5x17 + soft interior line on 225048 and 225112 (sheet bulges between edge and crease).

Soft interior constraint (`work/soft_curve.py`): weighted smoothing thin plate, boundary+fold hard (w=1e4), traced
printed line soft (w=1). Line residual 35.5 -> 0.0 px (225048) and 19.4 -> 0.0 px (225112); anisotropy 1.22 -> 1.24
and 1.17 -> 1.19. **The line's position must be projected onto the edge's SEGMENTS, not its vertices** -- nearest
vertex collapses 76 traced points into 17 stations and was the cause of four earlier failures including the vortex.

Totals at max_side 3000: 4x5 everywhere 45504, best-per-page 45010, mask quad 44486. The -494 is inside the measured
OCR bistability (+-20 % from a 0.2 % framing change), so the geometry is the reason to ship the four fixes, not text.

Side-by-sides: `/home/asdf/Downloads/fixed_{225038,225048,225112,225358}.png`.

## USER'S NEXT IDEA (not yet implemented)

A phone app they have (Xiaomi Poco F4) does freeform perspective by movable points along the page edges including
curves, straightening "like a rubber band, one row of pixels at a time". That suggests a **per-row remap**: for
each output row y, take the source row and resample it between that row's left and right boundary positions
x_L(y)..x_R(y). No 2D spline at all -- a 1D warp per row, which is exactly what the boundary curves give us.
Worth implementing and measuring against the current Coons/TPS: it may be simpler and follow curls better.
APK search for that app was inconclusive (`/home/asdf/tmp-stock/dump` is a Samsung stock dump; no perspective app
found on this machine yet).

## CURRENT ROUND (in flight)

1. **F0 / F1** re-annotating the six shear pages with the gate as acceptance:
   F0 = 225038 (aniso 25), 225025 (9.8), 225029 (4.7); F1 = 202806 (3.6), 224210 (2.3), 225252 (2.1).
   Outputs `work/lat81_f0.json`, `work/lat81_f1.json`. Prescription: rebuild from four traced edge curves with
   proportional/Coons interior, not by nudging knots (nudging caused the shear).
2. **O0 / O1** VLM orientation classification of all 26 warps (`work/orient/<STEM>_{l,r}.jpg`, 52 renders).

Gate: `work/gate.py POINTS.json STEM...` -> aspect / aniso / area / ocr, PASS or FAIL. Aniso < 2 and area < 2.5x.

### Corrections to earlier claims (important)

- **225318 is upright**, not rotated: rendered at 1500 px it reads "Indurama / brother / 199.00 / RAENCO"
  normally. I misread a 1400 px comparison. Its low OCR is small text at that size.
- **OCR counts cannot detect 180-degree rotation**: 122522 scores 2525 upright vs 2526 inverted. Orientation
  needs a VLM, hence O0/O1.
- With the size fix, **aspect is 1.00-1.03 on all 26** — the "aspect 1.95x" class was the median-spacing bug.
  225311 PASSES the gate (aniso 1.43) and never needed re-annotation; 224210 does (aniso 2.26).

### Corrected totals (26 spreads, max_side 3000, inset 0, corrected size formula)

| | chars | vs quad |
|---|---|---|
| 4x5 ring | **45 504** | **+2.3 %** |
| mask quad | 44 486 | — |
| adaptive 9x9 | 42 154 | -5.2 % |

4x5 still leads the quad; the adaptive set's deficit is the six shear pages and should shrink once F0/F1 land.

## IN FLIGHT

`work/aspect_eval.py` — the user's proposal: **stretch the sheet to its predicted page shape** (the grid is the
page's pixels; the paper is a rectangle of known proportion) instead of to whatever the lattice's span implies.
Predicted sheet aspect = 2 x the mask quad's page aspect (fallback: corpus median 0.733), passed as
`tps_from_grid(aspect=...)`. Running both modes on all 26 pages (job `bg_643`), output
`work/aspect_eval_on.txt` / `work/aspect_eval_off.txt`. This should fix the aspect-collapse class (225025,
225311, 225419) without touching the shear or rotation classes.

## DECISION (settled)

**The 4x5 ring ships.** Per page at fixed scale the re-annotated 9x9 vs 4x5 is 12 wins / 14 losses, net -461
(-1.0 %), median absolute delta 84.5 chars -- inside the OCR noise band, with no page type predicting a win.
81 points need 4x more annotation, admit knots that can be misplaced (6 of 26 were, worth 2323 chars to repair)
and buy nothing measurable. Adaptive density is closed.

`pageflat/lattice.py` now builds the shipped configuration correctly: 4x5 -> `fold_columns(fold)` for the
destination columns, 9x9 -> `dst_fracs_from_ring`; returns the crease fraction for the split. Suite 31 passed.

## Next steps

1. Read `work/aspect_eval_on.txt` vs `_off.txt` (bg_643): does forcing the predicted shape recover the aspect
   failures?
2. Add the three gates to the annotation brief as hard requirements; re-annotate the six bad pages.
3. Re-run the 26-page comparison at fixed source scale; report per-page, not just totals.
4. Only then decide whether adaptive density ships, or only on the pages where edges genuinely bend.

## Environment traps

- ALWAYS `TMPDIR=/home/asdf/pagedewarp/tmp3`; `/tmp` is full and `cv2.imwrite` fails silently.
- Corpus is a USB disk (`94d5d3c6-...`); if `pages100/*.jpg` are unreadable it needs remounting.
- OCR: `--psm 3` returns 0 chars on two-page layouts with a big photo; `ocr_text` falls back to psm 11.
- Suite: `TMPDIR=/home/asdf/pagedewarp/tmp3 ../.venv/bin/python -m pytest -q` → 30 passed, 6 skipped.

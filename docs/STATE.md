# pagedewarp — working state

Last updated after the UV-lattice session. Read this first to resume.

## Goal and corpus

Photographs of printed pages in `/home/asdf/pagedewarp/work/pages100/` (100 files, symlinks into
`/run/media/asdf/94d5d3c6-83b3-4220-acb2-7dfd199fe2af/poco again/DCIM/Camera/` — a USB volume that
drops out; if the links are dead, the volume needs remounting).

Repo: `/home/asdf/pagedewarp/repo`, remote `github.com/alosslessdev/pageflat`, branch `master`.
Push needs `gh auth switch --user alosslessdev` first (the CLI often has another account active and
returns 403).

## Where the pipeline stands

| configuration | sources | outputs | band med | band >0.5 | cut | recall |
|---|---|---|---|---|---|---|
| **mask quad (best deliverable)** | 100 | 127 | 0.39 | 47 | 35 | 1.000 |
| per-page freehand walk | 100 | 133 | 0.37 | 44 | 54 | 0.473 |
| fold-first quads | 100 | 133 | 0.37 | 44 | 58 | 0.460 |
| nested grids, model depth | 100 | 133 | 0.36 | 41 | 51 | 0.405 |
| UV lattice (edge-to-edge, 10 worst) | 10 | — | 0.57 | 13/18 | — | ≈parity |

Reference outputs live in `work/final_mask` (mask quad, the baseline for every comparison).

## The UV/control-point route (current work)

Idea: a 4×4 lattice of interior points on the page, outer ring = page boundary; warp with TPS.

Key files:
- `pageflat/edges.py`: `tps_dewarp` (rewritten), `tps_from_grid` (lattice warp), `dewarp_with_control_points`
  (perimeter walk — this one is the older, weaker route).
- `work/uv_all.json`: 97/100 lattices, `{stem: {printed, points}}`. Points are row-major 4×4, usually
  fractions, **some entries in pixels** — normalise with `if max>1.5: /=[w,h]`, and flatten with
  `reshape(-1,2)` because some entries are 4×4×2 and some 16×2.
- `work/collect_uv.py`: tolerant parser (structured JSON, `(x,y)` prose, `[x,y]` arrays, markdown
  label tables). `work/extract_from_session.py`: recovers agent results from the session JSONL when
  the eval registry has expired (`/home/asdf/.omp/agent/sessions/-Downloads/2026-10-27T05-48-01-686Z_
  01a17be6-bd16-7692-8f01-42f5d7a045f1.jsonl`).
- `work/uv_final.py`: scorer (band + OCR chars vs `final_mask`), handles `printed` label rotation and
  an OCR fallback for `unknown`.

### Bugs found and fixed (all recorded in docs/RESULTS.md)

1. `tps_dewarp` assigned a 2-column target into a 1-column RHS — could never run; rewritten to fit
   the inverse map.
2. `tps_from_grid` padded 2 % and filled the margin with flat colour: band 0.91 → 0.57 and >0.5
   18/18 → 13/18 when pad=0. Default is now 0.
3. **Just fixed, not yet measured**: `tps_from_grid` built its destination grid column-major while
   lattices are row-major, so every lattice output so far was **transposed and mirrored**. Fixed to
   `dst = np.stack([np.tile(xs, rows), np.repeat(ys, cols)], axis=1)`. Found by the N04 annotator,
   who ran the warp and saw mirrored text. **Every lattice number above predates this fix and must be
   re-measured.**
4. `choose_upright` (OCR rotation) is unreliable: on `IMG_20260506_224729` the four rotations score
   49138/69892/65318/53284, all similar, and the top score is wrong. Prefer the annotated `printed`
   label.

## BREAKTHROUGH (most recent)

The lattice warp **works**. `IMG_20251229_122504` warped with the corrected destination grid comes out
a clean, upright, complete page — and the `printed` label must **not** be applied as a rotation: the
lattice is already in readable page orientation, so rotating by the label double-rotates (that page came
out sideways with the label and perfect without).

Scorer for this: `work/uv_score2.py` — no rotation, normalises units/shape, writes
`work/uv_score2_out.txt`. The earlier negative numbers (−66164) were this double rotation plus the
transposed grid; both are fixed.

### Distribution without any rotation (88 pages)

`uv_score2_out.txt`: total 48874 vs quad 103759. But the mean hides the shape — **18 pages beat the
quad, 10 are within 80–100 %, and 50 produce less than half** (median 76 characters against 827).
The failures are near-zero, which is the signature of a sideways page: annotators split on the
orientation convention, so pages whose lattice was written in image orientation come out rotated.

### The real defect: 55 of 97 "lattices" are not lattices

Checked every entry for being a 4x4 grid (median spacing in x over y between 0.4 and 2.5):
**only 42 of 97 are usable; 55 are degenerate strips.** Their first eight points share one
coordinate -- e.g. `IMG_20260506_224629` has points 0–7 all at y≈0.196 with x running 0.14→0.83 --
so the annotator returned a **perimeter walk**, not an interior lattice, and reshaping it to 4x4
gives a 608x2400 strip. That is why the run looked catastrophic: 55 strips averaged in with 42
good pages. Rotation was never the issue (best-of-four made it worse: 40367 against 48874).

Scorer for the usable subset: `work/uv_score4.py` -> `work/uv_score4_out.txt`.

### The fix being measured

Choose the rotation by OCR. This is not the earlier unreliable attempt: on these pages the spread
between rotations is 0 against 3000 characters, not 20 %. `work/uv_score3.py` picks from a
downscaled OCR then scores once at full size, and records the pick distribution.

## FINAL RESULT

| FINAL: on 98 pages with lattice and quad | UV lattice | mask quad |
|---|---|---|
| characters | **120 720** | 114 219 (**+6 501, +5.7 %**) -- WITHDRAWN, see below |
| pages where lattice wins | **48 of 98** | 50 |
| band median | 0.61 | 0.39 |

**CORRECTION (see docs/RESULTS.md): that number was an artifact.** Counting the quad's full output
(p1+p2 for spreads) the lattice is 120720 against 134024, **-9.9 %**, winning 33 of 98. On the 71
single-output pages it is +0.5 % (parity). The lattices are homographies -- median residual 0.078 % of
the page diagonal -- so they carry no interior information and parity is the only possible outcome.

With `split_spread` (cut the rectified sheet at the gutter into two pages):

| subset | lattice | quad | delta |
|---|---|---|---|
| 71 single pages | 89 112 | 88 663 | +0.5 % (parity), wins 31 |
| 27 spreads, split | 47 680 | 45 361 | +5.1 %, wins 14 |
| **98 pages** | **136 792** | 134 024 | **+2.1 %**, wins 45 |

Unsplitted spreads are -34.4 %, so splitting is the whole difference.

`find_gutter` detects the crease (+1058 on 27 spreads, fold is 8.8 % off centre median) but **clips content**
on individual pages -- on 122528 it cut 4.5 % in and severed a headline. So `pageflat.lattice` splits at 0.5
by default; `--detect-fold` is opt-in, `--split-at` takes an annotated fold.

**Fold annotation done (VLM on zoomed renders, `work/gutter_all.json`): 26 folds, median 1.1 % off centre,
max 3.7 %.** Splitting at the annotated fold scores 47198 against 47335 at 0.5 (-137, wins 12/26) -- so 0.5
is correct and the brightness heuristic's 8.8 % error was the entire problem. Its earlier +1058 was noise.
`IMG_20260506_225343` is a single page the quad wrongly split.

Totals, split at centre: 71 single pages +0.5 %, 26 spreads +6.4 %, **97 pages +2.5 %** (136447 vs 133149).

**4 x 5 with a column on the fold — FINAL, all 26 spreads verified by VLM:**
26 spreads: 4x4 45581, quad 44486, **4x5 fold 48529 (+6.5 % over 4x4, +9.1 % over quad)**, beats 4x4 20/26,
quad 14/26. Configuration: column 3 on the crease, crease kept at its measured fraction (`fold_columns`),
split there, 2 % inset (still right: 22029 vs 20405 without, on 14 pages).

WHOLE CORPUS: 71 single pages +0.5 %, 26 spreads +9.1 %, **97 pages 137641 vs 133149 = +3.4 %**.
Data: `work/lat45_verified.json` (26x20), `work/gutter_all.json` (26 folds), `work/uv_final_out.txt`. Band is worse by construction: the lattice frame is the whole page
including its white margin, the quad is inset. All 100 pages are annotated; 0 missing.
`work/uv_score4.py` -> `work/uv_score4_out.txt`.

## IMPORTANT CORRECTION

At flush framing (inset=0) the 4x5 is at PARITY with the quad on all 26 spreads (44453 vs 44486). The earlier
+9.1 % / +5.7 % figures used inset=0.02 and were mostly the crop. The adaptive 9x9 at inset 0 on 8 pages is
13343 vs quad 12718 (+4.9 %) and vs 4x5 13029 (+2.4 %) -- a genuine rectification gain.

## ADAPTIVE DENSITY (done, 8 pages)

Non-uniform 81-point lattices + `dst_fracs_from_ring` arc-length destinations, inset 0, on 8 spreads:
**13343 chars vs 13039 baseline (+2.3 %)** and every frame-edge gradient up (+18/+11/+19/+13 % for
top/bottom/left/right). The two changes are inseparable: adaptive points with EVEN destinations score 11583,
worse than baseline. Data `work/lat81_all.json`. Needs scaling to the other 18 spreads.

## EDGE ADHERENCE (open work)

The user's observation: the warp interpolates straight between ring points, so a bowed paper edge wanders
inside the frame. Measured with model-seeded leak depth (`work/edge_strips.py`, `work/measure_leak.py`):
on IMG_20260506_225045 the board leaks **112 px along the top edge (17.5% of columns) and 279 px at the
top-right corner (2.5% of rows)**; bottom and left are clean. Target: single digits on every side.

Pilot `D0`/`D1` are refining 81-point (9x9) lattices with >=3 zoom-and-adjust passes each; `grid_shape` now
accepts 45/81/117-point lattices. Judge them by leak depth, not by a threshold.

## CURRENT NUMBERS

- **76 of 100** pages now have a genuine 4x4 lattice; **24 remain** (`work/uv_remaining.json`, 6 batches of 4).
- 53 pages with both a lattice and an image: **65 972 chars vs quad 66 002 (parity, -30)**, lattice wins 26/53.
- Inset **k=0.98 adopted**: full 76 pages, 97233 -> 102154 chars (+5.1 %), band 0.60 -> 0.61, wins 48/76.
  k=0.96 is worse. Make 0.98 the default in the lattice warp.
- Six agents died on a billing 402 (N02/N06/N07/N08/N10/N17) and were re-spawned as N02b/N06b/N07b/N08b/N10b/N17b.

## HEADLINE RESULT (lattice route)

| on 41 genuine 4x4 lattices | UV lattice | mask quad |
|---|---|---|
| characters | 47 258 | 49 538 (**-4.6 %**) |
| pages where lattice wins | **18 of 41** | 23 |
| band median | 0.62 | 0.40 |

Parity on text. Worse on band because the ring includes the white paper margin.

The other 56 collected entries are **truncated perimeter walks** (top 8 pts, right 6, bottom 2, left
missing). Closing them by guess gives 10909 vs 61090 (-50181), so they are unusable and need
re-annotation. Scorers: `work/uv_score4.py` (valid lattices), output `work/uv_score4_out.txt`.

## Open threads

- Re-score the 97 lattices with the transposed-grid fix (job `bg_53` was running, killed).
- 4 pages still have no lattice: `IMG_20260506_224404`, `224512`, `224611`, `224735`.
- 60 of the 97 have `printed: unknown` (agents often omitted the label).
- 14 agents (`N01,N02,N06..N14,N17,N19,N20`) were still running when this was written; their results
  can be recovered from the session JSONL with `extract_from_session.py`.

## Fair comparison rule learned the hard way

Never compare a control-point run to the quad on different page sets: the quad path splits spreads and
produces 127 outputs, the walk/lattice paths produce 133 or fewer. Recall numbers are only meaningful
between runs that cover the same pages, and the OCR noise floor is 0.69–0.86 (a 4 % resize changes half
the tokens).

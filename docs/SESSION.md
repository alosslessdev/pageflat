# Session report — page dewarping, measurement by measurement

This is the record of a long working session on `pageflat`. It is written so that a reader can see not only what
was built but what was **withdrawn**, because most of the early numbers in this project were wrong in ways that
looked like results.

Everything below is reproducible from `data/session/` (annotations) and `scripts/session/` (analysis tools).

---

## 1. The problem

Photographs of printed **spreads** — one sheet of paper carrying two pages, with a fold between them — lying on
paper-like surfaces, often on a stack of copies of themselves. The task: rectify each sheet to a rectangle, split it
at the fold, and emit two page images.

Corpus: 100 photographs, of which 26 are spreads, in `work/pages100/` (symlinks to a USB volume; if a run suddenly
says "cannot read", mount it with `udisksctl mount -b /dev/sda4`).

Baseline for comparison: the automatic mask quad, which emits 127 outputs (it splits spreads itself).

---

## 2. The model that survived

> **The source image is already a grid.** Its pixels are the samples; the task is never to estimate a grid, only a
> dense map from it to the page's rectangle.

Everything else follows from that:

| layer | decision |
|---|---|
| domain | the source pixel grid — never estimated |
| boundary | a **closed loop** of points on the paper edge (16–30), four corners identified |
| page shape | the four corners give a **homography**; the loop's deviation from rectangularity gives the rest |
| interior | **Coons** — which, for four-sided boundary data, *is* the Laplace solution; per-pixel two-triangle rendering is the same field rasterised |
| crease | **one interior constraint**, a column on the fold |
| surface height `z` | **not needed** — see §7 |
| render | `cv2.remap` on the solved map; the same warp exports as a textured OBJ |

Measured deviation of the loop from a rectangle: **55 px median, 129 px max** on a 9 248-px image (`225038`). That
number is exactly how much deformation the Coons interior attaches; on a near-rectangular page it is inert, which
is why most pages showed no difference between methods.

Held-out fact that sets the value of the crease: **boundary-only 43 980 vs boundary + fold 45 504** (+3.5 %). The
fold cannot be inferred from the boundary — it is a curvature discontinuity, and a smooth extension has no reason
to put it at 0.49 rather than 0.52. Guessing wrong moves the split through a text column.

---

## 3. What was measured to work

| change | evidence |
|---|---|
| output size from the loop's **edge extent**, not median knot spacing | 4×5 44 453 → **45 504**; aspect consistency 0.99/0.85 → 1.14/1.14 between two lattices of one page |
| **fold column** as an interior constraint | 43 980 → **45 504** (+3.5 %) |
| **soft interior line** for a bulge between edge and crease | line residual **35.5 → 0.0 px** (225048), 19.4 → 0.0 (225112); anisotropy 1.22 → 1.24 |
| **tracing a bulge in the boundary** instead | bottom frame side **4 → 23–25**, aspect 1.61 → 1.46 (225101) |
| **chunked TPS evaluation** | 81 points at 3600 px: **10 GB → 1.65 GB**, bit-identical output |
| textured **OBJ export** of the warp | rasterised mesh matches `remap` to **16.4/255** at 64×64 |

---

## 4. What was measured to fail, and why

| attempt | result |
|---|---|
| 9×9 adaptive density vs 4×5 | 12 wins / 14 losses, net −461 chars, median delta 84 — **inside OCR noise** |
| stretching to a **predicted** page shape | 45 504 → 42 608 (−6.4 %): the only predictor is the mask quad's aspect, wrong on a third of the corpus |
| **boundary-only TPS** (no fold) | swirls the interior; 699 → 340 chars on one page. Boundary-only is Coons' job |
| **hand-placed interior knots** | shear; the worst page's rows wandered 632 px median with 28× spacing variation, and its warp came out a vortex at 272 chars |
| **hard** interior row for a bulge | three constructions, each a vortex or 20:1 anisotropy |
| **harmonic grid** from a loop | unseeded perimeter cells pinned at zero corrupted the solve (output mean 8/255) |

The single most useful negative: **four separate failures, including the vortex, were one quantisation error** — the
traced line's position along the edge was projected onto the nearest *vertex* instead of the nearest *segment*,
collapsing 76 points into 17 stations. Segment projection fixed it and the residual went to zero.

---

## 5. Corrections to numbers previously reported

These are listed because several were believed for hours.

1. **"The lattice beats the quad by +5.7 %"** — withdrawn. The quad pipeline splits spreads into `_p1`/`_p2` and the
   scorer counted only `_p1`, comparing the lattice's whole spread against half the quad's output. Counting both:
   120 720 vs 134 024, i.e. **−9.9 %**.
2. **"The 4×5 beats the quad by +9.1 %"** — mostly the 2 % inset crop. At flush framing: **44 453 vs 44 486, parity**.
3. **The `max_side` cap biases text toward cropping** — a tighter ring upscales the page and OCR gains. The same
   eight lattices score 13 343 capped vs 13 634 at fixed source scale, and the attribution flipped between two
   agents (+684 → −17 and −295 → +439).
4. **OCR counts are bistable** — one page moved 592 / 828 / 670 under a 0.2 % change of framing, a ±20 % swing. No
   per-page character delta below ~15 % is attributable, and several page-level claims in this session were inside
   that band.
5. **Orientation was never wrong** — two VLM passes found all 26 pages upright. The earlier "rotated 180°" came
   from a misread low-resolution thumbnail, and an OCR-count test cannot see a 180° turn at all (2 525 vs 2 526).
6. **The lattices are homographies** — median residual 0.078 % of the page diagonal. On single pages the lattice
   computes exactly what the quad computes, so parity there is structural, not accidental.
7. **Three of my own tools were wrong**: `probe_straightness` evaluated the inverse map (a straight line scored
   138 px); `gate.py` crashed on any shape but 9×9; `edge_gradient` lost an import. Each produced misleading
   numbers before being fixed.

---

## 6. The frame-edge gradient is not a valid acceptance test

The metric used to accept annotations measures whether each frame side sits on *some* strong edge. It fails in both
directions:

- **passes when wrong**: a loop scored 20.9 / 23.9 / 24.4 / 43.9 while including a background wedge and cutting
  content, with corners agreeing with the reference to 0.09°;
- **fails when right**: correctly placed edges score **4–13** where the paper lies against a light wooden table or
  on another copy — a 50–100 px soft ramp. Two agents independently found this and refused to move their loops onto
  interior print lines to game the score.

Acceptance has to be a **content** judgement — no background inside the frame, no page content cut — which is a
model's job, as orientation turned out to be.

---

## 7. Why `z` was dropped

A 3D mesh — vertices with heights, two triangles per pixel, projected through a camera — is the same renderer we
use when the projection is orthographic and every vertex has `z = 0`. Heights would correct local scale where the
surface tilts, and that is second order here:

- the deformation that matters is at the boundary and the fold, and both are measured directly;
- where a printed line was measurably bowed, the soft interior constraint drove its residual to **0.0 px** with no
  height field;
- surface tilt cannot be recovered from one boundary — many surfaces project to the same outline — so a `z` field
  would add estimation error to a warp that is exact where it is constrained.

---

## 8. Where the two boundary models stand

| | 4×5 ring | closed loop |
|---|---|---|
| annotation cost | 20 points | 24–30 points |
| covers every page | yes | yes (26/26) |
| beat the other on content | — | **no**, except where a page bulges |
| decisive where | — | **225101, 225112**: the bulge was in the boundary; bottom side 4 → 25 |

Both agree on the four corners to **0.09°**, so the geometry is set by the corners in either case; the sides only
matter where they bow. These pages are near-rectangular, so the loop's extra freedom usually buys a *different crop*,
not a better page.

**Production recommendation:** the 4×5 ring as the default, with the loop — or a dense boundary — on pages with a
real curl or bulge, and the soft interior line only where the bulge cannot be reached from the boundary.

---

## 8a. The agreed annotation contract

`docs/ANNOTATION.md` is the operative rule and supersedes the lattice rounds:

- annotate the **top-most complete page or pages as one boundary**, including the gutter when one exists; annotate
  several pages separately only if they are far apart with no gutter — the annotator decides;
- **split after dewarping**, never during annotation: there is no gutter detector and none is wanted;
- **density follows curvature**, and the gutter is where curvature lives — many points through every bend, two on a
  straight run. The failure being fixed is a loop with evenly spread points chording across the paper's bend near
  the crease and cropping the curve;
- **global view first, then zoomed local passes**, with the local judgement guided by the global one;
- accept on **content**, never on the frame-edge gradient.

## 9. Open items

1. **Three stale fold values** (`122504`, `122517`, `122522`): the crease lies *between* the stored value and the
   measured estimate. Unadjudicated — a correct fold for these needs measuring on the rectified sheet.
2. **Two pages still carry a thin neighbouring-sheet strip** (225038 bottom, 225048 right); pulling those sides in
   drops their frame gradient to ~10, so they were kept.
3. **The 494-character cost** of the four curl/bulge fixes is inside OCR noise; it should be re-measured if the OCR
   instability is ever fixed.
4. **Content adjudication of the 26 loop crops** has not been done systematically — only spot checks.

---

## 10. Files

- `pageflat/edges.py` — the warp: `tps_from_grid` (chunked, `dst_cols`/`dst_rows`/`aspect`/`inset`),
  `coons_grid`, `dewarp_by_edges`, `split_spread`, `fold_columns`, `dst_fracs_from_ring`, `lattice_with_fold`,
  `catmull_rom`, `find_gutter` (superseded, opt-in only).
- `pageflat/lattice.py` — CLI: 16/20/45/81-point lattices, `--fold`, `--split-at`, `--detect-fold`.
- `scripts/session/` — the 29 analysis tools used here: `loop_warp`, `soft_curve`, `probe_straightness`, `gate`,
  `qa_distortion`, `edge_gradient`, `measure_leak`, `export_mesh`, `render_obj`, `fair_eval`, `final_assembly`, …
- `data/session/` — the annotation corpus: `lat45_verified.json` (26 × 20-point rings), `lat81_*.json`,
  `loops_p0..p5.json` (26 closed loops), `lat45_derived.json` (folds), `quad_aspect.json`, and per-page loop files.
- `docs/RESULTS.md` — the full chronological record, including every withdrawn figure.

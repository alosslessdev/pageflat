# Annotation contract

This is the agreed way to annotate a page for dewarping. It supersedes the lattice rounds: no fixed 4×5 or 9×9
grid, no gutter *detection*, and no splitting during annotation.

## The gutter is a pivot, not a line

**The two pages of a spread meet at a pivot: the gutter, whether or not the paper curves anywhere else.** That
makes the spread a *hinged* object rather than one flat sheet, and it changes the warp:

- each page is rectified **independently** against its own corners, so the pivot becomes each page's inner edge;
- the two pages are then the two outputs, with no single map having to span across the hinge.

This is why the crease must be constrained even though the boundary alone would suggest a page: the boundary-only
warp scores **43 980**, the boundary-plus-crease warp **45 504** (+3.5 %). The crease is a curvature
discontinuity -- a hinge -- and a smooth extension cannot infer a hinge from a boundary.

**Consequences for the annotator:**

- the gutter is **not** annotated and **not** traced as a dark line; it is not always dark;
- the loop goes around the **outer edges of the two pages together**, as one;
- the **pivot is found from the loop's own geometry**: where the two pages meet, the boundary's direction changes --
  the apex of the V where the two page edges run away from each other. That is the fold.

## The pivot is reported explicitly

The annotator **states the pivot**, rather than leaving it implicit in the loop's shape:

```json
"pivot": {"x": 0.512, "y": 0.548, "at": [i, j]}
```

`x`, `y` are fractions of the original image, the point where the two pages meet; `at` optionally gives the loop
index nearest the apex, so the pivot can be located from the loop alone. If the sheet is a single page with no
second page, report `"pivot": null`.

Why it must be stated rather than inferred afterwards: the pivot is a **hinge**, and a hinge is where the two
pages' planes meet -- a fact that is obvious to someone looking at the page and ambiguous to a curve fit. The
warp needs it to rectify each page independently, and it is also the one interior feature the boundary cannot
supply (boundary-only 43 980 against boundary+crease 45 504).

## What is annotated

**The top-most complete page, or the top-most complete pages, as one boundary.**

- If the sheet carries two pages with a gutter, **the gutter is included**: annotate the whole sheet's outer paper
  edge, not one page of it.
- If the pages are physically far apart with no gutter, the annotator may annotate them **separately** — that is its
  judgement, not a rule imposed here.
- Never annotate a page that is partly covered, or a copy beneath the top sheet.

**Splitting happens after dewarping, not during annotation.** The gutter is wherever the annotator put the boundary
around it; the rectified sheet is then split at that crease. There is no gutter detector and none is wanted — a
crease is a curvature discontinuity, and the measurement is unambiguous: a boundary-only warp scores 43 980 against
45 504 when the crease is constrained, because a smooth extension has no reason to put the fold at 0.49 rather than
0.52.

## Where the points go

A **closed loop** of 16–30 points around that boundary, clockwise in **readable orientation**, starting at the
page's top-left, with four corner indices `[tl, tr, br, bl]`.

**Density follows curvature, and the gutter is where curvature lives.** The failure this contract fixes: a loop
with evenly spread points chords across the paper's bend near the crease and crops the curve. So:

- **many points where the boundary bends** — either side of the gutter, at every curl, at torn notches, at rounded
  corners;
- **few points along a straight run** — a straight edge needs two;
- the loop must **follow the paper's own edge through the bend**, not the chord across it.

Spacing need not be uniform; the warp derives each column's destination from its arc-length position, so bunched
points stay bunched and nothing else is stretched.

## How to look: global first, then local

The annotator must hold both views, in this order:

1. **Global pass.** Warp a first attempt, or view the whole photograph. Establish: which way is up (warp early and
   read the text — several photographs are rotated 90° or 180°); which sheet is the top one; where the gutter runs;
   which edges bend, and roughly where.
2. **Local passes.** Zoom into each edge at high magnification and correct the points there, **reasoning about the
   local view using the global view** — the global pass says *where* the paper edge should be, the local pass says
   exactly where it is.
3. **Re-warp and repeat** until the boundary follows the paper through every bend. Three passes minimum; the pages
   that needed five found something new in each.

Tools: `python -m pageflat.nested render IMG OUT --box "x0,y0,x1,y1" --cells 3 --side 1400` for zoomed views;
`scripts/session/loop_warp.py STEM LOOP.json --fold F` to warp a loop and see the result.

## What not to do

- **Do not chase the frame-edge gradient.** It measures "the frame is on some edge", and stack edges and background
  wedges score high too. A loop scored 20.9 / 23.9 / 24.4 / 43.9 while including a background wedge and cutting
  content. Conversely, a *correctly placed* edge on paper-on-copy or paper-on-table scores 4–13.
- **Do not move points inward onto print lines** (a printed border, a crease in the paper) to raise a score. Two
  annotators refused to do this and were right to.
- **Do not place evenly spaced points.** That is what crops the curve near the gutter.
- **Do not annotate interior points.** Interior knots produced shear — one page's rows wandered 632 px median with
  28× spacing variation, and its warp came out a vortex at 272 characters.

## Acceptance

Judged on **content**, not contrast: the rectified sheet contains the paper and nothing else — no cardboard, no
stack edge, no neighbouring sheet — with the page's content neither cut nor curved away, and the text upright.

Numbers are supporting evidence, never the criterion: a loop's deviation from its four-corner homography says how
much curvature it captured (55 px median on a page that bends), and that is the quantity dense points near the
gutter are meant to increase.

## Output

**Write the per-stem mirror file as soon as a pass verifies.** Two agents died at their context ceiling with
pages fully traced and nothing on disk; everything not mirrored at death is lost. The batch file at the end is a
summary, not the deliverable - the mirror is.

```json
{"<STEM>": {"points": [[x, y], ...], "corners": [i0, i1, i2, i3], "pivot": {"x": 0.51, "y": 0.55, "at": [i, j]},
 "note": "orientation, where the density went, what remains"}}
```

Coordinates are fractions of the original image. Corners are indices into `points`, in readable clockwise order.

## The corner convention is the annotator's, and the search for it was removed

Several pages are photographed rotated (90° or 180°), so the contract puts the burden on the annotator: points are
listed clockwise in **readable** orientation (original-image fractions, rotation stated in `note`). Measured on all
27 annotated spreads, the stored corner order was upright every time -- including 225606, whose breakage came from
rotating *away* from it. Every automatic selector tried instead fails somewhere:

- an aspect score cannot discriminate rotations at all (every rotation sees the same point set);
- a fold near 0.5 ties the 0/180 pair exactly (u vs 1-u), and iteration order decided -- the 0.4628/0.5372 flip;
- mean word confidence INVERTS on price-heavy pages, because digits read plausibly sideways (30.7 upright against
  51.1 sideways on 225606); tesseract OSD returns nothing, or 0.07-confidence garbage, on these spreads;
- a readability guard flipped 225038 upside-down: at 900 px its upright small print reads 6 words against 34
  garbage words at 180°.

So `loop_warp.py` takes the stored order as given. A loop that broke the contract shows up as ~0 characters in the
per-page OCR, which is where such a break belongs.

**The split comes from the pivot, but only from the gutter apex**: the pivot must land on the top or bottom edge
of the readable sheet, mid-width (v within 0.06 of an edge, u in [0.2, 0.8]). 225606's pivot is a diagonal crease
notch on a SIDE edge -- a surface deformation, not a split line -- and splitting there cut the page into strips
(164 characters). Where the pivot is not a gutter apex, the stored fold splits instead. Adjudicated by OCR on the
two spreads where pivot and stored fold disagree by more than 0.02: the pivot keeps 3 734 chars against 984 on
225038 and 2 236 against 2 113 on 225112.

So annotators should still state the convention they used, and it is worth adding to the output:

```json
"order": "image"          // or "readable"
```

## Single pages

A photograph may carry one page instead of a spread. The contract is the same loop, with two differences:

- `"pivot": null` and `"pages": 1` -- there is no hinge, and nothing to split;
- the deliverable is the rectified **sheet** itself (`loop_out/<STEM>_sheet.jpg`), never a split half.

Everything else holds: outer paper edge of the top-most complete page, density at the curves, global pass before
local passes, acceptance judged on content. If a photograph turns out to carry two pages after all, annotate it as
a spread with a pivot instead -- 225343 was believed single and is a spread (RAENCO page 36 and "Terrazas" page 37
meeting at a white inner-margin band); the annotator that looked at the content was right against the earlier note.

## Acceptance loop (multi-pass, added 2026-12-26)

A loop is not finished when it is written; it is finished when the **rendered sheet passes
inspection**. Every annotation therefore runs as a loop of passes until the sheet is clean
or the turn budget is nearly gone (then write the best loop plus a note):

1. warp: `TMPDIR=... python scripts/session/loop_warp.py <STEM> <loop.json> --fold 0.5 --out <dir> --mask`
2. inspect the sheet: full view, four quadrant zooms at native resolution, and the objective
   probe `python scripts/session/line_straightness.py <sheet>` (median wobble in px;
   > ~5 px on genuine text lines means a line is not straight).
3. list every defect you can see: curved or tilted text lines, non-rectangular image blocks,
   foreign material bands, cut margins/footers/banners, glare or stretch artefacts that were
   not in the source.
4. edit only the loop points responsible, write the loop, go to 1.

Finish criterion, stated explicitly per sheet in the report: **all text lines straight and
horizontal, all image blocks rectangular, paper only inside the frame, nothing cut** — plus
the probe's median wobble on genuine text lines under ~5 px.

Priority of corrections (user-confirmed 2026-12-26): straightness of page elements is
achieved FIRST by adjusting the page edges so the foreground page is uncropped and nothing
foreign is inside - the boundary drives the interior stretch, so a boundary that sits exactly
on the foreground paper edge straightens text and images with it. Interior constraint curves
are a LAST resort, only when elements remain curved after the boundary is verified correct:
that is the measured 225048 class (a bulge 300-500 px inside the frame, between boundary and
crease, which no boundary-only warp can reach).

Two measured defect classes this loop exists to catch:
- a boundary point placed on featureless material (blown-out bag, paper-on-paper fold): its
  position is a guess and the guess shows up as a stretch artefact in the sheet interior
  (122456's widened glare). Guides for such points: fold shadows, the underlying page's edge,
  extrapolation of the adjacent straight edge segments to their intersection (margin width is
  constant per sheet). If a point cannot be located confidently after two passes, revert the
  loop to the last version that rendered clean and say so.
- a loop snapped to the printed-area boundary where the paper margin is hidden under blown-out
  material: extrapolate, do not snap (224412 class).

## Residual-warp-driven edge correction (added 2026-12-26)

Second iteration strategy, user-proposed: when a warp still shows curved text or tilted
blocks, the residual warp pattern in the SHEET is evidence about where the page edge really
is. Use it instead of guessing from the photo alone:

1. warp, then run `line_straightness.py` on the sheet; keep the per-line wobble profile
   (where along each line the deviation peaks, and which way it bows).
2. map each residual curve to the nearest boundary segment of the loop: a line that bows
   toward an edge means that edge is misplaced there (too tight if content is compressed or
   cut, too loose if foreign material inside stretches the interior).
3. adjust the points of that segment - prefer moving the edge OUTWARD onto the true paper
   edge; NEVER crop printed content to make lines straight.
4. re-warp from the pristine source and repeat until the profile is flat.

This turns "annotate the remaining warps in the page" into edge estimation: the sheet's own
distortion localises the boundary error, so the fix stays an edge adjustment and the page
stays uncropped.

## Boundary replication and final loop placement (measured 2026-12-26, AccA pass 7)

`coons_grid` clamps the last ~16 output rows/cols to the boundary curve, so a loop sitting
1-3 px OUTSIDE the paper prints a 12-16 px background band in the sheet even though the
overshoot is tiny. Final loop placement is therefore a few px (measured 5-8) INSIDE the
paper edge on every side. "The foreground page uncropped" means no PRINTED content cut -
not the loop on the outermost paper pixel. Verify after the inward pull: outer rows/cols of
the sheet sample paper colour, and no printed band (footer, border) lost.
Also measured: a white strip beyond a printed footer band can be an UNDERLYING sheet, not
the page margin (122456: strip beyond the gold band carries the crossword page and ends in
its own corner) - check for a shadow gap and foreign print before calling it margin.

## Developable-surface prediction for hidden edge stretches (Ishikawa 2013 / BFS-Solo idea)

Paper is a developable surface; a page curled into the gutter is a generalized cylinder
whose rulings run parallel to the fold. Both readable-top and readable-bottom edges of a
half-page then project the SAME cross-section curve, so their sag profiles (deviation along
the fold direction vs position across) match pointwise up to an offset. Measured on this
corpus: matching halves give rms 0.0002-0.0008 of readable height (~1-3 px at 3000 px);
perspective-dominated flat pages (202756) give ~0.020 and are outside the model.

Tools: `scripts/session/developable_check.py` (per-loop sag-match rms) and
`scripts/session/developable_fix.py`:
- `--check`: per-half (split at pivot) top/bottom sag-match rms; a half above ~0.002 either
  is mis-traced or is not cylindrical - localise with the per-half split.
- `--predict top|bottom LO HI [--write OUT]`: where one edge is hidden (blown-out bag,
  white-on-white), predict its sag over [LO,HI] from the visible opposite edge, curvature
  included - but ONLY if the visible overlap of that half validates the cylinder
  (rms <= --tol, default 0.002); otherwise it refuses. Prefer this over straight-line
  extrapolation for hidden stretches; cross-check: 224625's agent extrapolation and the
  developable prediction agree within 2 src px.
- A double pivot / kink near the gutter shows as a localised spike of one side's sag against
  the opposite side's; smooth or re-place the offending points onto the predicted profile.

## Alternating iteration protocol (user-directed, 2026-12-27)

Odd and even iterations are done by DIFFERENT agents, so no agent grades its own work:

- **Odd iteration — annotator/fixer.** Traces or repairs the loop from the previous even
  iteration's defect annotations; owns loop JSON, mirrors, batch files, re-renders.
- **Even iteration — error annotator (QA).** Inspects the delivered page visually, records
  every defect with coordinates and a fix verb in `work/qa_flat_N.json`; NEVER touches the
  loop. Markup images are rendered centrally from those JSONs by
  `scripts/session/annotate_defects.py` into `work/flat_qa/`.
- The even agent then VERIFIES the odd agent's post-fix renders and judges done-or-not;
  another round starts only if it says not done.

Mechanical priors (`scripts/session/flat_sweep.py`: per-side band class, replicated-band
fraction, line wobble) are zoom hints for the even agent, never verdicts — shadowed margins
over-flag as foreign and decorative print over-flags wobble.

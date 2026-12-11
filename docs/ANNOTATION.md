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

```json
{"<STEM>": {"points": [[x, y], ...], "corners": [i0, i1, i2, i3], "pivot": {"x": 0.51, "y": 0.55, "at": [i, j]},
 "note": "orientation, where the density went, what remains"}}
```

Coordinates are fractions of the original image. Corners are indices into `points`, in readable clockwise order.

## The corner convention is inferred, not assumed

Several pages are photographed rotated (90° or 180°), so a loop can be listed in image order while its corners
are labelled in the readable order. `scripts/session/loop_warp.py` therefore tries each rotation of the corner
order and keeps the one whose **pivot lands nearest the stored fold** -- it identifies the convention from the
data instead of trusting the annotation's wording. On `225606` that flipped the sheet from 3000x1961 to
1961x3000, i.e. it corrected a 90-degree error, and put the split at 0.4628 against a stored 0.4986.

**The split comes from the pivot**, found by searching the warp map for the pixel that samples the pivot's own
source position. That makes the crease's position in the output a consequence of the annotation rather than a
stored number -- which matters, because the stored fold values are known to be stale on some pages (the crease
falls between the stored value and an independently measured estimate).

So annotators should still state the convention they used, and it is worth adding to the output:

```json
"order": "image"          // or "readable"
```

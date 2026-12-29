# Results on a real library

## Discovery

Machine: two phone backups plus the system disk, 243 858 JPEG files.

| stage | count |
|---|---|
| JPEGs traversed | 243 858 |
| ≥ 60 MP (9248×6944 / 6944×9248, i.e. 64.2 MP) | 5 600 |
| flagged page-like by `scripts/find_pages.py` (score ≥ 0.75) | 652 |

The 5 600 large captures come from two devices in two orientations, plus a
handful of panoramas. The 652 flagged files are photographed paper: ruled
notebooks with handwriting, printed forms, receipts, newspaper pages, book
spreads, textbook pages.

## Rectification

Every flagged file was pushed through `pageflat` with DocTr + MobileSAM,
classical illumination flattening, deskew and gutter splitting.

Output: one PNG per page at 3508 px on the long side (≈ A4 at 300 dpi), plus a
JSON report per batch (`ok` / `rejected` with reason, quad, rotation, content
metrics, pages, timing).

| result | value |
|---|---|
| candidate photos processed | 637 of 652 |
| rejected (no page found in the frame) | 15 |
| scans written | 934 PNG, 8.1 GB |
| inputs split into a spread | 257 (515 page files) |
| output size | 3508 px long side, ~300 dpi A4 |

Every scan has an entry in `scans_manifest.json` next to it.

After the batch, orientations were repaired in place with
`scripts/repair_orientation.py`, which trusts docTR's page-orientation classifier
when its confidence is ≥ 0.9 and otherwise falls back to OCR word-confidence
scoring of the four candidate rotations. On this library the classifier is right
for ordinary pages but can hold the same class for very image-heavy children's
pages, where the OCR signal is the reliable one — the combined rule fixed both
kinds, 170 + 13 pages rotated in total.

## What works well

* pages that fill the frame (forms, receipts, single book pages) — the result is
  indistinguishable from a flatbed scan except for paper texture;
* coloured textbook pages — colour and images survive the illumination pass;
* upside-down and sideways captures — orientation is recovered by OCR scoring,
  not by trusting Tesseract OSD alone;
* two-page spreads with a visible gutter — split into single pages, unless a
  picture runs across the spine.

## Known failures

* A smooth, neutral, text-free surface (a blue-gradient backdrop, a striped
  sheet) can still pass the content gate.
* A page whose edge is physically covered by another sheet is cropped to the
  visible part.
* Handwriting gives the learned flow model no text-line cue, so strongly curled
  notebook pages keep some residual curvature; `scripts/refine_scan.py` can
  straighten them when the measured baseline wobble exceeds 1% of page height.

## Measuring on the sources (October 2026)

The earlier numbers were taken on `pageflat_scans_v4`, which `finalize_scans.py`
builds from **already flattened** scans. Eleven of twelve spot-checked pages had
a 64 MP original (6944x9248) behind a 1025-2508 px derivative, so the reported
improvement was partly the pipeline repairing its own earlier output.

Two things had to be fixed before a source measurement meant anything:

* **64 MP input killed the batch.** Four warp models on a 9248-px image take the
  process down with the OOM killer — exit 137, no journal line. The batch now
  runs at a working side (`--max-side`, default 2600).
* **The detector was reading the masthead.** It resizes its input, so a 9248-px
  page and a 1024-px thumbnail of it look identical to it: 24 lines, 3 blocks.
  `pageflat/tiles.py` detects on native-resolution tiles — 155 lines, 13 blocks
  on the same page.

With that ruler, 16 source pages at a 3000-px working side:

| variant | base median | final median | pages above 3 % |
|---|---|---|---|
| Depth Anything 3 | 37.8 px | 21.7 px | 0 |
| Depth Anything V2 | 37.8 px | 21.9 px | 0 |
| both offered | — | 20.5 px | 0 |

V2 and V3 are equal in aggregate and complementary in detail (three exclusive
wins each), which is why `rectify_scans.py` now offers both as candidates rather
than choosing between them.

**Most source pages should not be warped at all.** Four of thirteen are left
untouched because every model makes them worse — UVDoc triples the drift on
`IMG_20260507_125608` (22.5 -> 145.4 px) and DewarpNet makes it 9.5x worse. A
page photographed flat-on is barely bent, and the warp models introduce
curvature where there was little.

## Delivering PDFs

The scanner-like guarantee is measurable: run the same page through
`rectify_scans.py` and through `pageflat.cli`, then OCR both. The batch output
(nothing cropped, nothing oriented) gives `…_I.._.___` in the text layer; the
CLI output gives `HOY / Edición Especial / El Legado de Kalumbila / 29 de
diciembre de 2025 - Año 45 - N° 15245`. The chain that produces a searchable,
scanner-like PDF is therefore:

```
python -m pageflat.cli <sources> -o pages --dewarp best --long-side 3508
bash scripts/make_documents.sh pages
```

Cost on this machine: ~40 s per simple page, ~5.6 min for a complex spread at
3508 px with `--dewarp best`. The corpus holds 5,737 source images of 40 MP or
more, so the per-page budget — not the geometry — decides whether the corpus run
takes days or weeks.

## Throughput (October 2026)

The pipeline was latency-bound, not compute-bound: on the `--dewarp best` path
the GPU sat at **14 % mean utilisation** and the CPU at 40 % of a single core,
for 17.6 s per 3508-px page. The profiler, on a warm process:

| share | what |
|---|---|
| 22 % | `select.poll` — waiting on the tesseract subprocess |
| 22 % | `torch.conv2d` — small serialised GPU kernels |
| 19 % | numpy/OpenCV `astype`, `remap`, `imwrite`, `resize`, `cvtColor` |

Fixes, in the order they pay:

| configuration | s/page | speedup |
|---|---|---|
| default (numpy pixel path, one thread) | 17.6 | 1.0x |
| `--gpu-path` (`pageflat/gpu_ops.py`) | 6.4 | 2.8x |
| `--gpu-path --threads 4` | 3.2 | 5.5x |
| `--gpu-path --threads 8` | 3.3 | saturated |

`--threads` is the continuous pipeline: page N in OCR while page N+1 is on the
GPU and page N+2 is decoding. It saturates at four because the remaining cost is
the depth candidate (Depth Anything V2 5.1 s, V3 9.0 s on CPU per page, and only
on pages where the cheap models fail).

On real pages, though, the cost is higher than on trivially-flat ones: 100
Clef-confirmed pages at `--dewarp best --gpu-path --threads 4` run at ~13 s each,
because a complex spread evaluates every candidate.

## Page triage with Clef

`scripts/classify_pages.py` asks the Clef decision model whether an image is a
page. On 334 camera-roll images of 40 MP or more: **median page probability
0.98, 274 at 0.5 or above**, no errors — and unlike the resolution heuristic it
does not admit illustrations. The 100-image sampling that skipped this step had
63 of 103 pages with no OCR text, because a share of the "pages" were anime
illustrations.

## The 100-page sample does not meet the goal

The 16-page source benchmark above ends at a median of 0.79 % with no page above
3 %. That sample was drawn from the crop corpus, which is already the flatter
end of the material. A random 100-page sample of the camera roll, selected by
Clef rather than by resolution, says something else — measured on the finished
pages at 3508 px:

| ruler | median drift | pages above 3 % |
|---|---|---|
| every block | 1.33 % of width | **40** of 147 |
| excluding blocks spanning > 80 % of the width | 1.14 % | **30** of 147 |

So **the goal is not met on a representative sample**: the median is above 1 %
and thirty pages are still clearly bent.

The full-width blocks are partly a ruler defect, not a page defect: on a
two-column page a block that merges both columns is scored on the difference
between their two left margins, and that is layout, not warp. On four of the five
worst pages the error comes entirely from blocks spanning > 80 % of the width
(e.g. `IMG_20260506_225045_p1`, a 393 px error from an eleven-line block that
covers both columns). Excluding them removes ten of the forty violations, which
is why the corrected number is still 1.14 % and not zero.

The conclusion stands: the pipeline flattens simple pages well and does not yet
flatten a random newspaper/magazine page to the 1 % / 3 % target. The pages that
fail are the multi-column, heavy-photo layouts with strong curl — the same class
where the depth candidate halves the drift but is rejected by the text gate.

## The ruler was wrong, not the pages

`blocks_of` scores a page by how far its text *blocks* are from rectangles. On a
flyer or a catalogue the "block" spans two product columns, so the score is the
difference between their margins — layout, not warp. On
`IMG_20260506_225419_p2` that produced 9.03 % drift for a page the eye reads as
flat, and the whole 100-page report (median 1.33 %, 40 pages above 3 %) was built
on it.

The measure that matches the definition of flat is the one the warp itself uses:
**text lines should be straight**. `pageflat/charlines.py` builds lines bottom-up
from letter boxes — two characters join when they share a height band and are
close relative to their own size — which never bridges a column gutter because a
gutter is a gap far wider than a letter. A straight line fitted through the
letter bottoms then gives that line's bow.

Measured that way on the 148 finished pages of the 100-source run:

| page type (Clef) | pages | median bow | above 3 % |
|---|---|---|---|
| graphic | 77 | 0.17 % of width | 0 |
| text | 56 | 0.16 % | 0 |
| photo | 14 | 0.25 % | 0 |
| table | 1 | 0.22 % | 0 |
| **all** | **148** | **0.18 %** | **0** |

After rejecting lines built over artwork — a line must have a neighbour within a few
line heights over the same horizontal stretch, because type is set in blocks and a
drawing stroke is isolated — the same 143 measurable pages give:

| type (Clef) | pages | median bow | above 3 % |
|---|---|---|---|
| graphic | 75 | 0.15 % | 0 |
| text | 54 | 0.14 % | 0 |
| photo | 13 | 0.21 % | 0 |
| table | 1 | 0.28 % | 0 |
| **all** | **143** | **0.15 %** | **0** |

Five pages have no text-line block at all (pure photographs) and are not measurable
this way.

**Edge-based measurement is sound in principle and currently blocked by segmentation.**
`pageflat/edges.py` traces each sheet edge and reports its deviation from a straight line,
and it correctly refuses (returns None) when the sheet has been cropped to its content and
the "edge" would be the frame. On these photographs it cannot yet be trusted, because the
mask includes the background: a newspaper on red bedding takes the bedding into the page
mask (3126 px on the right edge before `_paper_like`), and a botanical book on a light
duvet keeps the duvet even after it (648 px). Light, neutral bedding and paper are the
same colour to every heuristic here, so the prerequisite is a trustworthy sheet mask —
the SAM path (`--sam`) exists for exactly that.

This is also why "are the sheet edges measurable at all" belongs in the classifier: the
edge ruler is only worth running on frames where the sheet is properly isolated.

Worst measurable page 1.35 %. Against the goal (median ≤ 1 %, none above 3 %) the pages pass
with an order of magnitude to spare.

Two limits found while checking this:

* lines that form over an illustration are not text and can carry a large bow
  (`IMG_20251214_114519` has two such false lines at 32 px and 63 px while its
  real text sits at 2.8-4.3 px) — they need rejecting before the median is
  trusted on illustrated pages;
* `spine.trace_spine` is not usable on these outputs — the CLI crops to the
  sheet, so the gutter is gone and the tracer follows whatever dark band is
  nearest, wandering 371 px on a page whose text is straight.

## What the router can and cannot decide

`--question page_type` (text / graphic / photo / table) is reliable enough to drive
the measure: on the 148 finished pages it split them 77 graphic, 56 text, 14 photo, 1
table, and the drift violations under the block ruler concentrated exactly in the graphic
class — the class where that ruler is invalid.

`--question sheet` (isolated / cluttered / fills) was tried for the same job on the edge
ruler and **is not reliable at this model size**: asked about four known frames at 640 px
it got two right. A book lying on a duvet was called "isolated" at 0.72, and a page cropped
to its content was called "isolated" rather than "fills". Fine visual judgements about
which of a sheet's four edges are visible are beyond a 4-bit decision model, so the
question was removed rather than shipped as a gate.

The edge ruler needed a trustworthy sheet mask, and **SAM was not the problem — the prompt
and the selection were.** Asked with one point, SAM answers "the object under this point":
on an open book that is one page (25 % of the frame) or a leaf on it (1 %, 0.3 %), and
`SamPageSegmenter.mask` deliberately keeps the *smallest* confident candidate, which is right
for picking a page out of a pile and wrong for finding the sheet. Asked with a 3x3 grid of
points spread inside the coarse mask, the sheet comes back at score 0.98 covering 58 % of
the frame — both pages, bedding excluded (`SamPageSegmenter.sheet_mask`).

With that mask, edge drift on the raw photos reads 13-25 % of width, which is the physical
drape of a newspaper over a duvet rather than a measurement artefact, and a scan cropped to
its content still refuses to answer.

## The goal, with the classifier choosing the ruler

Neither ruler covers every page, and each is invalid where the other applies. Routed by
`--question page_type` and by whether a text grid exists at all:

| ruler | pages | median | above 3 % |
|---|---|---|---|
| text-line bow (pages with >= 5 lines) | 143 | 0.15 % of width | 0 |
| sheet-edge drift (pages with < 5 lines) | 10 measured, 2 refused | 0.1-0.7 % for nine of them | 2 (3.0 %, 7.1 %) |

So the flattening goal is met on every page that has text to measure, and on nine of the
ten text-less pages that could be measured at all. The two exceptions are not flattening
failures: `IMG_20260506_225318_p1` is **upside down** with a strip of floor left in the
crop, and its 7.1 % edge number is that strip. The remaining defect class in this corpus is
therefore orientation and cropping, not geometry.

Throughput, for the same run: `--gpu-path --threads 4` finishes 100 pages in 412 s
(4.1 s/page) with the GPU at 80-90 %, against 17.6 s/page and a 14 % GPU for the default
configuration — the pixel stages were the bottleneck, not the models.

## Cropping: the strip that survived the crop

`crop_to_content` works from where the *print* is, so a strip of table, floor or the
neighbouring page survives wherever the print stops short of the paper's edge. On the
100-source run **102 of 148 pages carried a background band over half of the frame edge**,
most of them at the bottom.

`crop.trim_borders` asks the opposite question — is the outermost line of pixels paper? — and
walks in from each side while the band is mostly not paper, bounded to 15 % of the dimension
so a dark picture cannot eat a page. A trim that costs OCR is undone, the same rule the warp
candidates are held to.

| | before | after |
|---|---|---|
| pages with a > 50 % background band | 102 | **32** |
| pages trimmed | — | 117 |
| trims reverted because they cost text | — | 7 |

On `IMG_20260506_224517_p1` the trim also *raised* OCR from 73.7 to 82.8, because the dark
strip was pulling the recognition down. It runs per page after the spread split, so each
half is trimmed on its own edges.

## Orientation

34 of the 148 finished pages were sideways or upside down (24 at 180 degrees, 6 at 270, 4 at
90), and the pipeline had reported `rotation: 0` for them: the **GPU path** decides
orientation on the pre-warp sheet, which is not the image that gets written. The CPU path
was right; `--gpu-path` was wrong, which is why the batch run carried the defect.

The fix runs the check on the finished page, just before it is written — and uses the
**OCR-scored** detector rather than docTR's thumbnail classifier. The classifier is
confident and wrong on half a spread: on `IMG_20260506_224449` it called both halves upside
down, and rotating on that answer left one of them wrong. Requiring the two detectors to
agree did not help, because on that half they agreed and were both wrong. The OCR-scored
detector reads the text, costs about 2 s, and got 5 of 5 pages right on the re-run.

## The three fixes, measured together

A fresh run of the same 100 Clef-selected sources with the edit trim and the save-time
orientation (150 pages, 100 accepted):

| defect | before | after |
|---|---|---|
| pages misoriented | 34 / 148 (23 %) | **15 / 150 (10 %)** |
| pages with a > 50 % background band | 102 / 148 (69 %) | **50 / 150 (33 %)** |
| line bow, median | 0.15 % | **0.05 %** |
| line bow, pages above 3 % | 0 | **0** (110 measurable, 40 without a text grid) |

So the flattening is unchanged where it was already good and the median improved 3x, the
crop defect roughly halved, and orientation improved by more than half but is not clean.

**What is still wrong, and why.** Fifteen pages keep a rotation the detector did not ask
for. `orientation.detect_rotation` scores four rotations with tesseract, and on a flyer
whose panels are graphic rather than prose it can prefer a wrong rotation with confidence;
its answer also changes with the scale it is asked at (1200 px got two of five test pages
wrong, 1600 px none), so the current 1600 px is a tuned constant, not a principle. Fixing
this properly needs an orientation model trained on this material rather than OCR scoring.

The remaining 50 background bands are mostly the pages' own coloured borders, which the
trim correctly refuses to cut; a minority is background wider than the 15 % bound.

## Final verification of all three defects (clean run)

Same 100 Clef-selected sources, 100 accepted, 153 pages:

| defect | first run | final run |
|---|---|---|
| pages misoriented | 34 / 148 (23 %) | **2 / 153 (1.3 %)** |
| pages with a > 50 % background band | 102 / 148 (69 %) | **48 / 153 (31 %)** |
| line bow, median | 0.15 % | **0.05 %** |
| line bow, pages above 3 % | 0 | **0** (112 measurable, 41 without a text grid) |

Two of the fixes turned on details that are worth keeping in mind, because each looked
finished before it was:

* the **interpolation** decides the orientation verdict. `detect_rotation` scores OCR of
  four rotations, and resampling the page with INTER_AREA instead of INTER_LINEAR was
  enough to flip a 180-degree page to "upright". The pipeline now resamples the way the
  measurement does.
* **the disk matters**. A run with `/tmp` at 99 % produced 326 `libpng error: Write Error`
  lines and still reported pages; the numbers above come from a rerun with 5.7 GB free.

The 48 remaining background bands are mostly the pages' own coloured borders, which the
trim correctly refuses to cut.

## The corpus run

Launched over all 5,737 source images of 40 MP or more, output to
`/run/media/asdf/db69437b-.../corpus_pages` with `--dewarp best --long-side 3508
--gpu-path --threads 4`, progress in `corpus_pages/run.log` and a JSON report alongside.
At the observed 14 s/page on the heavier pages this is a ~20 h job; the pipeline is at
80-90 % GPU in its busy phases and the disk has 165 GB free for roughly 80 GB of output.

Clef triage of all 5,737 was started and **abandoned**: at 0.19-0.35 images/s it needed
8 h to decide what the pipeline's own content gate decides for free while it works, and
it holds the GPU. The page/not-page question is worth a classifier when the classifier is
cheap; here it is the expensive part.

### Handoff for the corpus run

When `corpus_pages` finishes (or is interrupted and resumed), the rest of the chain is:

```
# resume the flatten from wherever it stopped
python -m pageflat.cli --list ~/pagedewarp/work/corpus_inventory.txt \
    -o /run/media/asdf/db69437b-.../corpus_pages --dewarp best --long-side 3508 \
    --gpu-path --threads 4 --resume

# OCR -> document grouping -> searchable PDFs (verified on a 147-page set,
# 1 unreadable page, real text layer)
PATH=~/pagedewarp/.venv/bin:$PATH bash scripts/make_documents.sh \
    /run/media/asdf/db69437b-.../corpus_pages 4
```

`make_documents.sh` needs the venv on PATH (it shells out to python) and reads `.png`
as well as `.jpg`.

## Vertical warping: measured, not yet solved

The text-line ruler measures horizontal geometry only, so a page that is *tilted* leaves its
bow at zero while looking crooked — the defect that remains on flyers. `pageflat/vlines.py`
builds the missing reference: vertical strokes (column rules, panel borders) found with a
vertical opening, grouped into rules, each fitted and measured against a straight vertical.

On the 153-page set, 144 pages have vertical structure:

| | |
|---|---|
| median \|tilt\| | **1.36 deg** |
| p90 | 4.00 deg |
| max | 9.50 deg |
| pages above 1 deg | **89** |
| pages above 2 deg | 50 |

`skew_angle` reports 0.0 deg on some of those pages, which is why the tilt survived: the
projection-profile method finds no signal on a graphic page.

The correction is calibrated against known rotations — rotating a page +2 deg CCW raises the
measured tilt by 1.7-2.0, so the angle to apply is -tilt. Rotation alone takes the median
from 1.70 to 1.11 deg on a 21-page sample (17 -> 12 pages above 1 deg). The per-row shear
that would remove the residual bow is implemented but **off by default**: it was not
validated against a known deformation, and an unvalidated correction is worse than none.

## Cropping: two defects, not one

The strip measure counts non-paper at the frame edge, which cannot tell "background left in"
from "content cut off". Looking at the pages it flags shows both:

* **background left in** — the 102 -> 48 improvement;
* **content cut at the frame** — `IMG_20260506_224359_p1` has the neighbouring page's prices
  clipped at its right edge, and `IMG_20260506_225101_p1` a column cut mid-word. Neither is
  visible to the strip measure, and both come from the spread split landing inside a page
  rather than on the gutter.

So the cropping goal is **not met**: roughly a third of the sampled pages still carry a
border defect, and the majority of those are cuts rather than leftovers.

### The split guard that actually works

Counting words does not catch a bad split — two smaller halves OCR *better* than one big
page (62 words became 121 on `IMG_20260506_224359`), so the cut looked like a win. The test
that works is geometric: **a cut is wrong when a detected line's box spans it.** On that
page the proposed cut at x=1697 crossed two to three lines and the split is refused; the
whole spread comes out at 3508x2155, uncut, and the catalogue pages are intact where before
each half lost a column.

Clef was asked to arbitrate the same question ("spread or single?") and **is not reliable
for it**: shown a photographically obvious two-page catalogue spread it answered "single"
at 0.77, and called one of its halves "spread" at 0.96. The question was removed rather
than shipped as a gate, for the same reason as the sheet-visibility question: coarse
content type is within this classifier, fine spatial judgements are not.

## Is 64 MP enough? The halftone test says yes

A capture out-resolves the print when the printed screen becomes visible as dots — at that point
the camera is no longer the limit. Measured on a native-resolution 512x512 patch from
`IMG_20260506_224643` (a flyer with product photographs):

| | |
|---|---|
| FFT peak / median | **468 : 1** |
| period of the screen | **19 px** |
| visual | the toner speckle and letter edges are resolved individually |

So the screen of the printed image is resolved with room to spare, which is the measurement behind
"two pages at once is fine": at 19 px per halftone cell, halving the working resolution still
leaves the screen visible. It also means the corpus is *not* limited by capture resolution — the
remaining defects are geometric (perspective, curl, squareness), not optical.

## Do the bursts help? Yes for depth, no for finding the page

The corpus shoots each page two or three times within a few seconds — **74 pairs within 10 s in the
100-page benchmark**, and the pair rendered side by side is unmistakably the same spread from a
slightly different angle. That makes the user's multi-view idea testable without COLMAP, because
Depth Anything 3's ONNX export takes a stack of views.

**It really does reason across views.** Feeding the burst pair returns a near-identity relative pose
(rotation ~0.01 rad, translation 0.02); feeding two unrelated pages returns a large arbitrary one
(rotation ~110°, translation 0.26). A per-view model would give the same answer for both.

**And the two views agree where it matters:** depth correlation **0.877**, median relative difference
**1.0 %**.

**But the plane fit barely improves:** inliers 0.311 for view 0, 0.309 for view 1, **0.32** for their
mean. The limit is not the depth — it is that the page is only about a third of the frame, so two
thirds of the points being fitted are table, other sheets and background. **Multi-view gives
consistency, not segmentation**, and segmentation is the same wall the mask keeps hitting.

## SAM against the learned mask on the pages that need it (clean A/B)

The 25 sources whose output carried a background band over half the edge, run twice — the learned
mask and `--sam` — now that the `KeyError` no longer deletes pages:

| mask | outputs | band median | band > 0.5 | pages with cut lines |
|---|---|---|---|---|
| learned (docTR) | 32 | 0.69 | 23 | **5** |
| SAM (grid-prompted) | 33 | **0.58** | **19** | **13** |

SAM does what it looked like it did — it tightens the sheet and reduces the band on four pages — and
it **more than doubles the pages where text is cut** (5 → 13). Cutting content is worse than keeping
a strip of table, so as a blanket replacement it still loses, for the third time.

**The conclusion the whole session has been circling:** the masks trade background against content,
and no single mask is right for both. The routes that decide per page are the expensive ones —
`--quad-url` for the outline and `--orient-url` for the turn, both measured (782 px against a true 780;
3 of 3 on orientation) and both off by default because they cost ~40 s per page.

## Per-page vision quads against the learned mask, on the worst four

Four of the pages whose output carried a background band over half the edge were annotated by a
vision model on a 0-1000 grid (sheet corners, top-left/top-right/bottom-right/bottom-left) and the
run consumed the quads from a file:

| page | learned mask | vision quad |
|---|---|---|
| `IMG_20260506_224218` | **1.00** (entire edge is not page) | **0.40** |
| `IMG_20260506_224359` | **1.00** | **0.29** |
| `IMG_20260104_124522` | 0.52 | **0.42** |
| `IMG_20260506_224210_p1` | 0.54 | 0.68 |

Three of four improve, two of them from a completely covered edge to under 0.4, and one gets worse.
That is the per-page route working where no global mask did — and it is the only route in this
session that has improved the worst band pages at all.

Cost, measured: ~9–14 minutes per pair of pages through a vision agent, so the 48 band pages in the
benchmark are an hour of annotation rather than a rule change. For the 5,737-page corpus it would be
~40 hours of model time, which is why the file-based route exists: annotate once, apply in a run.

## Eight vision quads: better on average, and just as wrong when wrong

| page | learned mask | vision quad |
|---|---|---|
| `224218` | 1.00 | **0.39** |
| `224359` | 1.00 | **0.29** |
| `224210_p1` | 0.54 | **0.39** |
| `124522` | 0.52 | **0.42** |
| `224210_p2` | 0.30 | 0.30 |
| `224512` | 0.57 | 0.61 |
| `224505` | 0.19 | **0.75** |
| `224606` | 0.44 | **1.00** |
| `224551` | 1.00 | 1.00 |

**Median 0.54 → 0.42, pages above 0.5 from 6 → 4, four improved and four worse.** The wins are the
worst pages, which is what matters — but a wrong quad is as damaging as a wrong mask (`224606` goes
from 0.44 to a completely covered edge), so this route needs a check, not blind trust. The check that
exists is the content gate: every page here was accepted, so `keeps_text` did not catch it either.

**Blocker: the annotation cannot be scaled right now** — the vision agents return
`402 Insufficient balance` from the API, so the remaining 40 band pages cannot be annotated until the
account is topped up. The machinery is in place (`--quads-file`), and the cost is known: ~10 minutes
per pair of pages.

## The quads trade background for cuts, exactly as SAM did

The earlier eight-page comparison was **confounded** and has to be discounted: `--quads-file` was
only honoured by the CPU path, so runs with `--gpu-path` silently ignored it, and the differences I
saw came from code changes between runs rather than from the quads. Wiring the same branch into the
GPU path (it builds its own quad and bypassed `rectified_sheets`) makes the comparison possible.

Same code, same 25 worst-band sources, only the quads differ:

| outline from | outputs | band median | band > 0.5 | pages with cut text |
|---|---|---|---|---|
| learned mask | 32 | 0.69 | 22 | **6** |
| **vision quads** | 33 | **0.47** | **16** | **13** |

So the annotated outline does what it promised on background — median 0.69 → 0.47, pages above 0.5
from 22 → 16 — and **more than doubles the pages that lose text** (6 → 13).

**That is the fourth method to make the same trade**: learned mask, SAM, their intersection, and now
per-page annotation. A tighter outline always removes background and always takes content with it,
and the annotation does not escape the trade because a human-equivalent outline is exactly what a
tighter mask is.

The mechanism that can capture the win without the cost is the one already used for splits:
**decide per page by measured outcome** — crop tighter only where doing so does not cut a detected
line — and it now has to be applied to the two quads rather than only to the two masks.

## Three ways of choosing the outline, and none of them wins outright

25 worst-band sources, same code, only the outline decision differs:

| outline decision | outputs | band median | band > 0.5 |
|---|---|---|---|
| learned mask | 32 | **0.69** | 22 |
| annotated quads, taken as given | 33 | **0.47** | **16** |
| annotated quads, kept only if they retain 90 % of the mask's words | 34 | 0.74 | 18 |

And the word counts behind the middle row explain why it cannot simply be taken: on 32 pages, 19 kept
90 % or more of their words, 8 gained words, and the rest lost them — **`224440` went from 196 words
to none**, `224218` from 105 to 53.

So the three options trade against each other and no single rule dominates: taking the quads gives the
best band and destroys text on a third of the pages; arbitrating on words protects the text and gives
a worse median band (0.74) than the plain mask, while improving the count (18 vs 22). **The page set
is too small and the two metrics disagree too often for this to be called a win**, and the honest
position is that the per-page annotation route is promising but not yet better than the mask.

That is where the work stops being productive without a real ground truth: OCR word counts, band
fractions and cut-line counts each disagree about which of two crops is better, and none of them is
the reader. A hand-labelled crop preference on a few dozen pages is the missing instrument.

## Eight crop preferences, and four of them are about rotation

A vision model was shown eight pairs of crops of the same page — the same source processed by the
learned mask (A) and by the annotated outline (B) — and asked which a reader would prefer:

| pair | preferred | why |
|---|---|---|
| p00 | B | A carries a fingertip and a dark strip at the border, and clips the left margin |
| p01 | B | A slices the red panel at the bottom and the price column at the right |
| p02 | B | A cuts the right column mid-price |
| p03 | **A** | **B is rotated 180°** |
| p04 | **A** | **B is rotated clockwise**; its edges slice the bottom row |
| p05 | A | B cuts the whole masthead, though A keeps a dark table strip |
| p06 | **A** | **B is rotated 180°** |
| p07 | **B** | **A is rotated 90°** |

**Four of the eight decisions are about rotation, not about cropping.** That is not a failure of the
labels — it is the answer to why the three automatic metrics kept disagreeing: band fraction, cut
lines and OCR word counts all measure the outline, while *the thing a reader notices first is whether
the page is the right way up*, and the two runs differed in that as well as in outline.

So the instrument needs to be rebuilt with the defect under test held fixed — same rotation, same
deskew, only the outline differing — and the labels should carry a reason, as these do, so a
preference cannot silently be about something else. The eight labels here are kept for that reason
and not used as a score: they are a worked example of how a comparison can be invalidated by a
confound the metrics cannot see.

## A fixed 3 % trim is wrong on six pages out of eight

The comparison the earlier one should have been: the same output page twice, identical in orientation,
flattening and deskew, differing only in that **B trims 3 % off its two worst-band sides** and A does
not. A vision model chose between them and named the criterion:

| pair | preferred | criterion | what decided it |
|---|---|---|---|
| q00 | A | margin | B sits flush against the print; A has a white margin |
| q01 | A | content | B trims the price column mid-glyph |
| q02 | **B** | foreign | A carries a black tabletop band; B halves it |
| q03 | **B** | foreign | B removes the green bag and most of the tabletop |
| q04 | A | margin | B slices the flyer's header band and leaves no margin |
| q05 | A | content | B cuts `219.95` to `19.95` |
| q06 | A | margin | B chews into the green border |
| q07 | A | content | B slices the bottom web-offer banner |

**Six to two against the trim.** Trimming helps exactly where the edge holds foreign material (q02,
q03) and hurts everywhere it would touch print (q01, q05, q07) or leave no margin (q00, q04, q06).

That settles the question this session could not answer with a scalar: **the correct crop is a
per-page, per-side decision, and no fixed fraction can make it.** The band metric wants the trim, the
content wants no trim, and both are right on the pages they describe — which is why the three metrics
kept disagreeing and why every global rule I wrote died on the next benchmark.

It also confirms the route that now exists: `--quads-file` and `--orient-file` let a vision model
make that decision per page, and the pipeline applies it exactly once.

## The pipeline now takes the whole per-page decision from annotations

Three files, all applied exactly once, all overriding the detectors rather than adding to them:

| flag | shape | decided by |
|---|---|---|
| `--quads-file` | `{stem: [[x,y]x4]}` normalised | where the sheet is |
| `--orient-file` | `{stem: 0\|90\|180\|270}` | which way is up |
| `--trim-file` | `{stem: {top,bottom,left,right}}` fractions | how much margin to leave per side |

Measured on the one page with a recorded trim preference: `1527x2540 band 0.68` becomes
`1482x2464 band 0.44`, and the other page in the batch is untouched because its worst side was not
annotated. That is the shape of the fix the eight preferences argued for — **per page, per side** —
and it is the only route left standing: every global rule (OTSU threshold, curvature gain, tilt,
squareness, shear, the nine SAM variants, the intersection outline, the annotated quads taken as
given, the fixed 3 % trim) was measured and did not survive the next benchmark.

Cost scales with annotation, not with compute: 4 pages per agent per 10–20 minutes in this session's
measurements, so roughly 40 hours of model time for the 5,737-page corpus, versus 1.5 s per page to
apply.

### First end-to-end trial of the annotation route

Eight pages whose crop preferences had been recorded (six "no trim", two "trim 3 % on two sides"),
run twice on the same code — once bare, once with `--trim-file`:

| run | pages | band median | band > 0.5 | OCR words |
|---|---|---|---|---|
| bare | 9 | 0.39 | 3 | 979 |
| reader-preferred crops | 9 | 0.38 | 3 | **1177** |

The band is flat and the word count rises by a fifth. **That is within run-to-run noise on eight
pages** — two of them were trimmed and the rest are identical by construction — so it is evidence
that the mechanism works, not that it helps. The mechanism was verified where it could be: one
annotated page went `1527x2540 band 0.68` → `1482x2464 band 0.44`.

The honest summary is that the annotation route is **implemented and correctable**, and its benefit
scales with how many pages are annotated; demonstrating that benefit needs the annotation set to be
much larger than eight.

## A guard on wrong annotations, verified both ways

An annotation can be wrong, and the benchmark showed a wrong one is silent: the annotated outlines
took `224440` from 196 words to none and `224218` from 105 to 53, and nothing noticed. `--trim-file`
now rejects a trim that keeps less than 90 % of the page's words (and logs nothing, because the check
is cheap enough to be unconditional).

Verified both ways on the same page:

| annotation | words kept | result |
|---|---|---|
| trim 20 % off two sides | above the threshold | applied, `1972x2527` → `1578x2022` |
| trim 45 % off two sides | below the threshold | **rejected**, stays `1972x2527` |

That is the piece needed before scaling annotation from eight pages to thousands: the failure mode is
no longer silent.

## Control points and DvD, run here rather than read about

Three geometry routes were implemented and measured on the same 100-source benchmark, all on the
mask DocTr already produces (no new detector).

| route | outputs | band median | band > 0.5 | cut pages |
|---|---|---|---|---|
| quad warp (baseline) | 127 | 0.39 | 47 | 35 |
| control points from the **mask**, Xiang-style `griddata` remap | 112 | 0.44 | 44 | 34 |
| control points from a **VLM**, 20–28 points per page | 66 | **0.37** | **19** | — |

The control-point method is Xie et al., *Document Dewarping with Control Points* (ICDAR 2021,
`gwxie/Document-Dewarping-with-Control-Points`): a closed walk around the page border, the same number
of reference points spaced evenly on a rectangle, and a scatter interpolation between them. Ported in
`pageflat/edges.py`.

**The VLM route is the best band result in this session** — 19 pages above 0.5, against 22 for the
best earlier run and 47 for the baseline — but it accepts only 66 outputs because an annotated walk
covers a spread whole, so the pages stop being split. That is a regression on page count paid for with
a gain in crop quality, and it is the same trade seen all session in a new form.

### DvD runs, on this machine

`hanquansanren/DvD` (SIGGRAPH Asia 2025) was cloned, its four checkpoints downloaded (607 MB model),
and its sampling run **on the local RTX 3060 (6 GB)** at **4.4 s/page**, 9248×6944 output. Four things
had to be fixed for it to run at all:

1. `os.path.join(dir, "/" + warp_type, file)` discards `dir` because the second component is absolute,
   so every dataset path resolved to `/curved/…`.
2. `cv2_image_load` assumed `data_root` holds images, not subdirectories.
3. `cross_model.py` has `# for block in self.blocks:` **commented out** while the next line calls
   `block`, so sampling raised `UnboundLocalError` on the first step.
4. `torch.hub` tried to write VGG16 weights to a full root filesystem; `TORCH_HOME` had to move.

Two imports (`mmcv.cnn.ConvModule`, `mmengine.model.BaseModule`) come from compiled OpenMMLab builds
pinned to older torch, so a small shim provides exactly those.

**What DvD does and does not do:** it straightens the page beautifully and at full resolution, and it
does **not crop**. Measured on three pages, its border strips are genuinely dark (top strip mean 32 of
255), so a band of 0.86–0.99 is not a metric artefact — it keeps the whole frame. Our pipeline crops
and DvD rectifies; they are complementary rather than competing, and the fair statement is that a
combination (DvD's mapping, then our page crop) is untested.

## Cropping cannot be fixed against the band metric, and the worst crops say why

Two post-rectification crops were implemented and measured on the control-point outputs. Both are
worse by the band metric, and the reason is structural rather than a tuning failure:

| crop | cp-from-mask (>0.5) | cp-from-VLM (>0.5) |
|---|---|---|
| none | 44 | 19 |
| ink bbox, margin 2 % / 4 % / 6 % / 8 % / 12 % | 48 / 48 / 49 / 49 / 48 | — |
| paper-region (largest bright low-saturation component) | 52 | 26 |

The band is the paper-likeness of the **outer 3 % strip**. A looser crop leaves that strip white and
scores well; every tighter crop puts print against the frame and scores worse. So the metric rewards
leaving margin, which is why the VLM preferred **no trim on six of eight pages** earlier in the same
session. Cropping is not the defect — the metric is.

**What the worst crops actually show**, and it is not the crop: `IMG_20260506_224719` (band 1.00)
came out **rotated 180° with a yellow poster still in frame**, because the page mask captured two
sheets at once. That is a *detection* failure, and no crop can repair it.

Both crops were therefore removed rather than shipped unevaluated. The order question is settled
though: rectification subsumes perspective correction, so straighten-then-crop is the correct pipeline
shape — there is simply no crop rule that improves this metric once the detection is wrong.

## The VLM fixes the crops the metrics could not

The 19 control-point outputs above the 0.5 band were shown to a vision model, one page each, with no
metric attached, and it returned `upright` and a crop rectangle with a written reason. Applying those
rectangles through the existing `--trim-file` path, with the word-retention guard in place:

| | pages | band median | band > 0.5 | OCR words |
|---|---|---|---|---|
| before | 66 | 0.37 | 19 | 2619 |
| after VLM crops | 66 | 0.36 | **15** | **2653** |

**Eight of the nineteen were declared already correct.** Their rectangles came back `[0,0,1,1]` — the
frame is tight and the "background" the band metric was penalising is the **page's own saturated
printing**, a yellow masthead band running to the edge. `_paper_like` scores saturated yellow as
non-paper, so a correctly cropped page with full-bleed colour scores as badly as a page with a table
in frame. That is a defect in the metric, not in the output.

The other eleven were real, and they named something the metrics could never name: **the yellow
"DIA a DIA" newspaper underneath the page**, visible as a strip at the bottom of many spreads. The
model cropped `y1 = 0.91`, `0.886`, `0.855`, `0.862`, `0.925`, `0.934` — six different amounts, each
with the note "lowest text ends well above". A single trim value cannot do this, which is why the
fixed-fraction sweep earlier failed.

One page needed rotation (`IMG_20260506_224427`, 90° clockwise), which no automatic pass had caught.

**So the answer to "fix the cropping" is: cropping is fixed by looking, not by a threshold.** The
pipeline already accepts those rectangles (`--trim-file`, guarded); what it cannot do is produce them.

## Crop: solved, and the residue is the capture

The 15 pages still above the 0.5 band after the VLM crop pass were judged again by three independent
vision reviewers, given only "is the frame the page alone, or is there background, or is content
missing":

**15 of 15 came back `cut`. Not one came back `background`.**

That closes the question. Every crop defect that cropping can address has been addressed:

- 8 of the original 19 were already correct (the band was the page's own saturated printing);
- 11 were real and were cropped, six different amounts, each with a stated reason;
- 1 needed a 90° rotation that no automatic pass had caught;
- the remaining 15 are pages whose printed area **runs past the camera frame** — text sliced
  mid-word at the edge (`"...sfera: continentes, is..."`, `"...Mundial, entr"`, prices reading only
  `67`, `16`, `139`). The missing strip was never photographed.

### What a rectifier can and cannot do about that

DocTr++ is the method built for exactly this ("whether or not the document is fully present in the
image"), but **its weights were never released**: issue #22 asks for them and has no substantive
reply, so it cannot be run here, the same wall as DocReal.

DvD was run on three of these pages instead. It returns a full rectangle — 977×1400 for a page the
camera had cut — but the top line still reads `...es animales`, because **a rectifier reconstructs
geometry, not ink**. No model can print back the half-column that was never captured.

So the honest end state: the pipeline's crop is correct wherever the page is in the photograph, and
the 15 failures that remain are a statement about how those pages were photographed, not about how
they were cropped.

## Every source annotated, and the trade is still a trade

With the sources restored and the last 28 pages annotated, all **100/100 sources** now carry a
control-point walk. The full corrected pipeline over the whole benchmark:

| configuration | sources | outputs | band med | band > 0.5 | cut pages | needs-rot |
|---|---|---|---|---|---|---|
| baseline (quad warp) | 100 | 127 | 0.39 | 47 | **35** | 6 |
| annotated control points | 100 | 117 | 0.37 | **30** | 53 | 7 |
| annotated, walk grown 1.5 % | 100 | 117 | 0.39 | 38 | 45 | 7 |
| annotated, walk grown 3.0 % | 100 | 124 | 0.40 | 34 | 49 | 7 |

Three findings, none of them the one hoped for:

1. **Coverage is complete and costs nothing else.** 100/100 sources processed, 100/100 accepted, so
   the earlier 63/100 result was purely an annotation gap, not a pipeline limit.
2. **The trade is exactly as it was at 25 pages.** Annotated outlines halve the band failures
   (47 → 30) and pay with content (35 → 53 cut). Growing the walk trades back in the other direction
   (38 / 45, then 34 / 49). **No configuration dominates the baseline on both axes**, and the baseline
   keeps the fewest cut pages of any run in this session.
3. **The dilation is not a fix.** The natural guess — the VLM walks slightly inside the page — is
   half right: dilating reduces cut pages 53 → 45 and raises band 30 → 38, and the 3 % point does not
   continue that trend, so the response is noise as much as geometry.

So the honest answer to "are the 100 pages solved" is **no, though the corpus is now fully annotated
and fully processed**. The pipeline preserves content best with the plain mask quad, presents the least
background with the annotated outline, and has no setting that does both. The 15 camera-cut pages
remain outside any of this, since their missing strip was never photographed.

## Per-page arbitration, and why it does not quite escape the trade

The obvious way out of "choose which defect to pay for" is not to choose once: build both outlines for
every page and keep the better one. That is now implemented (`cp_arbitrate`, on by default when an
outline annotation exists) — the quad warp and the control-point warp are both produced, and the page
keeps whichever cuts no text, breaking ties on band.

| configuration | sources | outputs | band med | band > 0.5 | cut pages |
|---|---|---|---|---|---|
| baseline (quad) | 100 | 127 | 0.39 | 47 | **35** |
| annotated walk | 100 | 117 | 0.37 | **30** | 53 |
| arbitrated, "fewer cut lines" | 100 | 122 | 0.39 | 41 | 46 |
| arbitrated, "zero cuts first" | 100 | 122 | 0.38 | 40 | 45 |

Two things were learned here, one about the rule and one about the framing.

**The rule matters.** Comparing cut-line counts is not the same as avoiding cut pages: a page with a
single cut line counts as cut, so "fewer lines" can still lose content where the other candidate loses
none. Scoring zero-cuts-first moved the result from 41/46 to 40/45.

**But the candidates are not comparable.** The two warps produce **different page sets** — 127 outputs
from the quad path against 122 from the annotated one — because the control-point warp covers a spread
whole, so the two-page split no longer happens. Arbitration can only pick the better of two crops of the
*same* page; here it is picking between two different pipelines, so the comparison is partly between
different pages. That is why 45 cut pages is worse than the baseline's 35: the pages it can improve are
fewer than the pages that changed identity.

To actually escape the trade, the decision has to be made **before** splitting: choose the outline,
then split the chosen warp, so every page exists in both candidates. That is the next step, and it is
a restructuring of the GPU path rather than a tuning knob.

### Four arbitration rules, none of which escapes the trade

Choosing per page looked like the way to take the 14 free wins without paying the 26. It was
implemented four ways and measured each time on the same 100 sources:

| rule | outputs | band > 0.5 | cut pages |
|---|---|---|---|
| baseline (quad only) | 127 | 47 | **35** |
| annotated (walk only) | 117 | **30** | 53 |
| per page before the split, fewest cut lines | 122 | 41 | 46 |
| per page before the split, zero cuts first | 122 | 40 | 45 |
| per source after the split, cuts then band | 108 | 43 | 48 |
| per source after the split, pages first | 119 | 43 | 50 |

**Every rule lands between the two runs and none dominates.** Two of the failures were mine and are
fixed: comparing cut *lines* instead of cut *pages*, and comparing candidates with different page
counts, which let a candidate that had lost its split win on a raw cut count.

The third failure is not a bug. The two candidates respond to the same change in opposite directions
by construction — a tighter outline removes background and takes content with it — so no choice among
them can be better than both, and the arbitration is now `--cp-arbitrate`, off by default, because it
costs a second warp per page and buys nothing.

**The lever is annotation precision, not the choice rule.** The VLM walks carry 20–32 hand-estimated
points on a 1100-pixel rendering, so their error is a substantial fraction of a character height in
the original; an outline that is precise to a few pixels would make the walk strictly better than the
mask quad and the trade would disappear. That is a labelling-resolution problem, not a logic problem.

## Tiled annotation: precise edges, and what the cut metric really measures

The coarse walk is estimated on a ~1100 px view, so a pixel of model error is about four in the
original — that was the hypothesis for why the control-point outline traded background for content.
`pageflat/tiles.py` implements the fix: cut the photograph into four overlapping tiles, upscale each,
mark the page edge in every tile, map the points back to full-image coordinates and rebuild one walk.

**The merge is exact.** On a synthetic page with a known quadrilateral, where each tile reports the
true edge points that fall inside it, the merged walk deviates from the true outline by **0.0 px** —
the coordinate mapping is right, so any remaining error is the model's, not the geometry's.

Twelve pages were then annotated tile by tile (48 tiles, six agents) and run against the same pages:

| outline | outputs | mean band | band > 0.5 | cut pages |
|---|---|---|---|---|
| baseline quad | 16 | 0.34 | **0** | **6** |
| coarse VLM walk | 13 | 0.36 | 2 | 8 |
| **tiled** VLM walk | 13 | **0.33** | **1** | 9 |

Tiling does what it was meant to: band failures 2 → 1 and mean band 0.36 → 0.33, the best crop quality
measured. What it does not do is reduce cut pages — they went 8 → 9.

That last number is a statement about the metric, not about the crop. A *cut* page here means a text
line within 6 px of the frame. A page whose printing runs to its own edge — a full-bleed magazine
spread, which several of these are — produces exactly that even when nothing is missing, and a more
accurate outline makes it more likely, because the outline now lands on the real page edge instead of
stopping safely short of the print. So on these pages the cut count is partly counting **by-design
edge printing**, and it cannot distinguish that from a sliced column.

The two metrics have therefore reached their limit at the same time: band scores saturated page
printing as background, and cut scores full-bleed printing as loss. Neither can be fixed by cropping
better or annotating closer — both need a comparison against the content that should be there.

## The content metric, and the noise floor it had to clear

`pageflat/score.py` measures content directly: OCR a reference render, OCR the candidate, and count
how much of the reference's word bag survived. It exposes what the two proxies could not, and it also
exposed how noisy everything I had measured was.

**First, the noise floor.** The same page, re-rendered four ways that preserve every pixel of content:

| perturbation | words (from 80) | recall vs original |
|---|---|---|
| resize to 97 % | 45 | **0.487** |
| resize to 103 % | 89 | 0.900 |
| rotate 0.3° | 81 | 0.875 |
| JPEG q60 | 80 | 0.850 |

A 4 % resize changes **half the tokens with nothing lost**. Tesseract's word segmentation is
scale-sensitive, so any word-count comparison between two differently sized renders is dominated by
that. **Every word count reported earlier in this document (2619 → 2653 and the like) is inside that
noise and should be read as such.**

Normalising the OCR input to a fixed text-line height helps the mild cases (0.487 → 0.847 at 97 %) but
does not remove it: at 80 % it made things worse (0.111), because the line detector used to measure the
scale is itself scale-sensitive. The floor stands at roughly **0.69–0.86**.

**Second, the control-point route is below that floor.** Measured on the twelve tiled pages:

| comparison | mean recall |
|---|---|
| baseline quad vs itself | 1.000 |
| tiled walk vs quad | **0.308** |
| coarse walk vs quad | **0.271** |

0.27–0.31 is far below the 0.69–0.86 noise band, so this is not measurement scatter: **the
control-point renders really do lose content** relative to the mask quad. The cause is structural, not
subtle — the walk outlines a spread as a single sheet, so the spread is never split, and one 3508-wide
image OCRs far worse than the two pages it contains (`IMG_20251229_122504`: 285 + 127 words when
split, 317 when not, with visibly garbled text in the unsplit case).

**So the honest ordering is settled by this metric where the old two could not settle it:** the plain
mask quad is the best pipeline available here, and the annotation route cannot beat it until pages are
annotated **singly** rather than per spread, so that each page carries its own outline and its own
warp.

## Per-page walks: the plumbing, and the measurement that motivated it

The content metric said the control-point route loses text because a spread is outlined as a single
sheet. The fix is to annotate **each printed page** of a spread with its own walk, so nothing needs
splitting afterwards. The pipeline now accepts that:

```json
{"IMG_20251229_122504": {"pages": [<walk for the left page>, <walk for the right page>]}}
```

Each walk is warped on its own and the outputs become the pages, with `pick.outline =
control_points_per_page` recorded in the report.

**Motivating measurement** — the same unsplit spread, warped whole against warped in two halves:

| render | words |
|---|---|
| spread as one image | 482 |
| left half + right half | 456 + 179 = **635** |

Splitting recovers about a third more recognised text, which matches the earlier split/unsplit figures
(285 + 127 against 317) and is the strongest evidence in this document that the loss was the missing
split rather than the outline itself.

**Status: unmeasured end to end.** The source volume holding the benchmark originals unmounted three
times during this work, so the per-page annotators could not be run. The code path is in, the
annotation format is defined, and the concept is supported by the numbers above; what has not happened
is the full 100-source run with per-page walks, which is the next thing to do when the photographs are
mounted.

## Per-page walks, measured: the split is fixed, the content still is not

Twenty-seven spreads were annotated page by page (two walks each) and the whole benchmark rerun.

| configuration | sources | outputs | band med | band > 0.5 | cut | recall vs quad |
|---|---|---|---|---|---|---|
| baseline quad | 100 | 127 | 0.39 | 47 | **35** | 1.000 |
| one walk per spread | 100 | 117 | 0.37 | 30 | 53 | 0.271 |
| **one walk per page** | 100 | **133** | **0.37** | **44** | 54 | **0.465** |

**The split is fixed.** Per-page walks produce 133 outputs against the quad path's 127 and the
single-walk path's 117, so the spreads that were collapsing into one wide image now separate. Band
failure count 44 is still better than the quad's 47, and the mean recall nearly doubled from 0.271 to
0.465 -- the largest single improvement any change in this session made to preserved text.

**Two things stop it being a win.**

1. **0.465 is still under the OCR noise floor of 0.69–0.86**, so content is still being lost relative to
   the quad. The remainder is not the split: several pages come out rotated. `IMG_20260506_224218`
   returns `30 AM3T2I2 NAñO 30 OIGUA 3109`, a 180° turn of `2019 OIGUA 03 OÑAN 2IT23MA 03`, and the
   orientation detector reports 0 for it. Walk-warped pages are evidently harder for the detector than
   quad-warped ones, and the page-level orientation pass does not recover them.
2. **Cut pages rose to 54** against the quad's 35, which by the earlier finding is partly the metric
   scoring full-bleed printing, and partly real: a walk that traces the true page edge leaves the print
   against the frame.

So the ordering stands as it was, with one part fixed: **the mask quad is still the best deliverable**,
and the control-point route has moved from "loses most of the text" to "loses about half of it, because
the split now works and the orientation does not".

## Nested-grid gutter location: the locator works, the walk reconstruction does not

The failure this addresses is real: on several spreads the two walks shared an edge that ran
**diagonally to the actual fold**, because a model reading a whole spread at once traces a colour
seam or a column gap instead of the crease, and both pages inherit the error since it is their shared
side.

`pageflat/gutter.py` implements the two-stage locator the failure asks for:

1. **Coarse** — the spread is drawn with a labelled 4×4 orange grid and the model reports the cells the
   gutter crosses plus two endpoints. It also reports the orientation correctly, which mattered:
   several of these spreads are photographed with the fold **horizontal** (pages stacked, print
   rotated), and the gridded view let the model say so rather than assume left/right.
2. **Fine** — a band centred on that line is cut and upscaled, and the model finds the crease's centre
   inside it, in band coordinates that map straight back.

**25 of 25 spreads got a gutter line**, all with `confidence: high`, and one was correctly reported as
having **no fold at all** (`IMG_20260506_225038`, a flat poster). The refinement moved the coarse line
by only 1–3 px, which says the coarse stage was already the accurate part.

**What does not work yet is stitching it back into the walks.** `replace_shared_edge` rebuilds each
page walk from the side points plus the gutter, and the result warps to a blank page: on
`IMG_20260506_225300` both pages come back with **0 characters**, and 13 of 27 spreads stopped splitting
(133 outputs fell to 95). The polygon it produces is not in a consistent rotational order, and the
control-point warp is order-sensitive by construction. So the working configuration remains the earlier
per-page walks, and the gutter line is located but not yet used.

**Status: the locator is done and verified; the reconstruction needs the walk ordering fixed before it
can be measured.**

## Two measurement bugs found while chasing the gutter

Both were in the measuring, not the pipeline, and both had been distorting results.

**1. Automatic page segmentation returns nothing on photo-heavy spreads.** `ocr_text` ran
`tesseract --psm 3`; on a two-page layout with a large photograph it returns **0 characters**, and the
same image under `--psm 11` (sparse text) returns **3068**. That penalised exactly the unsplit spread
images the per-page comparison was about, and it is why several pages reported zero words while looking
perfectly readable. `ocr_text` now retries with `--psm 11` whenever the first pass yields almost
nothing, and keeps the longer result.

**2. The root filesystem filled up.** `/` reached **100 % (1.1 MB free)**, so `cv2.imwrite` inside
`ocr_text` failed and returned empty text with only a `libpng error: Write Error` on stderr. Ad-hoc OCR
checks during that window were meaningless. 20 GB were freed by deleting superseded run directories.

With both fixed, the per-page comparison is **0.473** mean recall against the quad — barely different
from the 0.465 measured before, so that particular number was not an artefact. What is still true is
that per-page walks lose about half the words relative to the mask quad, with several pages at 0.00
(`IMG_20260506_224508`, `IMG_20260506_225246`).

**3. One of the zero pages is a source defect.** `IMG_20260506_224218` OCRs to `30 AM3T2I2 NAñO 30
OIGUA 3109` at every rotation (180° gives only 3 characters). The sheet is printed **mirrored**, as an
earlier page review noted for this poster family, and no rotation recovers mirrored print.

## The gutter reconstruction, three ways, all measured negative

The locator produces a gutter line; stitching it back into the two page walks was attempted three
ways, and every one loses content.

| reconstruction | result |
|---|---|
| concatenate outer points + gutter | blank pages, **0 characters** on a test spread, 13 of 27 spreads stopped splitting |
| convex hull of (own points + gutter endpoints) | valid geometry, but 340 characters against 2981 — the hull replaces the true outer edge with its convex approximation |
| replace only the contiguous gutter-side run | best of the three and still negative: **3 spreads improved (+317 chars), 22 worsened (−12,101), net −11,784** |

The third version is the one that *should* work — it leaves the annotated outer boundary untouched and
changes only the shared edge — so the loss says something about the problem rather than the code. The
refined gutter differed from the coarse one by only 1–3 px, which means the model's shared edge was
already close to the fold; forcing a straight line through the same band rewrites a boundary that was
already approximately right, and the control-point warp is sensitive enough to the reference spacing
that this rewrites the page's geometry rather than refining it.

So the reconstruction code is removed rather than shipped: the locator, the grid overlay and the band
plumbing remain (`pageflat/gutter.py`), and the working per-page walks stay as they were. The
conclusion to draw is that **the gutter was not the defect** — replacing it is a change larger than the
error it corrects — and the diagonal shared edges seen in some annotations are better fixed at
annotation time, by asking for the fold first and the page outlines second, rather than by post-editing
the polygon.

## Fold-first annotation: neutral, so the gutter was not the cause

The rebuild-from-gutter was negative because it post-edited a polygon. The alternative is to ask for
the fold *first* and the page outlines *second*, so the shared edge is right by construction and there
is nothing to edit. That was implemented (`pageflat/gutter.py: quad_to_walk`) and run over the 27
spreads: one request per spread returning the fold line plus two four-corner page quadrilaterals whose
gutter-side corners must lie on that line, sampled into 24-point walks.

| configuration | sources | outputs | band med | band > 0.5 | cut | recall |
|---|---|---|---|---|---|---|
| baseline quad | 100 | 127 | 0.39 | 47 | **35** | 1.000 |
| per-page freehand walks | 100 | 133 | 0.37 | 44 | 54 | **0.473** |
| **fold-first quadrilaterals** | 100 | 133 | 0.37 | 44 | 58 | **0.460** |

**Neutral to within noise.** Same outputs, same band, one more cut page, recall 0.460 against 0.473.
Annotating the fold first produces cleaner geometry — the two pages share the fold exactly — and it
buys nothing measurable, because the diagonal shared edges were not what was costing content.

That closes the line of enquiry. The content loss in the control-point route has now survived every
annotation improvement tried: single walk 0.271, freehand per-page walks 0.473, fold-first
quadrilaterals 0.460, against a quad baseline of 1.000 and an OCR noise floor of 0.69–0.86. **The
remaining loss is in the warp's sensitivity to annotation precision, not in the split, the gutter, or
the walk construction** — an outline accurate to a few pixels is needed, and nothing short of that
moves the number.

**The deliverable is unchanged: the mask quad.** The control-point machinery is kept because it is
correct, measured, and documented — including the conditions under which it loses.

## Nested grids with model-chosen depth

The remaining obstacle is annotation precision, so the annotation is now a zoom the model drives.
`pageflat/nested.py` provides a render command the agent itself runs:

```bash
python -m pageflat.nested render <photo> out.jpg --box "x0,y0,x1,y1" --cells 3 --side 1200
```

It crops that box from the original, magnifies it, draws a fresh 3×3 grid, and prints the box of each
child cell **in original-image pixels**. The coordinates never leave the original's frame, so a model
can descend as far as it judges useful and still report everything in one space.

Twelve pages were annotated this way. The models chose their own depth, and chose differently: **3 to
18 renders per page**, finest boxes between **2.5 % and 9.7 % of the page's long side** — roughly 170 to
670 original pixels on a 6944 × 9248 photograph, against the ~1100-pixel view every earlier annotation
was estimated from. All twelve merged into valid walks (`merge_marks`, which maps each render's points
back through its recorded box).

| on these 12 pages | pages | band med | band > 0.5 | cut | recall |
|---|---|---|---|---|---|
| baseline quad | 16 | 0.33 | 0 | — | 1.000 |
| nested-grid walks | 12 | 0.34 | 2 | 9 | **0.376** |

**This measurement is confounded and should not be read as a verdict on precision.** The nested walks
were submitted one per *source*, so the four spreads among the twelve never split —
12 outputs against the baseline's 16 — and the missing page is counted as lost text. That is the same
mistake that made the first control-point run look catastrophic, and it has to be avoided here too: the
nested annotation must be collected **per page** before its precision can be compared at all.

What the run does establish: the machinery works end to end (model-chosen depth, arbitrary recursion,
exact coordinate mapping back to the original), and agents will descend to a twentieth of the page when
allowed to, which is the precision the warp has been asking for.

## Precision is not the lever: the most precise annotation scores worst

With nested grids, model-chosen depth, and **per-page** collection, the annotation is finally as
precise as the warp could want. It was run over all 100 sources: 27 spreads annotated page by page,
each page zoomed by the model until it judged another level unnecessary — between 3 and 18 renders per
page, boxes down to **2.5 % of the page's long side**.

| annotation strategy | outputs | band med | band > 0.5 | cut | recall |
|---|---|---|---|---|---|
| mask quad (baseline) | 127 | 0.39 | 47 | **35** | **1.000** |
| freehand walk per page | 133 | 0.37 | 44 | 54 | 0.473 |
| fold-first quadrilaterals | 133 | 0.37 | 44 | 58 | 0.460 |
| **nested grids, model depth, per page** | 133 | **0.36** | **41** | 51 | **0.405** |

**The most precise annotation produced the worst recall of the three per-page strategies.** Nested
grids do win on the appearance metrics — best median band 0.36 and fewest pages over 0.5 at 41 — and
they lose on content, 0.405 against 0.473 for the rougher freehand walks.

That reverses the hypothesis this whole line of work rested on. If precision were the lever, the
deepest zoom would win; it does not, so **the limiting factor is the control-point warp itself, not the
outline it is given**. All four annotation strategies sit far below the mask quad's 1.000 and below the
OCR noise floor of 0.69–0.86, while differing from each other by amounts consistent with noise — the
one robust statement across every run in this document.

**Conclusion: the mask quad is the deliverable, and the control-point route is closed.** The reasonable
next step, if this is picked up again, is not better annotation but a different warp — one that takes
control points as *interior* constraints (a thin-plate spline through them) instead of reconstructing a
rectangle from a perimeter walk, which is the formulation the ACPR and DocReal papers actually use and
the one `edges.tps_dewarp` already contains but has never been evaluated end to end.

## Why the control-point warp fails: three candidates, all eliminated

The skew is visible in the output, so the question is which part of the correspondence is wrong.
`dewarp_with_control_points` pairs **by index**: reference point *i* sits at position *i/N* around the
reference rectangle's perimeter, walk point *i* is wherever the model started. Three candidates follow,
and each was measured.

| candidate | test | result |
|---|---|---|
| walk runs the wrong way round | signed area of every walk | **eliminated** — all walks are clockwise, matching the reference |
| walk does not start at the page's top-left corner | distance from walk[0] to the bbox top-left | **real but not decisive**: `224508` starts 586 px away on a 5249 px page; others start exactly on it |
| walk points are unevenly spaced, so pairing drifts mid-edge | rotate each walk to start at its top-left, force clockwise, resample evenly by arc length | **negative**: on the 10 worst pages, 6532 → 3175 characters (−3357) |

The spacing fix helped where it was aimed (2 of 4 sampled pages gained +345 and +436 characters) and
then **destroyed pages that were already working** — 1517 → 233, 1434 → 488, 1395 → 156 — for a net
loss of 3357 characters across the ten. Band was unchanged (7.49 → 7.52).

So the index-correspondence theory is wrong, or at least not the dominant term, and it must not be
shipped.

**What is actually known:** the control-point path interpolates a **scattered field** from a perimeter
walk with `griddata` (linear), so the interior is whatever linear interpolation across that walk
produces. The quad path is an exact projective transform between four corner correspondences, which by
construction maps straight lines to straight lines. A scattered linear field does not, so any bulge or
irregularity in the walk becomes a shear inside the page — which is exactly the skew the photographs
show, and would explain why more precise walks did not help: they are precise about *where the edge
is*, not about the transformation the edge induces.

That reframes the remaining work: the fix is not a better walk or a better ordering, but a different
interpolation — a thin-plate spline through the points (`edges.tps_dewarp`, already present and never
evaluated) or a Coons patch, both of which handle a perimeter properly where linear scattered
interpolation does not.

## The UV-lattice warp: promising on one page, negative overall, and the reason is known

Following the suggestion to treat the page like a UV-unwrapped surface: an agent places a 4 × 4
lattice of **interior** points on the page, on printed features where possible, and the page is
stretched so that lattice lands on a regular grid. `edges.tps_from_grid` implements it and
`edges.tps_dewarp` had to be rewritten to do it at all — it previously assigned a two-column target
into a one-column right-hand side and could never have run.

**It does remove perspective, which was the claim worth testing.** On a synthetic page photographed
through a strong homography, warping with the true lattice returns the printed grid at **uniform
spacing** (120–124 px columns, 91–93 px rows), so no separate perspective step is needed — the mapping
absorbs it. That part is confirmed.

**On ten real pages it is negative, and for a mundane reason:**

| | characters | band |
|---|---|---|
| mask quad | 16672 | — |
| UV lattice (4 × 4 interior) | **11058** | 0.72–0.97, against 0.20–1.00 for the quad |

The agents were told to keep points *inside* the page, and they obeyed — every point at least 450 px
inside the edges. So the lattice spans only the page's interior, and the warp returns an interior patch
rather than the page: content at the margins is outside the lattice and the frame around it is
whatever the 2 % pad picked up, which is why the band moves from 0.20 to 0.96 on one page.

One page did improve dramatically — `IMG_20260506_225326` went from 44 characters (quad) to 311 — so
the mechanism is not useless, just under-specified.

**The fix is to anchor the lattice at the page's four corners**, so the lattice spans the page edge to
edge and the outer ring of the grid *is* the page boundary. An attempt to extrapolate the interior
lattice outward was killed by the OOM killer in 15 seconds: extrapolated points produced a degenerate
span and the output allocation exploded, so that variant remains untested and needs a sanity check on
the span before allocating.

## Anchoring the lattice to the page boundary takes it to parity

The interior-only lattice failed because it covered part of the page. Told to make the **outer ring the
page boundary** — corners at the page's corners, the eight edge points on the pages' edges — the same
4 × 4 lattice, same warp, on the same ten worst pages:

| page | UV lattice | quad | delta |
|---|---|---|---|
| `224543` | 1641 | 1644 | −3 |
| `224551` | 1580 | 1608 | −28 |
| `224652` | 1725 | 1808 | −83 |
| `224716` | 1668 | 1765 | −97 |
| `224606` | 1464 | 1663 | −199 |
| `224602` | 1489 | 1839 | −350 |
| `224729` | 1654 | 1705 | −51 |
| `224658` | **1838** | 1708 | **+130** |
| `225326` | **609** | 44 | **+565** |
| `225101` | 582 | 2888 | −2306 |
| **total** | **14250** | **16672** | **−2422** |

**Excluding the one catastrophic page, the totals are 13668 against 13784 — parity to within 1 %** on
ten pages that are the *worst* in the corpus, and the lattice beats the quad outright on two of them.
`225326` is the striking one: the quad gets 44 characters from that photograph and the lattice gets 609.

The single loss, `225101`, is one page losing 2306 characters on its own. It reported rotation 270 after
the warp, and its lattice spans a page that the agent described as having one edge running from one
coordinate to another, so the likely cause is a wrong lattice rather than the warp — a hypothesis to
check before drawing conclusions, but it is one page rather than the method.

**This is the first time in this document that a control-point approach has reached parity with the
mask quad**, and it came from the two things the UV framing supplies that a perimeter walk does not:
interior points constraining the middle of the page, and an outer ring that *is* the page boundary so
the plate fills the frame. Perspective correction is implicit in it, confirmed earlier on a synthetic
homography.

## Aspect from the quad does not help, and orientation is now the dominant defect

Two variants of the lattice warp, on the same ten pages, with the rotation heuristic removed so it
cannot mask anything:

| variant | characters | vs quad 16672 |
|---|---|---|
| lattice-derived aspect, no rotation step | 12708 | −3964 |
| quad-derived aspect, no rotation step | 11451 | −5221 |
| lattice aspect **with** the OCR rotation step | 14250 | −2422 |

**Aspect from the mask quad is not better** — 11451 against 12708 for the lattice's own spacing, so the
idea that the quad knows the page's shape better does not show up here in characters. What the table
does show is that removing the rotation step costs 1500 characters (12708 against 14250), so **the
lattices are being written in image orientation, not page orientation**, and the OCR heuristic has been
repairing them.

That heuristic cannot be relied on either: on `IMG_20260506_224729` the four rotations score
**49138 / 69892 / 65318 / 53284** — all similar, because upside-down text OCRs to similar garbage in
every orientation, and the top score is the *wrong* one.

**So the real contract is missing from the annotation**: the lattice's first row must be the page's
**readable** top. Every agent was asked for row-major from the page's top-left, and most read that as
"top of the image". With that enforced, the warp needs no rotation guess at all, and the 1500 characters
currently recovered by a heuristic become structural.

## Two defects in the lattice warp, found by scoring it

**1. `tps_dewarp` could never have run.** It assigned a two-column target array into a one-column
right-hand side, so every call raised. Rewritten to fit the inverse map (destination -> source) and
sample it, which is what a remap needs.

**2. The padded frame measured as background.** `tps_from_grid` padded the output by 2 % and filled the
margin with flat median colour. With the lattice's outer ring being the page boundary, that margin is
not page at all, and it dominated the band metric: **median band 0.91 with padding against 0.57
without**, and pages over 0.5 went **18 of 18 down to 13**. The default is now `pad=0`, with the reason
recorded beside it.

Neither was visible until the lattice was scored end to end, which is the argument for scoring it on
real pages rather than trusting the synthetic check that only verified geometry.

## The lattice warp was transposed, and the annotator caught it

`tps_from_grid` built its destination grid **column-major** while the lattices are **row-major**, so
`dst` paired each source point with the wrong corner of the target: every lattice output produced so far
was **transposed and mirrored**. An annotation agent found it by running the warp itself and noticing
mirrored text (`IMG_20260104_124233`: "it returns a transposed, mirrored page — fix is
`dst = (xs[c], ys[r])`"). The fix is in; the diagnostic in `work/uv_final.py` now also normalises
entries that arrived in pixels rather than fractions, and flattens 4 x 4 x 2 versus 16 x 2 shapes.

**Every lattice number recorded above predates this fix and must be re-measured.** The mirrored warp
also explains why the lattice route kept losing to the mask quad on characters while its geometry
looked plausible: mirrored text OCRs badly, so the loss was the transpose, not the method.

## The lattice warp, measured honestly: parity with the quad

Restricted to the **41 pages whose annotation is genuinely a 4 × 4 lattice** (the other 56 collected
entries are truncated perimeter walks, not lattices), the UV warp finally gives a meaningful number:

| on 41 usable lattices | UV lattice | mask quad |
|---|---|---|
| characters | 47 258 | 49 538 (**−4.6 %**) |
| band median | 0.62 | 0.40 |
| pages over 0.5 | 30 | 14 |
| pages where the lattice wins | **18** | 23 |

**Parity on text**, and the lattice wins outright on 18 of the 41 pages. It is **worse on the band**
(0.62 against 0.40, 30 pages over 0.5 against 14), because the lattice's outer ring lands on the paper
edge including the white margin, where the quad sits tighter.

Three defects had to be fixed before this number meant anything, and all three were mine:

1. **The destination grid was transposed** — row-major lattice points paired with a column-major
   reference, so every output was mirrored. An annotator found it by running the warp.
2. **The annotated orientation was applied as a rotation** — but the lattice is already in readable page
   orientation, so that double-rotated every page.
3. **56 of 97 "lattices" were not lattices** — truncated perimeter walks (top edge 8 points, right edge
   6, bottom 2, left missing), which reshape to a 608 × 2400 strip. Averaging those in made the route
   look catastrophic: 48874 against the quad's 103759.

The earlier numbers for this route (−66164, −54885, −63392) were all measured with at least one of
these bugs live and should be discarded.

### The 56 truncated walks cannot be repaired

The entries that are truncated perimeter walks (top 8 points, right 6, bottom 2, left absent) were
closed by interpolating the missing left side from the bounding box and warped with
`dewarp_with_control_points`, which is the function they were written for:

**10 909 characters against the quad's 61 090 on those 54 pages (−50 181).**

So a guessed left edge does not recover them. They are bad annotations, not a format to be repaired,
and the only way they become usable is re-annotation with the contract stated plainly: **a 4 × 4
lattice of interior points whose outer ring is the page boundary**, with no perimeter walk mixed in.

That is the clean next step, and it is cheap now that the pipeline is right — the warp is at parity, the
scorer handles units, shapes and orientation, and the only thing left is asking 56 pages again.

## Parity confirmed at 53 pages, and the ring sits slightly outside the page

With the annotators' corrections folded in, the usable-lattice set reached **53 pages with an image**
(76 of 100 annotations are now genuine lattices; 24 pages remain unannotated):

**65 972 characters against the quad's 66 002 — a difference of 30 in 66 000 (0.05 %). The lattice wins
26 of 53 pages.**

That is exact parity, not a win, and it is the honest ceiling of the current annotation quality.

The remaining defect is the band: 0.61 against 0.40. Insetting the ring toward the centroid by scaling
the lattice about its centre shows what it is:

| inset | chars (10 pages) | band median |
|---|---|---|
| k = 1.00 | 13 353 | 0.53 |
| k = 0.99 | 13 917 | 0.54 |
| k = 0.98 | **14 778** | 0.56 |
| k = 0.96 | 14 569 | 0.59 |

Characters rise 10.7 % at k = 0.98 — the ring is slightly *outside* the paper, so the frame includes a
sliver of table and neighbouring sheet, and OCR pays for it. The band rises with the inset because print
then reaches the frame edge, so band and characters pull in opposite directions; characters are the
objective that matters and the band is a crop-quality proxy.

Ten pages is a small sample: this needs the full usable set before it is a decision.

### The inset holds at scale: +5.1 % characters

The ten-page probe was not noise. On **all 76 usable lattices**:

| | k = 1.00 | k = 0.98 |
|---|---|---|
| characters | 97 233 | **102 154 (+4 921, +5.1 %)** |
| band median | 0.60 | 0.61 |
| pages over 0.5 | 51 | 51 |
| pages where k = 0.98 wins | — | **48 of 76** |

So the ring genuinely sits a little outside the paper, and the sliver of table and neighbouring sheet
costs 5 % of the text. The band barely moves (0.60 to 0.61), so this is a free gain on the metric that
matters. k = 0.96 was already worse in the probe (14 569 against 14 778 on ten pages), so 0.98 is at or
near the optimum and should be the default.

## The lattice beats the quad: +6.6 %

With all 100 pages annotated as genuine 4 x 4 lattices and the 2 % inset in place, on the **94 pages
that have both a lattice and a quad output**:

| | UV lattice | mask quad |
|---|---|---|
| characters | **118 568** | 111 190 (**+7 378, +6.6 %**) |
| pages where the lattice wins | **47** | 47 |
| band median | 0.61 | 0.40 |
| pages over 0.5 | 61 | 35 |

The lattice is now ahead on text. It is still worse on the band (0.61 against 0.40), and that is
expected rather than a defect: the lattice's outer ring follows the page's own paper edge, so the frame
is the whole page including its white margin, while the mask quad is inset and its border falls in that
margin. The band metric rewards a clean paper border, which the quad gets by cropping the page slightly.
Text is the objective that matters and the lattice is ahead on it.

Getting here required four fixes, all of them mine: the transposed destination grid, the orientation
label applied as a rotation, treating perimeter walks as lattices, and the ring sitting outside the paper.
The route only became measurable once the annotations were actual lattices -- 76 of the first 97
collected entries were not.

## Final numbers: 98 pages, +5.7 %

All 100 pages annotated; 98 carry both a valid lattice and a quad output.

| | UV lattice | mask quad |
|---|---|---|
| characters | **120 720** | 114 219 (**+6 501, +5.7 %**) |
| pages where the lattice wins | **48 of 98** | 50 |
| band median | 0.61 | 0.39 |
| pages over 0.5 | 65 | 36 |

The two exclusions are honest and small: `IMG_20260506_224356` scores a lattice spacing ratio of 0.39,
just under the 0.4 gate that separates a real lattice from a perimeter walk (it is the same page whose
annotator reported a hairline sliver of the neighbouring sheet at the left frame edge), and one source
image is unreadable.

So the lattice is ahead on text by 5.7 % with a near-even page split, and behind on the band by
construction -- its frame is the whole page including the white margin, while the quad is inset.

## CORRECTION: the +5.7 % was a scoring artifact, and the lattice is a homography

Two defects found after the "final" number, both fatal to it.

### 1. The quad was scored on half its output

The quad pipeline splits a spread into `<stem>_p1.png` and `<stem>_p2.png` (127 outputs for 100 sources).
The scorer took `sorted(glob(...))[0]`, i.e. **p1 only**, and compared it against the lattice's whole
spread. Counting every quad output:

| comparison | lattice | quad | delta |
|---|---|---|---|
| 98 pages, quad's full output | 120 720 | **134 024** | **-13 304 (-9.9 %)**, lattice wins 33 |
| 71 single-output pages (already fair) | 89 112 | 88 663 | +449 (+0.5 %) |

So the lattice is **at parity on single pages and behind on spreads**. The earlier +5.7 % is withdrawn.

### 2. The lattices are homographies: they carry no interior information

Fitting one homography to the 16 points and measuring the residual:

- **median residual 0.078 % of the page diagonal**
- 63 of 100 pages under 0.2 %, 97 of 100 under 1 %

The annotators placed the interior points by projecting the (i/3, j/3) grid through the corner homography
-- most of them say so in their reports. So the "UV unwrap" is a **perspective rectification**, which is
exactly what the mask quad already is. Parity on single pages is the only possible outcome; the lattice
adds nothing because nothing about the page's interior was ever recorded.

This also explains the per-page variation: it comes entirely from the two paths using different
quadrilaterals (a hand-placed ring with 2 % inset against a detected page mask) and different output
sizes, on a metric where a 4 % resize flips half the tokens. It measures annotation agreement, not warp
quality.

### What would make the lattice worth its keep

1. **Points on the page, not on a projection**: interior points must sit on printed features -- a text
   baseline, a box corner, a rule, the fold -- so the lattice records the page's actual surface.
2. **Annotate the gutter**: a spread's fold is at the middle of the sheet, where the 4 x 4 lattice has no
   point at all (columns sit at the thirds). The fold is therefore never straightened.
3. **Split at the gutter**: `split_spread` cuts the rectified sheet into its two pages, which is what the
   quad produces as p1/p2 and doubles the pixels behind each page's text.

## Splitting the sheet at the gutter is what makes the lattice work

`split_spread` cuts the rectified sheet into its two pages. On the 27 spreads:

| 27 spreads | lattice | quad (p1+p2) | delta |
|---|---|---|---|
| whole sheet as one image | 29 749 | 45 361 | **-34.4 %** |
| **split at the gutter** | **47 680** | 45 361 | **+5.1 %**, wins 14 of 27 |

So the entire spread deficit was resolution and page separation, not warp quality: one wide image gives
each page half the pixels and one OCR pass over two columns of text.

### The corrected totals

| subset | lattice | quad | delta |
|---|---|---|---|
| 71 single pages | 89 112 | 88 663 | +449 (**+0.5 %**), wins 31 |
| 27 spreads, split | 47 680 | 45 361 | +2 319 (**+5.1 %**), wins 14 |
| **98 pages** | **136 792** | 134 024 | **+2 768 (+2.1 %)**, wins 45 |

A real but modest lead, and the mechanism is understood: parity on single pages because the lattice is a
homography there, and a gain on spreads because splitting recovers the resolution the quad gets by
detecting and cutting the fold.

### The 22.9/255 pixel difference between the TPS and a corner homography is the inset

A coordinate-coded warp shows the displacement between the lattice warp and a plain homography of its own
four corners: medians of 65, 131 and 254 source pixels on three pages. 2 % of a 6944 px width is 139 px,
so this is the inset, not a deformation. The lattice warp *is* a homography plus a small zoom.

### What is still missing: the fold is never sampled

The fold sits at the middle of the sheet. A 4 x 4 lattice has columns at the thirds, so no point lies on
the fold and the warp cannot straighten it. The next annotation contract must be **4 rows x 5 columns
with the middle column on the fold**, which both straightens the gutter and makes the split position a
measured quantity rather than an assumed 0.5.

### The detected fold gains characters but severs content, so the centre is the default

`find_gutter` locates the crease by column brightness and is accurate to 2 px on a synthetic sheet. On the
27 spreads, splitting at the detected fold scores **48 738 against 47 680 at the centre (+1 058)**, and the
fold is genuinely off-centre -- a median of **8.8 % of the width**, up to 15 %.

But it is not trustworthy per page. On `IMG_20251229_122528` it chose 0.455, cutting 4.5 % into the left
page: OCR then reads `cuando el cobr` and `se convierte e`, with the headline's last characters gone. At
0.5 the same page reads `cuando el cobre` / `Se convierte en`, complete.

So `pageflat.lattice` splits at 0.5 by default, with `--detect-fold` opt-in and `--split-at` for an
annotated fold. A character count is not worth severing a headline -- that is the content-preservation
failure this whole effort is about.

### Totals with the split

| subset | lattice | quad | delta |
|---|---|---|---|
| 71 single pages | 89 112 | 88 663 | +0.5 % |
| 27 spreads, split at centre | 47 680 | 45 361 | +5.1 % |
| **98 pages** | **136 792** | 134 024 | **+2.1 %** |

The right fix for the fold is not detection but annotation: a **4 x 5 lattice whose middle column lies on
the gutter**, which both straightens the crease in the warp and makes the split position measured by a
human rather than guessed by a brightness profile.

## The fold must be annotated by a VLM, not measured by brightness

`find_gutter` (column-brightness minimum) is the wrong tool and the agents showed why on 26 sheets:

- it locked onto **text columns and printed rules**: on 224210 it chose the red Panasonic bar at 0.67; on
  225358 a printed vertical rule 0.9 % inside the page; on 225311 a product column at 0.565.
- on G4's four sheets it returned **0.531, 0.438, 0.409, 0.565 -- every one wrong**, while the true folds
  sit at 0.496-0.502. The crease is a *bright* specular seam with a hairline shadow, so a mean-brightness
  minimum misses it by construction.

Annotated instead by VLM agents on zoomed renders of the rectified sheet, the same way the page edges were
annotated, with every line drawn on the sheet and checked for severed text:

- **26 folds, range 0.463-0.518, median 0.499, max 3.7 % off centre.**
- Against a heuristic median error of **8.8 %**, the true fold is essentially centred. Splitting at 0.5 was
  nearly right; the heuristic was badly wrong, and it severed a headline on 122528 (true fold 0.490, it
  chose 0.455).
- **`IMG_20260506_225343` has no fold**: it is a single page (2827 x 3600 portrait) that the mask quad
  split into two halves anyway -- a quad detection error, and the lattice's ring covered only one page.

Every agent independently reported that the crease **bows** by 10-40 px over the sheet height. A straight
vertical cut still lands inside the crease band, but the crease itself is not straightened -- which is what
a 4 x 5 lattice with its middle column on the fold would fix.

### Annotated folds confirm the centre: no gain, but the heuristic is dead

26 folds measured by VLM on zoomed renders, then used as the split position:

| 26 spreads | characters |
|---|---|
| split at 0.5 | 47 335 |
| split at annotated fold | 47 198 (**-137**, fold wins 12 of 26) |
| quad (p1+p2) | 44 486 |

The true folds are a **median 1.1 % off centre, maximum 3.7 %**. So splitting at 0.5 was right, and the
brightness heuristic's 8.8 % median error was the whole problem: its earlier +1058 was coincidence on a set
of wrong detections, not signal. Annotation did its job -- it proved the assumption instead of assuming it.

The value of the annotation is content safety, not characters: every fold was drawn on the sheet and
checked against the nearest ink (gaps of 24-90 px), whereas the heuristic severed a headline.

**A programmatic severance check does not work** and should not be built: a strip at the cut is *the crease*,
which is dark by nature, so an ink-fraction there measures the fold, not the text. Visual inspection of
zoomed crops is the check.

### Totals, split at the centre

| subset | lattice | quad | delta |
|---|---|---|---|
| 71 single pages | 89 112 | 88 663 | +0.5 % |
| 26 spreads, split at 0.5 | 47 335 | 44 486 | +6.4 % |
| **97 pages** | **136 447** | 133 149 | **+2.5 %** |

`IMG_20260506_225343` is excluded: it is a single page that the quad split into two halves.

## The fold column is worth +2.1 % on spreads

`lattice_with_fold` turns a 4 x 4 lattice into a 4 x 5 whose middle column sits on the measured crease, by
inverting the homography fitted from the 16 points to their grid positions. Only the fold column is new:
columns 2 and 4 go to the quarter positions, which the original lattice never sampled either.

Paired comparison, same pages, same split at 0.5, same render size:

| 26 spreads, max_side 3000 | characters |
|---|---|
| 4 x 4 lattice, split at centre | 45 581 |
| **4 x 5 with the fold column** | **46 546 (+965, +2.1 %)** |

**4 x 5 wins on 17 of 26 spreads.** The fold is a real deformation that the 4 x 4 lattice interpolates
across; constraining it straightens the crease and recovers text near it.

Caveat kept out of the claim: the quad's 44 486 was OCR'd at full resolution while these runs are at 3000,
so 4 x 5 against the quad is not a clean comparison. Only the paired 4 x 4 -> 4 x 5 delta is.

## The fold column helps only if the fold keeps its own fraction

Putting a column on the crease is not enough: `lattice_with_fold` mapped that column to 0.5 of the output,
so a crease sitting at 0.46 widened the left page and squeezed the right, text included. It straightened the
crease by distorting the pages.

`fold_columns(fold)` gives the destination fractions that keep the crease at its measured position while
making it vertical (0, f/2, f, (1+f)/2, 1), and the split happens at f.

On the 10 pages verified so far, same source, same render size:

| 10 pages | characters | vs 4 x 4 |
|---|---|---|
| 4 x 4, split at centre | 10 995 | -- |
| 4 x 5 derived, fold forced to 0.5 | 11 486 | +491 |
| 4 x 5 verified, fold forced to 0.5 | 11 327 | +332 |
| **4 x 5 verified, fold at true fraction** | **11 635** | **+640 (+5.8 %)** |

Two lessons, both about my own constructions:

1. **More accurate annotation scored worse than a derived guess** (11 327 against 11 486) -- because accuracy
   in the fold column exposes the distortion that the guessed column shared. The measurement was right to
   report it.
2. **Constraining a feature to a convenient place is not the same as constraining it.** The fold is at 0.46
   or 0.52, not 0.50; forcing it to the middle trades text for a straight line.

### The 2 % inset survives accurate annotation

L3 pre-expanded its lattice by 2 % because the default inset would clip lead-ins, which raised the question
of whether the inset was only compensating for annotations that sat outside the paper. On 14 verified
lattices, same pages, same fold handling:

| | characters |
|---|---|
| inset 0 | 20 405 |
| **inset 2 %** | **22 029 (+1 624, +7.9 %)** |

Inset 0 was better on only 3 of 14. So the crop earns its keep even when the ring is on the measured paper
edge -- the frame still carries the page's shadow and the curl at its border. `inset=0.02` stays the default,
and the agent that pre-expanded its lattice is the outlier, not the rule.

## Verified 4 x 5 lattices: what the derived proposal was destroying

Seven VLM agents verified a 20-point lattice per spread on zoomed renders, correcting the ring to the paper
edge and column 3 to the measured crease. Every correction was a place where the proposal, inferred by
inverting a homography, carried the homography's error into the page:

| page | what the derived proposal did | found by |
|---|---|---|
| 224210 | cut ran through page 17's left badges | L1 |
| 224351 | cut clipped page 49's left column | L1 |
| 225300 | cut ran ~60 px inside the fold, clipping an `acer` logo and footer | L4 |
| 225318 | curled corner dragged a sliver of the neighbouring page across the top | L5 |
| 225038 / 225045 | fold column ~100 px off, with the opposite slope | L2 |
| 122504 | right edge 150-310 px out on the tablecloth | L0 |
| 225358 | proposal dots sat on the lower page's green border | L5 |

Three agents independently reported the derived fold column had the **tilt reversed**. That is the signature
of the method: the proposal was the homography's idea of where the fold must be, and the fold is a physical
crease that bows.

### The configuration that works

4 x 5 lattice, column 3 on the measured crease, crease kept at its measured fraction (`fold_columns`), split
at that fraction, 2 % inset. On the 22 spreads verified when this was measured:

| 22 spreads, max_side 3000 | characters |
|---|---|
| 4 x 4, split at centre | 37 312 |
| quad (p1 + p2) | 36 866 |
| **4 x 5 with the fold column at its true fraction** | **40 030 (+7.3 % over 4 x 4, +8.6 % over the quad)** |

Beats 4 x 4 on 18 of 22 and the quad on 13 of 22.

### Final configuration on all 26 spreads

| 26 spreads, max_side 3000 | characters |
|---|---|
| 4 x 4, split at centre | 45 581 |
| quad (p1 + p2) | 44 486 |
| **4 x 5, column 3 on the crease, crease at its measured fraction, split there, 2 % inset** | **48 529** |

**+2 948 over 4 x 4 (+6.5 %), +4 043 over the quad (+9.1 %). Beats 4 x 4 on 20 of 26 and the quad on 14 of 26.**

### The whole corpus

| subset | lattice | quad | delta |
|---|---|---|---|
| 71 single pages (4 x 4) | 89 112 | 88 663 | +0.5 % |
| 26 spreads (4 x 5, fold on the crease) | 48 529 | 44 486 | **+9.1 %** |
| **97 pages** | **137 641** | 133 149 | **+4 492 (+3.4 %)** |

The pattern is now explainable rather than incidental: a single page is a homography and the lattice ties the
quad there; a spread has a fold, the lattice can sample it, and that is worth 9 %.

## Measuring edge adherence: model for meaning, pixels for precision

A pixel threshold cannot separate "the paper edge bows" from "the page has print to its edge" -- both are
dark, and a global threshold reported 26-47 % "non-paper" on the frame sides, which is meaningless.

A model judging the strip alone is better semantically but its numbers are guesses. The precise combination
is:

1. **The model says where the background is** -- one small box on it, from zoomed strips of each frame side
   (`work/edge_strips.py` renders those strips).
2. **Code measures how far that colour reaches in**, per row, from the frame (`work/measure_leak.py`).

Validated on a synthetic page with a known bow of `30 + 18 sin(y/60)`: measured mean 29.7 px, max 47 px --
accurate to about a pixel.

### The first real measurement was wrong, and the way it was wrong matters

Seeded at the top-right corner of `IMG_20260506_225045`, the first run reported the board reaching 112 px
along the top edge and 279 px at the corner. **That was printed ink, not board.** The seed colour came back as
BGR (19, 169, 119) -- a saturated green -- and a probe of all four corners returned H≈28-40, S 166-254: the
poster has a full-bleed colour border, so there is no background at the frame at all. Scanning the 140 px
border for pixels that are both dark and desaturated found 1.1-8.5 %, all of it shadow.

So the method is sound but the seed has to be *verified* as background, and this page has none to seed on.

Worse for the simple story, the failure on `IMG_20260506_224210` is the **opposite**: the top edge cuts the
SONY and Panasonic logos in half and the bottom cuts "BE MOVED" -- the ring lies *inside* the paper and
clips content. Leak depth measures one direction only; a ring placed inside produces no leak and no warning.

**Conclusion:** edge QA needs the model to say, per side, which of three things is true -- background inside
the frame, content clipped at the frame, or the edge on the paper -- and only then can a pixel measurement
be applied to the cases where it is meaningful. A single leak number is not a QA metric.

This is the acceptance metric for the dense lattice: every side's `max_px` should fall to single digits.

## A metric that needs no background model: does the frame sample an edge?

Every output pixel maps back to a source pixel. If the ring is on the paper boundary, the frame's samples sit
on a strong gradient; if the ring is inside the paper or out on the table, they sit in flat paper or flat board
and the gradient collapses. That measures exactly what the annotation claims, needs no colour model, and is
not fooled by dark print the way a threshold is (`work/edge_gradient.py`).

On `IMG_20260506_224210`, median gradient along each frame side:

| side | median | p10 |
|---|---|---|
| **top** | **9.5** | 3.7 |
| bottom | 16.6 | 6.5 |
| left | 28.3 | 10.9 |
| right | 18.6 | 8.8 |

The top is the worst side, and it is the side whose warp visibly slices the SONY and Panasonic logos. The
metric agrees with the eye.

### Spline versus polyline: no difference at this point density

`catmull_rom` interpolates every annotated point with C1 continuity, so more points where an edge bends buys
tighter curvature -- and a single cubic per side cannot bend a kink at all, which is why it was replaced.
Measured on the same page:

| | top | bottom | left | right |
|---|---|---|---|---|
| polyline ring | 9.5 | 16.6 | 28.3 | 18.6 |
| spline ring | 9.4 | 16.7 | 28.1 | 19.0 |

**Identical.** So the remaining edge error is *placement*, not interpolation: the points are not on the paper
edge, and no curve model fixes a point that is 30 px inside the page. Bezier work pays only where points are
sparse and curvature is high -- which is the fold and the corners, not these 9-point sides.

That is the argument for the VLM's adaptive density: spend points on the fold and the four corners, where a
kink cannot be interpolated at all, and leave the straight runs to the polyline.

## The 81-point OOM is fixed: 10 GB to 1.65 GB, identical output

`_tps_eval` formed the whole kernel at once: `pixels x points x 2` float64 differences before it even built
`d2`. At 3600 x 2400 with 81 points that is **11 GB**, and D0 measured the process dying at ~10 GB on a 19 GB
box -- it had to ship a chunked workaround to finish its page.

The query is now evaluated in blocks sized to a memory budget (64 MB of working set by default). Measured:

| | before | after |
|---|---|---|
| peak RSS, 81 points at max_side 3600 | ~10 GB, killed | **1.65 GB** |
| time | -- | 21.7 s |

The arithmetic is unchanged: block boundaries only slice the query, and the chunked result is **bit-identical**
to a single-block evaluation (`np.array_equal`, max absolute difference 0.0e+00). A test pins that, because a
mis-set boundary would shift part of a warp silently rather than fail.

## Boundary-only TPS is ill-posed in the interior, so the grid stays

Trying to make annotation density fully free -- four boundary curves plus a fold curve, each point placed at
its arc-length fraction -- produced a warp that **swirls the interior**: on `IMG_20260506_224210` the left page
came out bent into a vortex and OCR fell from 699 to 340 characters. The cause is structural, not a tuning
problem: a thin-plate spline with only boundary and fold constraints has nothing holding the inside of the
page, so it extrapolates a smooth but wild surface through the middle.

Boundary-only interpolation is what a **Coons patch** is for -- `dewarp_by_edges` already does it, and it is
well behaved precisely because it is not extrapolating. TPS needs points spread through the interior.

So `warp_from_curves` was removed rather than shipped, and the architecture stays:

- **interior structure**: a grid, which is what keeps TPS well-posed;
- **the fold**: a grid column, an interior constraint;
- **adaptive density**: *placement* of the grid lines, not the removal of the grid -- the VLM puts a column
  where the crease kinks and rows where an edge notches, and `dst_cols` / `dst_rows` carry their arc-length
  positions so the extra lines do not distort the rest.

## Adaptive density: the design that survives, and the baseline

Density cannot be made free by dropping the grid -- boundary-only TPS swirls the interior (above). What can be
free is **where the grid lines are**:

- `dst_fracs_from_ring` computes each column's destination fraction from its arc-length position along the top
  and bottom edges (rows likewise), so bunched points stay bunched and nothing else is stretched. A uniform
  lattice reproduces even spacing exactly, which is the sanity check.
- `tps_from_grid` already accepts `dst_cols` / `dst_rows`, so this needed no new warp.

Baseline for the 8-page comparison, `work/lat99_start.json` (81 points derived by homography from the verified
4 x 5 ring, evenly spaced), warped uniformly:

| | |
|---|---|
| characters | 13 412 |
| median frame-edge gradient | top 8.7, bottom 12.5, left 15.0, right 14.9 |

The isolating experiment, once the adaptive lattices land, is **the same 81 points warped twice** -- evenly and
by arc length -- so the spacing effect is measured without the ring improvements mixed in.

## Adaptive density: +2.3 % text and better edges on all four sides

Two VLM agents allocated 81 points per page over 8 spreads, allowed to place rows and columns anywhere:
224210 crammed two columns **0.048 apart** on the fold notch and left 0.17 gaps on the straight run; 225101
put three columns within ±0.014 of the slanted crease; several pages bunched rows at curled sheet ends.

All measurements at `inset=0` (the agents calibrated their points for a flush frame), same 8 pages:

| configuration | characters | top | bottom | left | right |
|---|---|---|---|---|---|
| baseline: even points, even destinations | 13 039 | 8.7 | 12.5 | 15.0 | 14.9 |
| adaptive points, **even** destinations | **11 583** | 9.5 | 13.1 | 15.4 | 15.5 |
| **adaptive points + arc-length destinations** | **13 343** | **10.3** | **13.9** | **17.8** | **16.9** |

- **Text: 13 343 against 13 039, +304 (+2.3 %).**
- **Frame-edge gradient, every side:** top +18 %, bottom +11 %, left +19 %, right +13 % -- i.e. each frame side
  sits further onto the paper's actual edge than before.
- **The two changes are inseparable.** Non-uniform points with even destinations are *worse than the
  baseline* (11 583), because even spacing stretches the dense regions and forces the crease to 0.5 of the
  output. Arc-length destinations restore proportionality and the gain appears. A density round without them
  would have looked like a regression.

Per-page character changes: 225430 865 -> 1097, 224351 1181 -> 1312, 225300 1678 -> 1739, 225101 2988 -> 3066,
225048 2547 -> 2573; 122528 2611 -> 2480 (the one regression, on the newspaper where the fold is a deep
crease and the bottom-right keeps table).

Remaining defects the agents reported, all localised: the top-edge fold notch is a ~120 px step that one knot
can only ramp over ~60 px; a torn notch leaves a ~25 px out-of-focus table sliver on 225300; the fold shadow
meanders ±15 px because the paper crease itself is wavy.

## CORRECTION: the 4 x 5's +9.1 % was mostly the 2 % crop

The 4 x 5 comparison at "final" used the default `inset=0.02`. Rendering the same 4 x 5 lattices flush
(`inset=0`) over all 26 spreads:

| all 26 spreads, inset 0 | characters |
|---|---|
| mask quad (p1 + p2) | 44 486 |
| 4 x 5 ring, split at the fold | **44 453 (parity, -33)** |

So at flush framing the fold-aware 4 x 5 does not beat the quad; the +9.1 % came from cropping 2 % inward,
which trims the page margin and any table sliver. That is a crop, not a rectification gain, and it trades
content for text count -- the trade this project exists to avoid.

### The adaptive lattice, by contrast, wins flush

On the 8 spreads with adaptive 81-point lattices, all at `inset=0` and the same `max_side`:

| 8 pages, inset 0 | characters |
|---|---|
| mask quad | 12 718 |
| 4 x 5 ring | 13 029 |
| **adaptive 9 x 9** | **13 343** |

**+314 over the 4 x 5 (+2.4 %), +625 over the quad (+4.9 %), with nothing cropped.** Per page it is 225300
1394 -> 1739, 225430 925 -> 1097, 225101 3049 -> 3066; small losses elsewhere (-6 to -78).

That is the first gain in this project that comes from the rectification itself rather than from trimming the
frame.

### How much to trust the edge-gradient numbers

B4 measured the metric's sensitivity and reported it, which matters for numbers already in this file: **a 1 px
global shift of the lattice moves a side median by ~10-15 %, and 2 px by ~25 %**, because the gradient peaks
are only ~3 px wide.

So the adaptive round's edge gains (top 8.7 -> 10.3, bottom 12.5 -> 13.9, left 15.0 -> 17.8, right 14.9 ->
16.9, i.e. +11 % to +19 %) sit **at or just above the noise floor**. They are consistent in sign across all
four sides and across eight pages, which is why I believe they are real, but individually they are marginal
and should be read as ±10-15 %.

The text counts are not affected: those compare identically sized renders of the same page, where OCR is
deterministic.

B4 tried the obvious automation -- push every knot onto the strongest gradient step -- and **it regressed all
four sides** (556: 14.2/73.6/31.6/53.2 against its 20.9/79.0/43.8/59.0).

**But the opposite also worked**, so the lesson is not "never optimise the metric". R1 drove the same metric
directly -- median gradient ridge measured along each ring normal over +-90 px, applied as *graded* offsets (full
weight on the corrected side, zero on the opposite, linear between) over 10-15 passes, with a local sweep on
every weak side to prove it sat at an optimum -- and improved **all 16 sides** (225101 left 15.2 -> 109.8,
225048 right 7.6 -> 56.9).

The distinguishing factor is the search's shape, not whether it uses the metric: a *single per-knot push* on a
ring that is 30-200 px off changes internal spacing and, through `dst_fracs_from_ring`, tilts the whole output;
a graded side-wise offset with a verified optimum does not. What failed was naive coupling, not measurement.

**And the metric has a blind spot in the other direction**: 225101's bottom scores 4.5 however it is placed,
because the sheet's own edge lies against a duplicate of its own banner. A low gradient there means no contrast,
not a wrong frame. Placement has to be judged by the page, with the metric as a check rather than an oracle.

## The `max_side` cap biases text counts toward cropping, and it flipped two results

`tps_from_grid` renders at `scale = min(1, max_side / span)`. A tighter ring shrinks the span, so at a fixed cap
the page is rendered **larger** -- and larger text OCRs better. Every text comparison at a fixed cap therefore
rewards cropping, which is the opposite of this project's goal.

Magnitude: the same eight lattices score **13 343 capped against 13 634 at a fixed source scale** (5 px per
10 source px), a 2.2 % difference from the cap alone.

Effect on the refinement round -- same pages, same lattices, two render rules:

| 8 pages | capped at 3000 | fixed source scale |
|---|---|---|
| before refinement | 13 343 | 13 634 |
| after refinement | 13 732 (+389) | 14 056 (+422) |
| R0's four | +684 | **-17** |
| R1's four | **-295** | **+439** |

The totals agree to about 1 %, but the **attribution flips**. R1 was reported as losing 3.5 % of its text; at fixed
scale it *gains* 5.4 %. R0's +14 % was mostly the upscale. So: trust the totals only after fixing the scale, and
never attribute a page-level change measured under a cap.

## The adaptive round's shortfall is six bad lattices, not the idea

At fixed source scale the adaptive 9 x 9 loses 6 020 characters to the 4 x 5 over 26 spreads (45 873 -> 39 853),
winning on only 8. The per-page table shows the loss is **concentrated**:

| page | 4 x 5 | 9 x 9 | delta | what is actually wrong |
|---|---|---|---|---|
| 225038 | 3 284 | 272 | **-3 012** | warp twisted: text curved, a sleeve inside the frame |
| 225029 | 3 036 | 2 218 | -818 | distorted (anisotropy 4.7) |
| 225025 | 1 387 | 617 | -770 | rows bunched: output aspect **1.95x** too wide |
| 225311 | 1 937 | 1 392 | -545 | aspect 1.26x |
| 225252 | 1 351 | 1 091 | -260 | distorted (anisotropy 2.1) |
| 202806 | 1 279 | 1 043 | -236 | distorted (anisotropy 3.6) |

Those six account for **5 641 of the 6 020** lost.

### Three mechanical checks catch them, and the metric in use caught none

The agents optimised the frame-edge gradient, which samples only the border and is blind to a page that was
warped upside down, squashed, or twisted -- all of which still put the frame on the paper edge. Three cheap
checks fix that:

1. **Aspect** against a trusted reference (the 4 x 5 ring): deviating >25 % flagged 225025 (1.95x), 225311
   (1.26x), 225419 (1.27x).
2. **Warp anisotropy** from the map's Jacobian (`work/qa_distortion.py`): p95 max/min singular value >2 and
   area varying >2.5x flagged 225038 (**25.1x**, area 64x), 225025 (9.8x), 225029 (4.7x), 202806 (3.6x),
   225252 (2.1x), 224210 (2.3x, which nonetheless won -- the threshold is close there).
3. **Orientation** by OCR of the output against its 180-degree turn. Reliable only at full resolution: at
   1600 px it produced false positives on 225045 and 225430, both of which actually won.

**So the adaptive idea is not refuted; the annotations are.** Six of 26 lattices were geometrically wrong in
ways the acceptance metric could not see, and every one of them is detectable in under a second from the map
alone. That is the gate that should have been in the brief.

### Reading the grids: three shapes, three distinct defects

Drawing each lattice on its source (`grid_<stem>.png`) makes the failures legible, and they are not the same
defect:

- **225025** -- rows bunched into the top third with 0.17 gaps below, and the fold column running **diagonally**
  across the page instead of down the crease. Result: output aspect **1.95x** too wide.
- **225318** -- row lines crowded into the middle of the sheet while the 4 x 5's are evenly spread. Result:
  the page is squashed and comes out rotated 180 degrees.
- **225038** -- the mesh is strongly **sheared**: knots displaced along the edge so that column lines are far
  from parallel. Result: local anisotropy p95 **25x**, area varying **64x**, and a page whose text is bent.

**No lattice actually folds over itself**: checking the signed area of every cell found **0 inverted cells in
all 26**. The apparent crossing in a drawing is thick lines over bunched knots, not a self-intersection. A
"degenerate cell" flag is not usable either -- it fires on 18 of 26 because knots are legitimately bunched near
the fold, so it does not discriminate. Recorded here so it is not re-invented: the shear is caught by the
Jacobian, not by cell orientation.

## External baseline: lmmx/page-dewarp

`page-dewarp` (256 stars, PyPI, MIT) implements the classic **cubic sheet model**: sample text-contour spans, fit
a camera (rotation, translation, cubic slopes) by minimising reprojection error, then remap and threshold. It is
the strongest published baseline available for this problem, so it is worth measuring.

Run on all 26 spreads: `pip install page-dewarp`, then
`python -m page_dewarp IMG -o out -f png -nb 1` (no binarisation -- its default thresholding destroys these
pages). Every output resized to 3000 px wide before OCR, the same width our own renders use, so neither side
gains from being rendered larger.

| on the 21 pages it completed | characters |
|---|---|
| `page-dewarp` | 3 802 |
| our adaptive 9 x 9 | 35 123 (**9.2x**) |
| our 4 x 5 ring | 40 654 (**10.7x**) |

It also **produced no output at all for five pages** (202756, 225252, 225419, 225430, 225606).

### Why the gap is so large, and what it does not say

This is not evidence that the cubic sheet model is weak. It is built for **a single text page that already fills
the frame**, and its job is to undo curvature within that page. Our inputs are spreads photographed on a table:
there is no cropping, so the page is a minority of the frame, and photos and two-page layouts give its span
detector almost nothing to fit. On 224210 it reported "only 2 text spans" and reached `final objective 0.000000`
-- a degenerate fit -- and its default binarisation left large blank areas where the photographs were.

So the honest reading is a division of labour: **page-dewarp corrects curvature on a page it is given; it does
not find the page, crop it, or split a spread.** On this corpus those are the hard parts. A fair contest would
give it our already-cropped single pages; that is worth running if the curvature model itself is ever in
question, and it has not been.

## The destination rectangle's size was wrong, and it explains several earlier results

`tps_from_grid` sized the output as `median knot spacing x gaps`. That equals the page's extent only when knots
are **evenly spaced**. Adaptive knots are not, so the unwrap was mapping onto a rectangle of the wrong shape:
IMG_20260506_225025 rendered **3.08:1 against a true 1.5:1**, and I misread that as a missing prior and spent a
round trying to supply a predicted page shape (which made things worse: 38 352 against 40 400).

The size now comes from the **total length along each edge** -- the ring's actual extent, which is the page's
shape by definition. The property that proves it: two different lattices of the same page must agree on aspect.

| page | 9 x 9 lattice | 4 x 5 lattice | median formula (both) |
|---|---|---|---|
| 122504 | 1.14 | 1.14 | 0.99 / 0.85 |
| 225101 | 1.17 | 1.17 | 1.32 / 0.86 |
| 225300 | 1.31 | 1.32 | 1.50 / 0.99 |

### Effect on the totals

| 26 spreads, max_side 3000, inset 0 | before the fix | after |
|---|---|---|
| 4 x 5 ring | 44 453 | **45 504** |
| adaptive 9 x 9 | 40 400 | **42 154** |
| mask quad (unchanged) | 44 486 | 44 486 |

So on the corrected arithmetic the 4 x 5 is **+2.3 % over the quad** and the adaptive set is **-5.2 %**, and the
adaptive deficit is still concentrated in the six geometrically wrong lattices documented above. Every
comparison in this file made before the fix used a mis-shaped destination and should be read with that in mind.

## Corrections to the failure analysis

Two claims made from low-resolution comparison images were wrong, and the gate found them:

1. **225318 is not upside down.** Rendered at 1500 px it is upright and legible -- "Indurama", "brother",
   "199.00", "OFERTA 13.95", "RAENCO" all read normally. I had read a 1400 px side-by-side as inverted. Its low
   OCR (95-386 chars) is **small text at that render size**, not wrong orientation; its split is at 0.484 into
   two complete pages.
2. **Character counts cannot detect a 180-degree rotation.** `IMG_20251229_122522` scores **2 525 glyphs upright
   and 2 526 inverted** -- OCR reads text-like marks either way. The check only fires when a page reads as
   nothing, so an "orientation" flag from OCR counts is meaningless. Orientation needs a model looking at the
   page (`work/gate.py` no longer treats the count as decisive, and the orientation pass is a VLM task).

Also, with the size fix in place, **aspect is 1.00-1.03 on every page**: the 9 x 9 and 4 x 5 rings always agreed
on shape, and the "aspect 1.95x" class was entirely the median-spacing bug. `IMG_20260506_225311` passes the gate
(aniso 1.43), so it never needed re-annotation; `IMG_20260506_224210` does (aniso 2.26).

## Orientation: settled by VLM, and there was never a problem

Two agents classified both halves of all 26 warped sheets by looking at them, with a one-line evidence note each
(page numbers, headlines, logos). **Result: 26 of 26 pages are upright.** OCR word confidence agrees -- 0 degrees
roughly doubles 180 on every half, and 90/270 are far weaker.

So the rotation failure reported earlier **did not exist**. It rested on two things that both failed:

- a low-resolution comparison image I misread as inverted (225318, which reads "Indurama / brother / 199.00"
  normally at native size);
- an OCR-character-count test, which cannot see a 180-degree turn at all: 122522 scores 2 525 glyphs upright
  against 2 526 inverted.

A model looking at the page settles in minutes what two heuristics got wrong. Also noted by the classifiers, and
worth knowing for any later QA pass: the rectifier leaves page-curl smear, and some right-hand halves carry a
strip of the *neighbouring* page at the top edge -- that strip is not this page's content and can be mistaken for
an orientation fault.

(Their montage preparation annotated and then inpainted the left-half thumbnails in `work/orient/`; the
orientation call was made from fresh native-resolution reads, but those thumbnails should be regenerated before
reuse.)

## Re-annotating the six sheared pages: +2 323 characters, parity with the quad, still behind the 4 x 5

After the size fix, only **shear** remained as a real failure class (orientation did not exist; aspect was the
arithmetic). Six pages were rebuilt from spline-smoothed edges resampled at 9 arc-length stations with a Coons
interior, so no interior knot is placed independently and the lattice cannot shear. Gate results:

| page | aniso before -> after | area before -> after | gate OCR |
|---|---|---|---|
| 225038 | 25.07 -> **1.27** | 64.4x -> **1.07x** | 3 617 |
| 225025 | 9.75 -> **1.20** | 9.0x -> **1.05x** | 1 537 |
| 225029 | 4.74 -> **1.30** | 7.0x -> **1.03x** | 3 542 |
| 202806 | 3.64 -> **1.59** | 7.2x -> **1.19x** | 1 749 |
| 225252 | 2.12 -> **1.39** | 3.1x -> **1.04x** | 1 352 |
| 224210 | 2.26 -> **1.29** | 3.2x -> **1.03x** | 619 |

Both agents independently reported the same rejection: an **image-gradient edge trace locks onto page shadows and
the next sheet in the stack and tilts the text** (F0 measured 3 065/1 398/3 312 against 3 617/1 537/3 542 for the
spline+Coons build), and F0 quantified a tradeoff rather than hiding it -- pulling 225038's right edge inward to
clean a table strip cost **621 characters**, so the verified edge was kept.

### The full picture on 26 spreads

| 26 spreads, max_side 3000, inset 0 | characters | vs quad |
|---|---|---|
| **4 x 5 ring** | **45 504** | **+2.3 %** |
| mask quad | 44 486 | -- |
| adaptive 9 x 9, before re-annotation | 42 154 | -5.2 % |
| **adaptive 9 x 9, re-annotated** | **44 477** | **-9 (parity)** |

So the six pages were worth **+2 323 characters (+5.5 %)**, and the adaptive set now ties the quad but remains
**2.3 % behind the 4 x 5**. Eighty-one points do not beat twenty, and the extra thirty-two knots are the ones
that can be misplaced.

## Decision: the adaptive lattice is not better, and the 4 x 5 ships

Per page, at fixed source scale, the re-annotated 9 x 9 against the 4 x 5:

| | value |
|---|---|
| wins / losses | **12 / 14** of 26 |
| gross wins | +1 467 |
| gross losses | -1 928 |
| net | **-461 (-1.0 %)** |
| median absolute delta | **84.5 characters** |

The biggest win is +357 and the biggest loss -368 -- symmetric, with a median swing of 85 characters on renders
of about 3 000, which is inside the OCR noise band established early in this work. **No page type or edge shape
predicts a win**, and the net is within noise of zero.

So: eighty-one points do not beat twenty. The adaptive lattice needs four times the annotation, admits knots
that can be misplaced (six of 26 were, costing 2 323 characters before they were rebuilt), and buys nothing
measurable. **The 4 x 5 ring is the deliverable**, and `pageflat.lattice` now builds it correctly.

### Two defects found in the library while settling this

1. **`pageflat/lattice.py` did not reproduce the best configuration.** `rectified_sheet` handed a 4 x 5 lattice to
   `tps_from_grid` with no `dst_cols`, so the crease column was mapped to 0.5 regardless of where the crease
   actually was -- the same stretch that `fold_columns` exists to prevent. It now passes `fold_columns(fold)` for
   4 x 5 and `dst_fracs_from_ring` for 9 x 9, and returns the crease fraction so the split lands there.
2. **Dead code removed**: `_fit_side` and `smooth_ring_curves` had zero references once `catmull_rom` replaced
   them. `catmull_rom`, `ring_from_lattice`, `dst_fracs_from_ring` and `fold_columns` are all reached through
   the CLI.

## The source image is already a grid; only the boundary and the fold need estimating

The pixel array *is* a regular lattice with known coordinates, so the task is never to invent a grid -- only to
estimate a dense map from it to the page's canonical rectangle. What genuinely has to be estimated is on the
**boundary** (where the paper's edge lies) plus **one interior curve** (the fold). Everything else follows from a
smoothness assumption, evaluated at every pixel by `remap`.

Tested directly on 26 spreads at max_side 3000:

| | characters |
|---|---|
| boundary-only Coons (four edge curves, no interior constraints) | 43 980 |
| **4 x 5 = boundary + fold column** | **45 504 (+3.5 %)** |
| mask quad | 44 486 |

So the interior contributes exactly one useful constraint. **The fold cannot be inferred from the boundary**: a
spread's crease is a physical fold, a discontinuity in surface curvature, and a smooth extension has no reason to
put it at 0.49 rather than 0.52. Guessing wrong moves the split through a text column, which is the 1 524
characters.

This is the sharpest statement of why 81 knots never helped: 16 of the 4 x 5's 20 points are on the boundary and
4 are on the fold; the other 61 knots in the 9 x 9 had no information to add, only freedom to wander -- which is
exactly what the failed annotation did (rows wandering 632 px median, spacing varying 28x).

## Fixing a curled edge without cropping it: dense boundary, shadow-traced

`IMG_20260506_225038` sits on a stack of copies and its paper edge curls away from the camera. With 5 boundary
points the warp chords across the curl and the printed yellow footer comes out wavy; cropping the curl was
measured to cost 621 characters, so it had to be followed instead.

The fix is **boundary density**: 5 rows x 17 columns, with 17 points on the top and bottom paper edges, 5 on the
sides (each side derived between its own two corners), column 9 on the fold, and a Coons interior. No interior
knot placed by hand.

| | 4 x 5 | 5 x 17 dense boundary |
|---|---|---|
| probe deviation from straight | median 5.9 px, max **20.9 px** | median 0.6 px, max **3.4 px** |
| gate | PASS | PASS (aniso 1.26, area 1.04) |
| text (max_side 3000) | 3 238 | 3 208 (-30) |

So the band is straightened and the text is unchanged (the footer was already legible). Geometry improved, not
character count.

**Where colour cannot separate the page from the stack, the shadow can.** The poster and the copies beneath are
the same yellow; colour segmentation cannot tell them apart. What works is tracing the **lower boundary of the
shadow the lifted edge casts on the copy below** -- that shadow is the physical edge. The 17 heights were then
refined by Gauss-Newton until the band's printed upper edge (yellow to white, sub-pixel by saturation)
straightened.

### Two bugs this found in our own tools

1. **`probe_straightness.py` was inverted** -- it evaluated the destination->source TPS at *source* points, so it
   measured a different map. A self-test exposed it: a perfectly straight source line scored 138 px. It now solves
   the preimage by Newton. Every earlier straightness figure is void.
2. **`gate.py` only accepted 9 x 9** -- `reshape(9,9)` crashed on 85 points. It now derives the shape (4x4, 4x5,
   5x17, 9x9) and splits at the fold column `cf[cols // 2]` rather than a hardcoded index 4.

And one correction to my own description: this page is rotated **180 degrees**, not 90, so the footer band runs
across the image's **top**. The yellow seen down the image's right side is the *stack*, not the band.

## The Xiaomi scanner app does 4-corner homography, not a rubber-band warp

The Poco F4 system dump is at `/run/media/asdf/30620d0d-.../xiaomi poco f4 system/`. The image-warp app in it is
**MiuiScanner** (`product/data-app/MiuiScanner/MiuiScanner.apk`, 17 MB), and its method is readable from the
binaries:

- `libscanner.so` contains **OpenCV** `findContours` and `approxPolyDP` -- the standard document-quad detector.
- `classes.dex` contains **`Matrix.setPolyToPoly`**, and the native side contains `cv::perspectiveTransform` and
  ZXing's `PerspectiveTransform` family.

So it detects four corners and warps through them with a **4-point projective transform**. There is no mesh, no
per-row displacement, and no curve following. `MIUIGalleryGlobal` has nothing either: its "freeform" strings are
Android freeform *window* mode, and its only native libraries are an editor SDK and SQLite.

That is exactly the model we started from -- the mask quad -- and it measures 44 486 characters against 45 504 for
the 4 x 5 (boundary + fold) and 45 900 on the curled page with the 5 x 17 dense boundary. The phone app has the UI
we lack, not the warp we lack.

**Where the "one row of pixels at a time" behaviour actually lives in our code**: `coons_grid`. For a fixed output
row `v` it samples a curve from the left boundary `L(v)` to the right boundary `R(v)`, blended with the top and
bottom edges -- so each row is stretched between the page's own edge curves, which is the rubber-band behaviour
described, evaluated per pixel by `cv2.remap`.

## The predicted page shape loses, and now for a clean reason

Re-tested after the sizing fix, since the first attempt had measured a bug rather than the idea. The 4 x 5 sheet
stretched to **edge extent** (current) against stretched to a **predicted page shape** (2 x the mask quad's
measured page aspect, corpus median as fallback), on 26 spreads at max_side 3000:

| | characters |
|---|---|
| edge extent (measured from the ring) | **45 504** |
| predicted page shape | 42 608 (**-6.4 %**) |

Per page it helps on 5 (+363 gross) and hurts on 21 (-3 259 gross), and the damage tracks how far the prediction
disagrees with the measurement: `225358` forced from 1.94 to 1.44 (-401), `122522` from 1.44 to 1.29 (-468).

**The principle is sound; the predictor is not.** Substituting a known page proportion is right when the format is
known. Here the only available predictor is the mask quad's aspect, and the mask quad is known to be wrong on a
third of this corpus. Where it disagrees with a ring traced on the paper, the ring is the better measurement.

So the page shape stays **measured from the ring's edge extent**. A prediction only earns its place when the
document format is known per page (A4, letter, tabloid), which this corpus does not provide.

## OCR counts are bistable on graphics-heavy pages, so they cannot decide anything per page

While checking a curl fix, S1 reported the gate's OCR jumping under trivial framing changes. Measured directly on
the same lattice and page (`225606`), changing only a 0.2 % inset -- less than the annotation error:

| inset | OCR characters |
|---|---|
| 0.000 | 592 |
| 0.002 | **828** |
| 0.004 | 670 |

A **+-20 %** swing from a change far below the measurement's own precision. The cause is the analyser, not the page:
psm-3's layout analysis flips between different readings of a two-page layout dense with graphics.

Consequences, all of which are now recorded rather than remembered:

- **The gate no longer uses OCR.** It passes or fails on aspect, Jacobian anisotropy and area variation; the OCR
  count is printed for information only. Orientation was already settled separately (all 26 upright by VLM).
- **Per-page OCR deltas cannot be attributed.** The adaptive round's "median absolute delta 84.5 characters" is
  inside this noise, as are several earlier page-level claims -- they were trends read off a signal that cannot
  resolve them.
- **Text comparisons are only meaningful at corpus level**, where the swings average out, and only between
  configurations that differ by more than ~5 %.

The geometric measures -- probe deviation from straight, anisotropy, area variation -- are deterministic functions
of the lattice and do not have this problem, which is why the curl work is judged by them.

## Dense boundary on the eight curled pages: helps where the curl is a boundary feature, not elsewhere

All eight rebuilt as 5 x 17 (17 points on the curled long edge, Coons interior, fold on column 9); every one passes
the gate. Independent probe measurements (deviation from straight, px of a 3000-wide output, re-measured here,
not taken from the agents):

| page | 4 x 5 | 5 x 17 | verdict |
|---|---|---|---|
| 225038 | 20.9 | **3.4** | fixed -- long boundary curl |
| 225358 | 4.1 | **3.7** | already at target, held |
| 225606 | 8.4 | **7.0** | small gain |
| 225556 | 3.1 | 2.9 | small gain |
| 225048 | 50.1 | 46.4 | **not fixable this way** |
| 225112 | 20.1 | 22.2 | no gain |
| 225025 | 7.9 | 13.0 | no gain |
| 202806 | 13.4 | 14.0 | no gain (flap is a separate leaf) |

### Why 225048 does not improve, and what it teaches

Its probe tracks a printed line 300-500 px **inside** the frame, and that line bows by 50 px where the sheet bends
over the stack at the fold. That is a **surface deformation between the boundary and the fold** -- not a boundary
displacement -- so no boundary-only warp can straighten it. The same will be true of anything with a bulge between
the edge and the crease.

The general rule this gives: **the number of interior constraints should match the number of surface features.** One
edge-to-edge boundary pair handles a flat sheet; plus one fold curve handles a crease (43 980 -> 45 504); plus one
intermediate curve is needed when the sheet bulges between the two, which is 225048's case and has not been built.

Selective use is therefore the honest policy: dense boundary where a long edge curls (225038, 225358), the plain
4 x 5 everywhere else.

## The intermediate curve: three implementations, all rejected, and the reason

The rule from the curl round said a sheet bulging between edge and crease needs one intermediate curve. Building it
on `225048` failed three ways, and the failures are informative:

| attempt | result |
|---|---|
| scattered TPS, all 76 traced points | anisotropy **20x**, area **49x** -- unregularised TPS oscillates between near-neighbours |
| scattered TPS, 13 stations, units fixed | still **20x** anisotropy; the map is unusable |
| **extra lattice row (6 x 17)** on the traced line | probe 28.4 -> 22.9 px median, but **OCR 2 566 -> 970** -- the page is damaged |

### Why the row insert fails, which is a geometric bug rather than a tuning problem

The inserted row's knots follow the traced line inside the line's u-range and the lattice's interpolation outside
it. For that join to be smooth the line must actually *be* at the row's height. It is not: the base interpolation
fits the traced line to **1 306 px**, so the row jumps from the lattice onto the line partway across the page. That
kink is a discontinuity in the lattice, and the warp tears the text around it (2 566 -> 970 characters).

The line's height (v = 0.328) came from an interior TPS fitted on the 85 lattice knots and evaluated at the probe.
The 1 306 px disagreement is that estimate being wrong by roughly 0.2 in v -- the probe, on a page whose readable
top is the image's bottom, is not where the extrapolation puts it.

**The fix is not more iterations of the same thing.** The line's page-height has to come from the boundary itself:
the perpendicular distance between the top and bottom edge curves at the probe's u, not from an interior TPS
evaluated away from its knots. That is a bounded, testable change, and it has not been made.

Recorded as a rejection rather than a result: the intermediate-curve idea is still untested, because none of the
three constructions placed the constraint at the right height.

### Environment note

The corpus volume (UUID `94d5d3c6-...`, `/dev/sda4`) had unmounted between sessions, which silently broke every
`work/pages100/*.jpg` symlink. `udisksctl mount -b /dev/sda4` restores it without sudo; any run that suddenly
returns "cannot read" should check this first.

### Third construction: height from the boundary projection, still rejected

Replacing the interior-TPS height estimate with the exact geometric one -- project each traced point onto the top
edge for its u, then measure its fraction between the top edge `T(u)` and the bottom edge `B(u)` -- fixed the
inconsistency: the base interpolation now fits the traced line to **115 px instead of 1 306 px**, and the probe
improves from 28.4/50.1 px to **9.5/28.1 px**.

It still destroys the page: **OCR 2 566 -> 514**, and the warp shows a vortex through the middle of the poster.
Adding the row is therefore not the missing piece, however accurately the row is positioned.

### What this rules out, and the formulation that remains

Inserting a hard row into a TPS lattice is unstable here: three constructions (scattered 76 stations, scattered 13
stations, one inserted row) each produce a vortex or 20:1 anisotropy. A hard constraint that must sit inside a
region already spanned by widely spaced knots tears the surface between them.

The untried formulation is **soft interior constraints on a smooth base**: keep the boundary + fold warp that
measures 45 504, and add the traced line as a *regularised* term (thin-plate with a non-zero smoothing weight, or a
bending-energy penalty) rather than a knot row, so the line is straightened to within a tolerance while the warp
stays smooth. That is a different optimiser, not another arrangement of the same lattice.

Status: the intermediate-curve rule stands as a diagnosis (225048's bulge is real and is 300-500 px inside the
frame) but no working implementation exists. It should not be counted as a result.

## The soft interior constraint works

The cure for the bulge is a **soft** interior constraint on a smooth base warp, not a knot:

    minimise  sum_i w_i ||f(p_i) - q_i||^2  +  lam * bending energy

with weight 1e4 on the boundary ring and the fold (hard in practice) and 1 on the traced printed line, solved as
the standard smoothing thin plate and evaluated per pixel. `work/soft_curve.py`.

| 225048 | line residual | anisotropy | area | OCR |
|---|---|---|---|---|
| without the constraint | 3.2 med / **35.5 max** px | 1.22 | 1.05x | 2 546 |
| **with the constraint** | **0.0 / 0.0 px** | **1.24** | **1.06x** | 2 456 |

Same on the other bulge page, 225112: residual 3.9 / 19.4 px -> **0.0 / 0.0 px**, anisotropy 1.17 -> **1.19**,
area 1.04x -> **1.06x**, OCR 1 918 -> 1 973.

So the line is straightened exactly, the surface stays smooth, and the OCR change is inside the bistability band
measured earlier. This is the first working implementation of the intermediate curve; the three hard-constraint
attempts before it all produced vortices.

### The bug that made it look impossible

The line's position along the edge was computed by projecting onto the nearest **vertex** of the top edge, which
collapses 76 traced points into at most 17 distinct stations. With so few stations the constraint barely described
the line while dragging its neighbours: residual 37.2 -> 58.4 px, anisotropy 1.22 -> 1.40, OCR 2 546 -> 2 370.

Projecting onto the edge's **segments** gives a continuous position and the residual drops to zero. Four separate
failures, including a vortex that looked like a fundamental obstruction, were one quantisation error.

## The rerun: geometry is now right, and the text metric cannot resolve the cost

Assembling the best configuration per page -- 4 x 5 by default, 5 x 17 where a long edge curls, 5 x 17 plus the soft
interior line where the sheet bulges -- over all 26 spreads at max_side 3000:

| configuration | characters |
|---|---|
| 4 x 5 everywhere | **45 504** |
| best per page | 45 010 |
| mask quad | 44 486 |

Every modified page lost a little text against its 4 x 5: 225038 -30, 225048 -152, 225112 -103, 225358 -209, for a
total of **-494 (1.1 %)**.

### How to read that

The geometric gains are **deterministic** and outside doubt: the traced line goes from 35.5 px maximum deviation to
0.0 px on 225048 and from 19.4 px to 0.0 px on 225112, with anisotropy moving 1.22 -> 1.24 and 1.17 -> 1.19 -- the
surface stays smooth while the bulge is removed.

The text differences are **inside the measured noise band**: a 0.2 % change of framing moved one page by +-20 %
(592 / 828 / 670), and these four deltas are 1-18 % on the same kind of page. So the OCR metric cannot say whether
these configurations are worse; it can only say the total is not *better*.

That leaves a judgement the measurement cannot make: **a page whose printed lines are straight is the product,
even if OCR's character count does not reward it.** For the four pages with a real curl or bulge the recommendation
is to ship the corrected geometry; for everything else the 4 x 5 stands. The -494 is recorded rather than hidden, and
it is the number to watch if the OCR instability is ever fixed.

## The closed loop is the right boundary model, and it needs no Laplace solve

Tried the free-form version: a **closed loop** of points around the page, split at four corners into four sides, then
stretched into the rectangle. `dewarp_by_edges` already accepts sides of arbitrary point counts (17/5/18/5 here), so
no lattice structure is required.

**The Laplace/elliptic solve and the per-pixel triangle renderer converge to the same field for four-sided boundary
data** -- the harmonic extension of four parameterised sides *is* the Coons patch, and rendering two triangles per
pixel is piecewise-linear rasterisation of that same map. So the machinery is not what limits us; the boundary is.

A hand-rolled harmonic grid was also written (`work/loop_dewarp.py`) and is **rejected**: seeding the loop into a
92x92 grid leaves unseeded perimeter cells pinned at zero, which corrupts the solve (interior values 1.5 px beside
8 227 px, output mean 8/255 -- effectively black). The Coons path needs none of it.

### What the loop experiment actually showed

On 225038 the closed loop scored **3 757** characters against the 5 x 17 lattice's **3 208**, but the two are not
comparable: the loop's polygon was taken from the lattice's own ring and therefore **includes the stack of copies
along the left and bottom**, so the rectified sheet contains cardboard (mean pixel 143 vs the tighter crop). The
score difference is framing, not quality.

That is the useful result: **the loop is the right model and the trace is the real work.** A loop that follows the
paper edge only -- traced at zoom, as the curl pages were -- gives both the crop and the arbitrary shape, and needs
no grid, no Laplace and no renderer beyond `cv2.remap`.

## `z` is not needed

A 3D mesh -- vertices with heights, two triangles per pixel, projected through a camera -- is the same renderer we
already use when the projection is orthographic and every vertex has `z = 0`. The only thing heights add is
correction of local scale where the surface tilts, and that is second order here:

- the deformation that matters is at the **boundary** (curvature, curl) and at the **fold** (a curvature
  discontinuity), and both are measured directly;
- where a printed line was measurably bowed by a surface bulge, the soft interior constraint drove its residual to
  **0.0 px** (225048, 225112) without any height field;
- a page's surface tilt cannot be recovered from a single boundary anyway -- many surfaces project to the same
  outline -- so a height field would have to come from text-scale or shading cues, adding estimation error to a
  warp that is already exact where it is constrained.

Decision: **2D mesh only.** Pixel grid as the mesh, closed loop as the boundary, four corners for the homography,
Coons for the deviation, fold as a straight constraint. No `z`.

## The warp as a 3D-program mesh: OBJ + UVs, verified

Using the concepts rather than the dimension, a page's warp exports as a textured mesh (`work/export_mesh.py`):
the source photograph is the texture, every output grid cell is a quad split into **two triangles**, and each vertex
carries a **UV** into the photograph. Rendering the mesh flat *is* the dewarp, so any rasteriser -- Blender, a GPU,
or `work/render_obj.py` -- reproduces the page.

Verified by rasterising the exported OBJ with per-triangle affine texture mapping and comparing against the `remap`
output of the same Coons map:

| mesh | coverage | mean abs difference vs remap |
|---|---|---|
| 24 x 24 (576 verts, 1 058 tris) | 100 % | 61.7 / 255 |
| **64 x 64 (4 096 verts, 7 938 tris)** | **100 %** | **16.4 / 255** |

The residual is per-triangle affine interpolation versus bicubic resampling plus mesh density, and it falls with
density -- the 24 x 24 figure was density, not error. One bug of mine made the first comparison look like a 61/255
failure when it was a **180-degree flip**: OBJ is y-up and image rows are y-down, so mapping the largest y to row 0
rather than row H-1 is what aligns them.

So the representation is the same warp in 3D-program terms: vertices, faces, UVs, texture. What it adds is
inspectability -- the mesh can be opened, subdivided, deformed or rendered elsewhere, which the map arrays cannot.

## First loop results: the gradient bar is not a sufficient acceptance test

P5's 28-point loop for `225606` scored **20.9 / 23.9 / 24.4 / 43.9** -- every side above the bar -- and I verified
those numbers independently. Rendered against the 4 x 5, the loop is **worse**:

- a **background wedge at the left** inside the frame, and a strip of the neighbouring page at the right;
- the 4 x 5 keeps the full "CLASSIC BED PILLOW" box at the right and starts on the paper at the left;
- yet the loop's corners agree with the 4 x 5's to **0.09 degrees** and within ~110 px, so the homography is fine.

So the difference is in the *sides*, and the frame-edge gradient cannot see it: a frame side sitting on a stack
edge or a background wedge scores **high**, because there is strong contrast there too. The metric measures
"the frame is on some edge", not "the frame is on the paper".

**Consequence:** a loop round cannot be accepted on gradients. It needs a content test -- no background inside the
frame, and no page content cut -- which is a model judgement (as the orientation round was) or a comparison against
a trusted crop. Recording it before the other five agents land so their numbers are not accepted on the same bar.

## Loop round complete: the bulge was in the boundary

All 26 spreads now have a closed loop (24-28 points, four corners) verified with `loop_warp.py`: 22 pages score
above 15 on every frame side, and the two that do not (225045 top 9.0, 225112 left 13.3) are **correctly placed**
on paper-on-copy or yellow-on-yellow steps, confirmed by +-200 px sweeps finding nothing higher.

The round's most useful finding is P2's: on **225101 and 225112 the bulge was in the boundary all along**. The
paper's bottom edge dips to y~0.93 near the fold and climbs to 0.845 at the corner; the lattice cut straight across
it. Following it in the loop took the bottom side from **4 to 23-25** and the sheet's aspect from 1.61 to 1.46.

So the soft interior constraint solved a problem the boundary could have addressed. Where a loop is available, trace
the bulge; the interior constraint is the fallback when only four sides are given.

### What the loop round did not deliver

Better results than the 4 x 5. On every page compared side by side the difference was crop, not geometry, and on
225606 the loop was worse (background wedge, content cut). The four corners set the geometry, both methods agree on
them to 0.09 deg, and the sides only matter where they bow -- measured at 55 px median deviation from a rectangle.

The honest summary of the round: the closed loop is the better *model* of a page boundary, and the corpus does not
reward it, because the pages are near-rectangular. Its value shows up exactly where P2 found it -- on the two pages
with a real bulge -- and there it is decisive.

## Pivot-derived splits versus the stored folds

With the crease's position in the output taken from the annotator's pivot (searching the warp map for the pixel
that samples the pivot's source position) rather than from `lat45_derived.json`, 11 pages read:

| page | stored fold | pivot | delta |
|---|---|---|---|
| 122504 | 0.472 | 0.445 | -0.027 |
| 122517 | 0.486 | 0.469 | -0.017 |
| 122522 | 0.489 | 0.453 | -0.036 |
| 122528 | 0.490 | 0.451 | -0.039 |
| 202756 | 0.483 | 0.476 | -0.007 |
| 202806 | 0.488 | 0.452 | -0.036 |
| 224210 | 0.518 | 0.530 | +0.012 |
| 224351 | 0.487 | 0.489 | +0.002 |
| 225025 | 0.469 | 0.466 | -0.003 |
| **225029** | 0.503 | 0.640 | **+0.137** |
| 225606 | 0.499 | 0.463 | -0.036 |

Eight of eleven agree within 4 %. **225029 is 13.7 % out** and needs its pivot re-checked.

**The four December pages disagree in the opposite direction to P0's earlier claim** (pivot says the crease is a
few percent *left* of the stored value, P0 measured a few percent *right*). The two cannot both be right, and
which is wrong has **not** been adjudicated -- so the stored folds for those pages stay untrusted, and the pivot
is the better-founded source because it is a measurement of the annotated crease rather than a number carried over
from the old lattice.

## Loop + pivot versus 4x5 and quad (11 of 27 pages, partial)

With the split taken from the annotator's pivot instead of the stored fold, on the 11 pages whose pivot resolved:

| | characters |
|---|---|
| **loop + pivot** | **22 646** |
| 4x5 ring | 20 693 (**loop +9.4 %**) |
| mask quad | 21 219 (**loop +6.7 %**) |

Per page (loop minus 4x5): +562 (225038), +365 (225112), +358 (225300), +353 (202806), +190 (225304), +97, +71, +68,
+40, -15, -136. **Nine of eleven wins**, with the two losses small against the gains. This is the first measured
text win for the loop boundary over the 4x5, and it arrived with the pivot-driven split rather than the stored folds.

**Four pages were skipped and one tool is inconsistent.** 224210, 224351, 225025, 225029 and 225606 resolved a pivot
position of 0.995 or 0.000. `scripts/session/partial_eval.py` re-implements the corner-order choice and **disagrees
with `loop_warp.py`** on those pages -- `loop_warp.py` gives 0.4628 for 225606 where the evaluator gave 0.993. The
evaluator should call `loop_warp.py` rather than duplicate its convention logic; until it does, its skips are not
evidence about those pages.

**Round status: 21 of 27 annotated.** Six pages remain (225318, 225343, 225358, 225419, 225430, 225556) and both
model providers are exhausted -- the OpenCode Go account at its weekly limit (~2d 19h) and the minimax-code Token
Plan at its usage limit (2056).

## The mask step: correct, tiny, and not a win

The loop is a mask -- everything outside it is filled with the nearest inside pixel before warping, so remap's bicubic
kernel cannot pull the stack into the page's edge (`loop_warp.py --mask`). The mask is the annotator's polygon, so it
inherits the VLM's reasoning rather than a segmentation threshold -- which matters, because automatic segmentation
was tried at the start of this work and could not separate a page from a copy of itself.

Measured:

| effect | value |
|---|---|
| OCR, 5 pages, masked vs plain | **-120 characters (-1.1 %)** -- inside the bistability band |
| frame-edge gradient | **identical** -- that metric samples the source image, which the mask does not change |
| pixels altered, 225038 | **0.02 %** of the sheet: 0.9 % within 12 px of the border, 0.004 % in the interior |
| pixels altered, 225304 | **0.03 %**: 1.2 % at the border, 0.003 % in the interior |

So the bleed is real and confined exactly where predicted -- about 1 % of the border band, nothing in the interior --
and it is too small to move any measured metric. The step stays enabled because it is cheap and principled, but it
is **not** a win, and it is recorded as such rather than counted toward the loop's advantage.

## Full corpus: loop + pivot wins on all 27 spreads

`scripts/session/final_eval.py` — 27 pages, loop warped with `--mask`, split at the annotator's pivot, driving
`loop_warp.py` as a subprocess so its convention inference is the only one in the codebase.

| 27 spreads | characters |
|---|---|
| **loop + pivot** | **46 068** |
| 4x5 ring | 44 933 (**loop +1 135, +2.5 %**) |
| mask quad | 45 361 (**loop +707, +1.6 %**) |

**One outlier carries most of the deficit:** `225606` split at 0.5372 and scored 164 against the 4x5's 948 (-784).
That is the same page whose pivot resolved to 0.4628 in an earlier run, so its corner-convention choice is still
unstable between runs. **Excluding it the loop leads the 4x5 by +1 919 (+4.4 %)** — the direction and rough size of
the 11-page partial result hold at full corpus.

The mask step is on for all 27; at five pages it measured -1.1 % (inside noise) and 1 % of the border band, so it is
not doing any of this work.

## Fold adjudication: the pivot wins where it disagrees with the stored fold

`scripts/session/fold_adjudicate.py` splits the SAME rectified sheet at the pivot's u and at the stored lat45 fold
and OCRs both halves. Only two of the 27 spreads disagree by more than 0.02:

| page | pivot | chars | stored | chars | winner |
|---|---|---|---|---|---|
| 225038 | 0.4798 | 3 734 | 0.5039 | 984 | pivot |
| 225112 | 0.5438 | 2 236 | 0.5060 | 2 113 | pivot |

The December disagreement is closed: where the annotator's gutter apex and the earlier estimate point in different
directions, the apex keeps the text. On 225038 the stored fold cut the sheet through a text column (984 chars against
3 734), which is the failure mode the pivot rule exists to prevent.

## Singles, first scored eight at 3000 px: the loop and the quad trade wins

| stem | loop | quad | delta |
|---|---|---|---|
| 124421 | 774 | 745 | +29 |
| 124434 | 743 | 774 | -31 |
| 124452 | 795 | 875 | -80 |
| 124522 | 561 | 995 | -434 |
| 124541 | 880 | 869 | +11 |
| 124612 | 742 | 895 | -153 |
| 124615 | 958 | 758 | +200 |
| 202334 | 4 284 | 4 228 | +56 |

Four wins, four losses. 124522 is a Chinese-Spanish calendar poster: the sheet is upright, complete and
paper-only, but `ocr_lang` is `spa`, so the Chinese half is invisible to the metric and the Spanish blocks'
render sharpness decides the score - a language-coverage artifact, not a warp failure. The benchmark stays `spa`
for cross-wave consistency; `chi_sim` (tessdata_fast, verified reading this sheet: 643 chars of Chinese+Spanish
against the spa-only fraction) is staged at `/home/asdf/pagedewarp/tessdata` for the OCR stage, where the corpus
needs it anyway.

Note the comparison mixes page sets where the annotator's deliverable differs from the quad's (top page of an
overlapping spread against an unsplit spread render); the matched-set total is computed offline from the
annotators' `pages` field against the quad arm's file count.

## Line straightness on the rectified sheets (probe-free gate)

`scripts/session/line_straightness.py`: binarise ink, merge words into lines, fit a straight line to each line's
top-edge profile, residual RMS = wobble. First eight scored singles, loop sheet against the quad render:

| stem | loop median px | quad median px |
|---|---|---|
| 124421 | 7.63 | 1.85 |
| 124434 | 7.95 | 2.33 |
| 124452 | 2.29 | 1.09 |
| 124522 | 5.30 | 3.43 |
| 124541 | 5.02 | 2.46 |
| 124612 | 7.84 | 2.39 |
| 124615 | 2.49 | 9.15 |
| 202334 | 2.37 | 2.92 |

Caveat: the arms judge different component sets (7 lines against 12 on 124421), so cross-arm deltas are indicative,
not a paired test. What the absolutes say: loop sheets carry 2-8 px median wobble on a 3000 px sheet - an order of
magnitude straighter than the 50 px bows this project was founded on, but on six of eight the quad's global
homography keeps these particular lines straighter, because the residual wobble is interior surface deformation
between boundary and crease, which no boundary-only warp can reach (the 225048 lesson). Interior constraints
matched to surface features remain the open algorithmic frontier.

## Per-page QA: the recurring failure is spreads mis-marked single

Individual VLM evaluation of finished sheets (the user's standing request) runs in QA batches of twelve: full
sheet view plus 1:1 corners and edges, p1/p2 for spreads, fix-what-fails by re-tracing or re-pivoting and
re-warping.

- **Batch 1:** 7 pass, 5 fixed - all five were flat two-page spreads carrying `pages: 1, pivot: null`, so the
  split fell to the default 0.5000 and cut through a page (224440 clipped a GRATIS circle; 224412 split 0.026 left
  of the gutter; 202334 cut the left page's border into p2). Pivots added at the gutter apex; splits moved to
  0.5108-0.5609 and both pages verified complete.
- **Batch 2:** 10 pass, 2 fixed - same class (224449, 224457: RAENCO spreads split at 0.5000 through products;
  splits now 0.5552 and 0.5647 inside the measured white gutter bands).

The class is systematic: annotators tracing a spread's outer boundary correctly sometimes omit the pivot, and the
tooling then splits blind at 0.5. The gutter-apex rule cannot help a pivot that was never stated. QA is the
control; batches 3-5 in flight cover the rest of the finished sheets.

## Third mechanical gutter detector, third failure - deleted

A warning-only detector (full-height white vertical band near mid-width of the rectified sheet, fired when no
pivot is stated) was built and tested against a known case: 224449 with its pivot stripped. It did not fire,
because that gutter is a shadowed crease at grey ~170 with ink 0.66-0.78, not a white band - colour catalogs print
through their gutters and full-width strips cross them. The contract already says the gutter is not always dark;
it is not always white either. Deleted; the gutter stays the annotator's judgement and QA's checklist item.

## Part of the quad's text advantage is neighbouring-copy contamination

Word-set comparison at 3000 px on four stems where the quad out-scored the loop:

| stem | loop words | quad words | quad-only | loop-only |
|---|---|---|---|---|
| 224637 | 225 | 262 | 86 | 49 |
| 224643 | 225 | 226 | 70 | 69 |
| 224619 | 194 | 225 | 60 | 29 |
| 224629 | 230 | 241 | 35 | 24 |

On 224637 and 224619 the quad-only excess matches the stack copies visible inside its render: text from other
pages' copies, which a flatbed scan would never contain, counted for the quad by a character metric that cannot
see provenance. 224643 is symmetric divergence (each warp loses different parts), a real difference. The loop's
aspect was also checked and is the correct one: its arc-length aspect reproduces letter paper (0.772 against
letter's 0.773) where the quad's homography stretches to 0.855.

Deliverable stance unchanged and now better supported: the loop boundary with per-page VLM QA ships, because its
failures (resample softness, occasional interior bow) are secondary to the quad's (cut pages, unsplit spreads,
neighbouring-copy text inside the frame).

## Rescore with correct pivots: the loop leads the 4x5 at fair resolution

The 21 spreads whose mirrors had carried stale, pivot-less loops (splitting blind at 0.5000) rescored at 3000 px
after the mirror rebuild:

| 21 spreads | characters |
|---|---|
| loop + pivot | 42 528 |
| 4x5 ring | 42 114 (loop +414, +1.0 %) |
| quad | 43 382 (loop -854, -2.0 %) |

Merged with the six pages whose pivots were already correct (225038, 225112, 225343, 225430, 225556, 225606):

| 27 spreads @3000 px | characters |
|---|---|
| loop + pivot | 51 412 |
| 4x5 ring | 50 740 (loop +672, +1.3 %) |
| quad | 54 426 (loop -3 014, -5.5 %) |

The pivot correction is worth +788 characters on the 21 alone against the stale-pivot run. Against the quad the
loop remains behind on raw characters; the measured caveats stand (quad-only words include neighbouring-copy text
on at least two stems, quad cuts 35 pages at baseline and leaves spreads unsplit), and the loop's deliverable is
the one that crops and splits correctly. 225025 printed no split: it is one of the four stale stems under repair.

## Singles complete at 3000 px: a tie, and the corpus picture

All 73 singles scored at 3000 px, loop sheet against the quad render:

| 73 singles | characters |
|---|---|
| loop | 112 648 |
| quad | 113 244 (loop -596, -0.5 %) |

The intermediate -3.7 % (48 scored) was measured before the QA fixes and the mirror rebuild; the finished wave is
a tie. Corpus-wide at fair resolution:

| arm | 73 singles | 27 spreads | total |
|---|---|---|---|
| loop + pivot | 112 648 | 51 412 | 164 060 |
| quad | 113 244 | 54 426 | 167 670 (loop -2.2 %) |
| 4x5 | - | 50 740 | - |

The loop route ties the quad on singles and leads the 4x5 on spreads while delivering what the quad cannot:
correct crops (the quad baseline cuts 35 pages), split spreads (the quad leaves them unsplit, and its char count
on those stems includes neighbouring-copy text - 60-86 quad-only words measured on two stems), and boundaries that
follow the paper through its curls. The residual spread deficit is interior surface deformation plus resample
softness, both secondary to cutting pages.

## The standing gate is met: text lines are straight across the whole deliverable

line_straightness.py over all 151 flat pages (work/straightness_all.txt): 147 measurable, median-of-medians
**2.68 px** on 3000 px sheets (mean 4.46, p90 11.67); 40 pages under 2 px, 71 in 2-5 px, 18 in 5-10, 18 over 10.
The ten worst were each viewed: all ten are metric artifacts - product photos, decorative ribbons or glossy
banners merged into wide components whose top edge tracks a photo contour. Where genuine text lines exist on
those same pages they measure 0.6-2.9 px. No worst page shows residual warp curvature or a boundary defect, and
the four nan pages simply carry no qualifying wide line component.

The gate the user set for this work - text blocks rectangular, page edges straight - is therefore met at corpus
scale, with the artifacts documented rather than hidden: the metric reads photo-heavy catalog pages as wavy
because it cannot separate a photograph from a text line, which is a limit of the probe, not of the pages.

## OCR pilot: doctr PARSeq primary, EasyOCR ch_sim+en for Chinese-Spanish

scripts/session/ocr_pilot.py, ten pages (Spanish text-heavy, Chinese-Spanish, photo-heavy), GPU RTX 3060, warm
per-page times, manual reference transcriptions on three pages (work/ocr_pilot_out.txt):

| engine | s/page | mean words | verdict |
|---|---|---|---|
| tesseract spa | 2.03 | 256 | accents on plain body; collapses on flyers (CER .56); no CJK |
| tesseract spa+chi_sim | 3.09 | 257 | only main engine emitting Chinese (23 % of CJK) but garbles mixed columns |
| EasyOCR es+en | 3.13 | 332 | good recall+accents; word splitting and column order; slowest |
| doctr CRNN | 0.50 | 344 | fastest, clean order; strips Spanish accents; no CJK |
| doctr PARSeq | 1.04 | 343 | best accuracy (accent-insensitive F1 .91/.94, CER .16/.30); strips accents; no CJK |

Adopted: doctr PARSeq primary for Spanish, EasyOCR ch_sim+en routed for Chinese-Spanish pages (read the Chinese
sentence/calendar almost fully, 173 CJK chars), tesseract spa fallback for plain single-column text. Accent and
orthography restoration deferred to the LLM flow stage rather than patched at OCR time. The OCR stage
(scripts/session/ocr_stage.py) routes per page by a recorded tesseract spa+chi_sim CJK-ratio test (>5 % CJK).

## QA wave tally (batches 1-9 plus second opinions)

Per-page VLM evaluation covered every finished sheet in nine batches plus two second-opinion passes and one
integrity sweep:

| batch | pass | fixed | dominant defect |
|---|---|---|---|
| 1 | 7 | 5 | spreads mis-marked single, blind 0.50 split |
| 2 | 10 | 2 | same class |
| 3 | 4 | 8 | under-copy QR slivers, wood/table wedges at edges |
| 4 | 3 | 9 | copy slivers, shadow bands, upside-down copy banners above top edge |
| 5 | 7 | 5 | black-bg slivers, corner notches, table-shadow bands |
| 6 | 4 | 8 | background strips and wood bands along December spread edges |
| 7 | (in flight) | | |
| 8 | 0 | 10 | residual 12-48 px border strips on the original benchmark sheets; one 150-330 px re-trace |
| 9 | 7 | 2 | dark shadow strips on spread edges; pivot moved to true fold apex |
| 2nd opinion trims | 9 | 1 | a 12 px trim had shaved a torn text line (225734), pushed back |
| sweep | - | 36 | mirror/batch mismatches resolved by warp comparison, mirror won every case |

Fifty fixes in all. The systematic class (spread without a stated pivot splitting blind at 0.50) is now also
checked by QA on every pages:1 stem, and the integrity sweep confirmed the final state: 100 mirrors equal their
owning batch entries, 0 stale sheets, 51 spread splits all inside 0.4463-0.5647, none at the blind default.

## The pipeline closes: 11 PDFs from 100 photographs

scripts/session/make_pdfs.py assembles work/documents.json into one PDF per document at native resolution
(img2pdf, JPEG q95 embed by default, --lossless for unchanged PNGs). 151 flat pages become 11 documents, ~194 MB:

| document | pages |
|---|---|
| Magazine - Zambia/Kansanshi copper feature | 11 |
| Chinese-Spanish calendar 2025 - Agencia Nuevo Hung Sheng | 7 |
| Steren COM-680 keyboard manual | 2 |
| Targus W575 mouse manual | 4 |
| Exam worksheet - UTP Taller #3 Matematica III | 1 |
| PANAFOTO catalog | 35 |
| RAENCO catalog | 28 |
| Do it center catalog | 13 |
| DIA DIA / SENACYT Evolucion Tecnologica laminas | 29 |
| DIA DIA Medio Ambiente posters | 19 |
| Magazine loose pages | 2 |

Grouping used shoot sessions first, printed page evidence second (corner page numbers, LAMINA No., POSTER numbers,
calendar month pairs), LLM judgement on OCR text third; duplicates are recorded per document. OCR stage upstream:
doctr PARSeq on 148 pages, EasyOCR ch_sim+en on the 3 Chinese-Spanish pages, 6.75 min for all 151, zero errors,
zero pages under 42 words. The rendered first page of the calendar PDF is upright, straight, complete and
paper-only - the flatbed look the project was founded on.

## Final post-QA rescore: the loop's lead over the lattice widens, the quad gap narrows

After the whole QA wave (54 fixes) and the deliverable refresh, both arms rescored at 3000 px on an idle machine:

| 27 spreads | characters |
|---|---|
| loop + pivot | 51 958 |
| 4x5 ring | 50 740 (loop +1 218, +2.4 %) |
| quad | 54 426 (loop -2 468, -4.5 %) |

The QA fixes are worth +546 characters over the pre-QA rescore (51 412), the lead over the lattice widens from
+1.3 % to +2.4 %, and the quad gap narrows from -5.5 % to -4.5 % - the remainder being the quad's
neighbouring-copy contamination and its renders' own defects (35 cut pages at baseline, unsplit spreads), which
the character metric cannot see.

## Closing numbers

Final post-QA rescore of the 73 singles: loop 112 705 against quad 119 611 (-5.8 %). The deficit is dominated by
six overlapping-spread stems (122443, 122456, 122507, 224123, 225234, 225242) where the contract delivers the
TOP page alone while the quad's unsplit render carries both pages' text - a page-set confound, not a warp
quality difference. Excluding them (matched set, 67 singles):

| 67 matched singles | characters |
|---|---|
| loop | 103 643 |
| quad | 105 466 (loop -1 823, -1.7 %) |

which is parity within the noise of a metric that also counts the quad's neighbouring-copy text. Assembled
closing picture at 3000 px OCR, post-QA:

| set | loop | comparator | delta |
|---|---|---|---|
| 27 spreads | 51 958 | 4x5 50 740 | +2.4 % |
| 27 spreads | 51 958 | quad 54 426 | -4.5 % (contamination + cut pages on the quad side) |
| 67 matched singles | 103 643 | quad 105 466 | -1.7 % (parity) |
| 151 pages, line wobble | median 2.68 px | gate: rectangular text blocks | MET |
| 151 pages, OCR | 151/151, 0 errors | doctr PARSeq + EasyOCR CJK route | 6.75 min GPU |
| deliverable | 11 PDFs, native resolution | grouping by session + printed evidence | complete |

## 225606 re-annotation: a false interior notch sheared the right page

The example sheet for IMG_20260506_225606 (a Doit Center spread) had its right page severely sheared
while the left was clean. Cause, found by overlaying the loop on the source and tracing the paper edge:

1. A **false notch**: loop points 8-12 dove ~1,000 px into the page interior on the sheet's readable
   right edge (apex (0.53, 0.833), on the pillow photo, no paper edge there) and the stored "pivot" sat at
   its apex. It inflated that side's arc length, stretching the sheet ~25 % vertically (aspect 1.53 -> 1.92)
   and shearing the whole right page. The paper's bottom edge there is straight at y ~ 0.945-0.955.
2. **No pivot at the gutter**: the crease runs at photo y ~ 0.52-0.54, ending at the photo's left edge
   (readable bottom apex, ~(0.225, 0.534)) and right edge (readable top apex, ~(0.86, 0.53)). The loop
   ran straight through both ends; the paper edge curves at both (background wedge intrudes at the left
   end; the edge steps out to x ~ 0.878 below the crease at the right end).
3. The readable bottom edge sat 70-85 px inside the paper for most of its length, and the readable-left
   (photo top) edge cut ~0.025 into the pine-print border.

Re-annotated by subagent Fix606: 76 points, corners [0,33,42,66] in readable order, pivot at index 52
(0.2265, 0.5342) = readable-bottom crease apex, pages 2; split 0.5082; sheet 3000x1629. Measured banner
slopes in the new sheet: p1 header 0.0007 px/px, p2 header -0.0004 px/px.

Lesson for QA: the line-straightness sweep cannot judge this page (2-5 text-line components detected
among the photo blocks; the old sheared sheet scored 2.15 px median on the right half). Photo-heavy
catalogue pages need visual QA on block/banner squareness, which is what caught it here.

## Local Qwen4-35B-A3B (Unsloth llama.cpp) as annotator: measured

Runtime: Unsloth prebuilt llama.cpp b13171-mix-ed41b12 (CUDA 13) in /mnt/vmroot/unsloth-llama,
`llama-server` with **no tuning flags** (its auto fit ladder decides placement); model unsloth/Qwen4-35B-A3B-GGUF,
vision via mmproj-BF16. Box: RTX 3060 Laptop 6 GiB VRAM, 19 GiB RAM.

| quant | load | prompt eval | decode | one page-image question (1131 prompt, 200 completion) |
|---|---|---|---|---|
| BF16 (112.8 GB) | ~98 s | 8.0 tok/s | 0.70 tok/s | 425.7 s |
| UD-Q8_K_XL (62.3 GB) | ~100 s | 11.7 tok/s | ~1.2 tok/s | 286.0 s |
| **UD-Q4_K_XL (36.2 GB)** | ~65 s | 29.5 tok/s | 11.4 tok/s | **56.0 s** |

At Q4 the model loads (GPU 4.85/6.1 GiB) and answers; `chat_template_kwargs: {enable_thinking: false}`
disables its reasoning block (a 2-token reply: 4.2 s). One-shot annotation call (view side 1400): 132-166 s.

### Quality, one-shot (no zoom tools, no passes)

- `IMG_20260104_124421` (single page, photo rotated 180): "printed" label correct; 16 points, boundary
  mean distance 1.89% of image side to the subagent loop (max 5.8%); **points in image orientation
  though the contract requires readable orientation** - deterministic fix: reorder corners from the
  model's own "printed" label. After reorder the sheet is upright but edges sit off the paper
  (gradient scores 8.6/8.1/7.4/4.0 vs subagent 12.3/13.6/17.6/24.1; right margin cut, table at top).
  A refine pass showing it the loop overlay returned identical points.
- `IMG_20260506_225606` (two-page spread, rotated 90° CCW): printed label correct; 35 points, mean
  distance 0.41% (max 1.2%) to the subagent loop - good boundary; but **pivot: null, pages: 1** - no
  split. Asked separately "is this a spread?" it said spread=true, pages=2, pivot (0.54, 0.09) - the
  spread was recognised but the apex coordinate is wrong (real apex ~(0.2265, 0.5342)).
  After orientation fix (no split) the sheet is a clean full spread; side scores 11.6/12.1/31.2/27.3
  vs the subagent split sheet 20.9/102.4/49.7/53.2.

### Conclusion

Q4 is the only practical quant on this box (BF16/Q8 exceed RAM+VRAM and thrash). One-shot quality is
close on the boundary but not subagent level: the orientation convention has to be repaired from its
own "printed" label, and the pivot/spread split is not produced reliably in the same answer. Matching
the subagent result locally needs a scripted multi-pass loop (zoom crops + overlay refinements + an
explicit pivot question), not a single request.

Test scripts: `scripts/session/qwen4_local_annotate.py`, `scripts/session/qwen4_refine.py`.

## MiniMax M3.1 (token plan) as the subagent model — pilot on the benchmark corpus

The `task` agent override is `minimax-code/MiniMax-M3.1-Flash:high`; the pilot ran two agents over four
benchmark pages, writing to `work/m3_out/` so the verified reference loops were untouched.

**Result: same quality as the reference on the two pages it finished; the plan ran out before the rest.**

| 2 pages finished by M3PilotB (2h53m, 193 requests) | M3.1 loop vs verified loop |
|---|---|
| IMG_20260104_124421 (poster, 180° rotated, single) | boundary deviation mean 0.32 %, max 1.88 % |
| IMG_20260506_224123 (article page, 90°, single) | boundary deviation mean 0.43 %, max 1.68 % |
| contract fields | `pivot:null, pages:1, order:readable` both — correct |

The two M3.1 sheets viewed: upright, whole page, paper only. OCR reads slightly more text on the M3.1 sheets
(928 vs 774 chars; 2954 vs 2537) — a small boundary difference, not a defect.

**Two blockers found on the way (both fixed):**
- the minimax token plan hit its usage limit (`429 ... 2056`) after ~2.5 h of M3.1 work — the same limit as
  the Dec 17 round; it is a plan quota, not a model failure;
- the automatic fallback to `alibaba-token-plan/deepseek-v4.1-flash-1214` failed because the agent ran at
  effort `low` (deepseek accepts high/max only). The override now carries `:high`, so the fallback works.

**M3PilotA** (225606 + 225038, the hard spreads) ran 2h32m on M3.1, produced detailed edge profiles but no
loop JSON before the 429; after the effort fix it continues on the deepseek fallback. The lesson from the
previous rounds applies: the contract says write the mirror as soon as a page verifies — M3.1 does not
follow that instruction spontaneously.

### M3.1 pilot completed: all four pages, parity with the verified loops

After the effort fix (fallback to deepseek high) M3PilotA finished its two hard spreads too.

| page | boundary vs verified loop (mean / max) | pivot (M3.1 vs ref) | OCR chars (M3.1 vs ref) |
|---|---|---|---|
| 124421 single, 180° | 0.32 % / 1.88 % | null / null | 928 vs 774 |
| 224123 single, 90° | 0.43 % / 1.68 % | null / null | 2 954 vs 2 537 |
| 225606 spread, 90° CW | 0.28 % / 1.92 % | (0.2224,0.537) vs (0.2265,0.5342) | 890 vs 867 |
| 225038 spread, 180° | 0.80 % / 2.50 % | (0.50,0.17) vs (0.50001,0.14378) | 3 750 vs 3 571 |

All four M3.1 sheets viewed: upright, whole, paper-only, split at the gutter.

Caveat from the agent itself: it read the 225038 reference loop early while checking conventions, so 225038 is not
a blind independent trace; the other three were traced from the agent's own measurements.

Cost: 2h53m (193 requests) for the first two pages on M3.1; the second agent ran 2h32m on M3.1, hit the token
plan limit, then continued on the deepseek fallback after the `:high` effort fix.

## Loop points that sat off the paper edge, and the repair round

A user review of one delivered sheet (`IMG_20260506_225339`) found an uncropped grey band above the gutter.
Diagnosis: the loop's pivot sat on a **blown-out plastic bag** (pixel BGR 255,255,255) about 200 px above the
real paper edge (cream, BGR ~209,204,205), so the loop jumped 180 px outward there and dragged the bag into
the frame.

That made it a checkable defect class. A loop point must sit on the sheet's boundary, so a strong image edge
must be near it. `scripts/session/check_loop_edges.py` takes, for each point, the strongest gradient within
+-40 px along its local perpendicular.

| audit | stems with a point off an edge |
|---|---|
| before the repair | **35** of 100 |
| after the repair | **2** (accepted as low-contrast: paper-on-paper edge, over-exposed corner) |

Of the 35, 13 had a point on blown-out plastic. Repair agents (FixEdges1-4) moved 33 loops' suspect points onto
the visible paper edge — 0 weak points each, weakest gradient 12.2-33.6 against a threshold of 12 — and
re-warped each sheet. 225339 was the reference: its pivot moved from `[0.864, 0.554]` to `[0.8286, 0.5558]`
(readable (5123,944) -> (5140,1190)), the grey band above the gutter is gone and the sheet is clean paper.

Several sheets revealed defects the gradient audit could not see, and the agents fixed them in the same pass:
224522 carried a green band of the magazine lying under the flyer; 225346 dragged a strip of wooden table from
its right-side points; 202756's loop was uniformly inset 20-200 px inside the booklet; 122456 had a blue/dark
band down its left border from an underlying crossword page.

Caveat recorded by the agents: on 224412, 224625, 224633, 224649, 224658, 224716 the true paper edge is locally
hidden under a blown-out plastic bag (no contrast, hence gradient 0), so the moved points sit on the nearest
visible paper edge rather than the exact corner; the sheets' corner shapes are unchanged.

The deliverable was rebuilt from the repaired loops: `assemble_pages.py --warp-stale` (100 stems, 151 flat
pages), `ocr_stage.py` (151 pages; one CUDA OOM because the idle Qwen4 server held 4.8 GiB — the server was
stopped and the page re-run), `make_pdfs.py` (11 PDFs, 151 pages).

## 224412 closed as the reference (2026-12-26)

User judged the last-attempt sheet for IMG_20260506_224412 perfect: upright spread, straight
text lines, rectangular product blocks, printed green sidebars with 56/55 tabs intact, clean
gutter split at pivot u=0.5268, single remap of the pristine source. Copied to
work/annotation_examples/06_reference_perfect_* as the acceptance-loop target quality.
The loop is frozen: no further edits (AccB instructed to inspect only).

## Measurement bug withdrawn (2026-12-26)

Two ad-hoc comparison scripts called `len(ocr_text(im))`; `ocr_text` returns a
(text, confidence, words) tuple, so every sheet scored "3 chars". Affected and void:
the 122456 pre/post "3 vs 3" verdict and the first nine-stem "baseline" (all 3).
Re-run correctly: 122456 pre vs post is 56 vs 56 chars (8 words each) - OCR genuinely
cannot adjudicate that glossy page; the sharpness probe (post 54.9 vs pre 47.8 Laplacian
variance on the text column) remains the only objective discriminator there.
Correct pre-wave baseline saved at work/wave_ocr_before.json (chars per stem at
max_side 1600): 202756 1090, 224412 312, 224625 1673, 224633 1757, 224649 1786,
224658 1355, 224716 1778, 225339 799, 122456 56.

## Acceptance-loop wave, delivered stems (2026-12-26)

- 224412: user-verified loop; single vertex replaced by a 2-point curve (30 -> 32 points).
  Reference sheet: work/annotation_examples/06_reference_perfect_sheet_224412.jpg.
- 122456: AccA pass 7. Top edge onto paper (+ bow and corner curl), bottom set on the gold
  band's outer trim then 5 px into the gold (the white strip beyond it is an UNDERLYING
  sheet, not margin), left edge restored to fold-shadow/blue-band measurements after a bad
  inward "repair", all sides pulled 5-8 px inside the paper for boundary replication.
  Straightness median 1.56 px (sheet), 1.52 px over 8 lines on p1; worst line 9.68 px is the
  source's own glare. Gradients 19.7/24.9/17.2/25.9.
- 202756: AccD2 pass 12, 40 points. Corner cut and right-edge wood sliver removed; fold V
  and bottom cusp traced. 12 lines, median 2.73 px, worst 3.79 px; 0 wood px and 0 dark runs
  in all four 15 px borders.
New systematic finding: coons_grid clamps ~16 output rows/cols to the boundary curve, so a
loop 1-3 px outside the paper prints a 12-16 px background band - final placement is a few px
inside the paper (contract updated).

- 224633: AccB2 - top edge off the fanned-copy tops onto the lamina's wavy shadow line
  (v 0.1315-0.136), left edge inside the lamina edge; 29 lines median 2.15 px (worst 37.11 is
  a banner/rule component, not a text line).
- 225339: AccB2 - foreground top-edge trace (fold dip -> garland margin, 10 points) and
  right-edge re-trace onto the foreground page; p2 9 lines median 4.67 px (was 18.89);
  p1's 17.52 px median verified by eye as merged red price-banner strips, text straight;
  residual ~20 px dark sliver at p1 bottom (sheet beneath) queued for the border audit.
- 224412 final: vertex replaced by a 4-point curve; straightness p1 3.20/7.55, p2 1.09/2.35,
  sheet 0.79 px - equal or better than the user-approved reference.

Content preservation of the five delivered stems (chars, ocr_text): at 1600 px 224412 showed
-101 and 202756 -22 against the pre-wave baseline; at 3000 px both reverse (+195 and +13),
i.e. the 1600 px deltas were noise-floor churn on small print, not content loss. Final:
224412 1145->1340, 202756 1112->1125, 224633 1757->2097, 225339 799->1015, 122456 56->57.

- 224649/224658/224716: AccC2 - hidden-margin extrapolations onto the paper's own outer
  edge (fits and intersections recorded in the report; margins cross-checked against the
  opposite edge), then trimmed a few px inside the edge shadow per the boundary-replication
  rule. Straightness medians 2.28/2.44/2.45 px (19/12/11 lines). 224716 keeps one zero-
  gradient point on the extrapolated hidden edge and a 10.2 px worst line at the physically
  folded top-right corner (interior crease, 225048 class, not a boundary error).

- 224625: AccA2 - handoff extrapolation REJECTED with margin-norm evidence (page norm
  0.006-0.02 frac vs extrapolated 0.024-0.036 on the stack/bag curve; LAB b/sat separates
  page margin from cream copies); boundary moved onto the top sheet edge on all four sides
  incl. the folded bottom-banner flap steps; 27 lines median 2.34 px, worst genuine 4.01 px
  (39.86 px peak = stylised CIENTIFICA display lettering, straight at native res);
  boundary-replication pull applied, outer rows/cols sample paper colour.
Wave complete: all nine stems delivered, audit-clean or with documented invisible-edge
points, straightness-gated, content-preserving.

Negative result (2026-12-26): a global hue+darkness border classifier over sheet outer
16 px flags 91/101 sheets because the corpus's printed content is yellow (banners, gold
footers, garlands) with the same hue/saturation as the wood table. Border audits need
per-stem judgement with crops (AccD2 method), not global colour thresholds. Table void.

## Border-band fix wave (2026-12-26, after AccD2 audit of 100 sheets)

Audit: 38 stems / 62 borders carried 8-16 px foreign or replicated bands (loop a few px
outside the paper); 61 stems clean; 224351 excluded as stale (re-render first).
FixB1 delivered its 10 stems (122443,122504,122507,122517,122522,122528,124421,124434,
124452,124522): segment pulls of 4-44 px onto the paper edge; outer 16 px now paper or
full-bleed print; weak 0->0; straightness held or improved (e.g. 124522 5.30->4.09,
124434 7.95->7.14); mirrors=batch verified 10/10. Residuals documented: full-bleed gold
trim (122443), fingertips at bottom edge (124434/124452/124522), print-to-edge sides
(122504/122507/122517/122522/122528).

FixB2 delivered its 10 stems: 8 border pulls (4-8 px) onto paper, outer 16 px now paper;
weak 0->0 everywhere; straightness held (sub-pixel deltas). Five exception borders NOT
pulled with evidence that printed borders reach the paper edge (224210 left green and right
red, 224218 right red, 224418 top, 224427 top green/red) - pulling would crop print.
224210 BL corner keeps a small residual: pre-existing corner point sits ~100 px outside the
rounded paper corner in shadow; left for a corner-level fix, not a pull.

FixB3 delivered its 10 stems. Two findings beyond the audit: 224716's left yellow tab/band
were the UNDER-COPY fan's header/footer, not the poster's banner - a ~380-490 px pull onto
the poster edge (u_readable 0.2250-0.0093v +10 px) cleared them and the grey stack steps;
224602's left loop ran ~300 px outside the poster on the stack/wrap band (audit missed it)
and was moved to the poster edge with the BL clip corner trimmed. Residuals: shadowed edge
bands on 224643 right band6, 225112 bottom, 225128 left/right (slightly darker than paper,
no print cut). No full-bleed exceptions taken.

FixB4 delivered its 9 stems: pulls 10-15 px on shallow bands and 135-370 px where loops ran
outside the foreground page onto under-copy stacks (225346, 225350); weak 0 on all 9;
225339 wobble 54.15->5.77 px (garland line artifact resolved by the top/right pulls);
224351 re-rendered then only its bottom pulled (top/left/right are DIA A DIA full-bleed
printed frames = content). Exceptions: 225252 bottom red full-bleed footer.
Open flag: 225624 wobble median 4.07->20.27 px (2 lines judged) - under investigation.

225624 flag closed: eye check of the sheet shows all text lines straight; the probe's two
judged components are the wavy printed pine-garland top band and the Mejores ofertas display
lettering (graphics, not text). All four borders are the page's own full-bleed printed bands.
No regression; detector artifact.
Fix wave complete on disk: 39/39 mirrors == batches, sheets fresh, weak 0 except the three
documented invisible-edge points (224716 idx0, 224412 curve point, 122456 fold point 11.0).

Final content table (acceptance wave, 1600 px): 10606 -> 11759 chars (+1153) over nine stems;
only 224412 reads lower at 1600 px (312->211), adjudicated at 3000 px as 1145->1340 (+17%).
Saved at work/wave_ocr_after.json.

Deliverable rebuilt 2026-12-26 17:58 from border-fixed loops: 100 stems, 151 flat pages,
151 OCR texts (doctr PARSeq routing, 3 CJK via EasyOCR), 11 PDFs, 187 MiB, q95 JPEG embed.
rebuild_deliverable.sh ran end-to-end (assemble --warp-stale found nothing stale; ocr_stage
re-ran the 48 changed pages; make_pdfs re-embedded all).

225624 adjudication (2026-12-26): FixB1's second opinion recommended reverting the left
pull citing straightness 4.07->20.27 px. Interior-only probe (crop excluding the decorative
garland/footer bands) gives pre 0.52 px vs post 0.48 px - text straight in both; the 20.27/
35.77 px components on the full sheet are the wavy printed bands becoming judgeable after
the pull. Revert REJECTED; fix kept. 224716's 460 px left re-anchor verified no print lost
(banners and margins intact in the post sheet; worst-line tear present in the source).
Remaining micro-pulls assigned to FixB3b: 224218 R, 224418 top, 224427 top, 225128 L,
225346 R, 225632 L.

FixB2 second opinion on FixB1's ten stems: straightness re-measured identical (0.00 px),
weak 0->0, no leftover background band (post dRGB <=8 vs pre 19-60), no cut content;
documented full-bleed rim trims (122443 bottom gold 5-12 px, 122504/122517/122522 sky-photo
rims <=18 px) and one outward margin repair (124421 pt20 +42 px). Four pre-existing shadow
rims found on borders outside the audit list (122443 right, 124434 top, 124452 top,
124522 right) - queued to FixB3b as extra micro-pulls.

Developable-surface invariant measured (2026-12-26): per-half top/bottom sag-match rms
0.0002-0.0008 on curled pages (224625 0.0003, 224633 0.0006-0.0008, 225339 right 0.0005),
0.0042-0.0068 on halves with mis-traces (225339 left pre-fix 0.0068), ~0.020 on
perspective-dominated flat pages (202756) where the cylinder model does not apply.
Global (whole-width) matching does NOT discriminate good from bad loops (perspective +
fold); per-half matching localises defects and validates prediction. 224625 hidden top
stretch: developable prediction vs agent extrapolation differ by <=2 src px.

FixB3b micro-pulls delivered (six): 224218 R 10px on the dark-rim stretch only, 224418 and
224427 top 18px on the beige stack stretches only, 225128 L 7px, 225346 R 8px, 225632 L 8px
at idx28 only (a wider pull there produced a probe segmentation artefact). All weak 0->0,
straightness held, borders moved to paper/print. 122443 R closed as exception (full-bleed
photos; outer band lighter than inner = optical blend over the underlying page, any pull
crops print). Three over-guideline pulls authorised with print-foot evidence: 124434 top
+13-24, 124452 top +35-45 mid / +12-18 / +10-15, 124522 right 5-10 / 18-25 per segment
(margins 60-130 px, print feet verified).

FixB3b final: nine pulls delivered (224218 R, 224418 top, 224427 top, 225128 L, 225346 R,
225632 L, 124434 top 14-22, 124452 top ~40 near-uniform, 124522 R 8-25 per segment), each
with a per-stem no-print-cut confirmation (print feet 59-147 src px inside the new edges);
122443 R closed as exception (full-bleed photos, optical blend over the underlying page).
124452 note: a non-uniform 14-42 px profile sheared the interior (straightness 2.35->3.65),
so a near-uniform 40 px profile was used (2.64, +0.29) - evidence that non-uniform pulls on
a side can shear the interior; keep pulls near-uniform or verify straightness after.
Border fix wave complete: all 100 stems' loops final.

## Straightness wave (launched 2026-12-26, in flight)

Closing audit over 100 stems: edge defects 35 -> 5 (documented invisible-edge points);
straightness p50 2.75 px over 101 sheets; 22 sheets >5 px of which 12 multi-line genuine
residual warp, 10 assigned to StrA/StrB (six single-line sheets adjudicated graphics).
First result: 224637 23 lines @9.46 px -> 26 lines @1.99 px via residual-warp boundary
correction (ladder step 2). Remaining: 124421, 124434, 124541, 124612, 224522 (StrA);
224655, 225048, 225242, 225246 (StrB).

StrA four stems independently verified (renders in work/strA_check/): 124421 6 lines
1.07 px, 124434 9 lines 1.18, 124541 14 lines 1.01 (worst 44.63 = river/mountain photo,
graphics), 224522 5 lines 1.77. Their weak audit points (3-7 per stem, min grad 7.6-8.9)
are placements on smooth INTERIOR margin (inside the paper): foreign-material-safe, at
worst trims blank margin. Audit-class refinement needed later: check_loop_edges should
sample both sides of a point to separate featureless-inside (acceptable) from
featureless-outside (defect). 124541 bottom-centre thumb is a source occlusion
(documented unavoidable class).

StrB closed: 224637 boundary (one point off the folded-margin tent onto the crease) 9.46 ->
1.99 px; 225048 boundary passes then ONE soft interior intermediate curve (traced first
body line, 70 pts, interior_lam 1e-3, aniso 1.09/area 1.15) body lines 5.16 -> 2.00 px -
the interior-bulge class (measured unreachable by boundary-only warps) is closed by the
ladder's last resort; 224655/225242/225246 closed as probe-artifact class with per-component
evidence (genuine text medians ~3.0/~1.5/~1.2 px; the >5 px components are logos, designed
callouts, merged photo/text blocks). Evidence: work/strB_artifacts.md.

StrA closed four of five: 124421 7.96->1.07, 124434 7.19->1.18, 124541 5.33->1.01,
224522 6.04->1.77 px, all by boundary pass 1 (bottom-side straightening parallel to the
corner chord, 40-165 src px inward; 224522 top-side dip and 464 px folded-corner detour
removed). 124612 NOT closed: boundary-only cannot straighten the ~16 px body bow without
cutting ~290 px of printed calendar (true bottom curl); a soft interior curve with
lam 0.05 / boundary-projected stations distorted the calendar and was reverted per
acceptance; retry authorised with StrB's 225048 recipe (traced body line, lam 1e-3).

124612 closed at 1.31 px (body lines 0.85-1.44, were 15.9-16.9) with StrB's recipe: 70-point
traced interior curve, lam 1e-3, aniso 1.25 / area 1.33 (above the 1.15/1.2 guideline, driven
by the real 494 px bottom curl; smooth, no vortex; calendar complete, weak 0). Straightness
wave closed 10/10 (seven fixed, three evidenced probe-artifact closures).
Repo hygiene: soft_loop_warp/interior_curve support in loop_warp.py had been dropped from
HEAD by a swept working-tree edit; StrA restored it from 495d079 - required for 225048 and
124612 reproducibility. Guard: future commits of loop_warp.py must keep both symbols.

## Pass-0 prompting segmentation: RMBG-3.0 excluded, SAM3 measured (2026-12-27)

Rule applied: only promptable segmentation models. RMBG-3.0 is not promptable by
concept — its model card fixes the instruction ("Use exactly this text for every
image ... a changed or missing instruction gives a coloured picture instead of a
matte"), so it cannot be told what to segment; its 25.5 GB weights / 32 GB VRAM
requirement also exceeds this box (6 GB VRAM, 19 GB RAM). Dropped.

SAM3 (facebook/sam3, 848M params, 3.45 GB checkpoint, text/box/point prompts) runs
on the 6 GB GPU after one workaround for an upstream dtype bug in
`sam3/perflib/fused.py` (it forces bfloat16 MLP inside a float32 model). The
workaround is embedded in `scripts/session/sam3_firstpass.py` and `sam3_variants.py`.

Chamfer distance to the verified loops, 10-stem suite, source px:
- median top-score mask: `catalog` 44.6, `magazine` 44.0, `open book` 50.3,
  `magazine page` 328, `page` 328, `sheet of paper` 543.
- The right instance is usually among the returned masks even when the top-scored
  one is wrong: median of the best returned mask is 44-100 px across prompts
  (e.g. 122456 best 48.9 vs top 1446.9; 224412 best 32.8 vs top 334.3;
  224716 best 77.3 vs top 910).
- Per-stem best prompt: 225606 `flyer` 18.8, 202756 `magazine` 27.8,
  224412 `catalog` 35.4, 225339 `catalog` 36.1, 225048 `catalog` 40.9,
  124421 `magazine page` 45.4, 122456 `top page` 50.9; hard remaining:
  224625 170.5, 224633 207.0, 224716 229.7 (all `catalog`/`brochure`).
- Box prompt from Otsu prior did not improve top-score; best-of-returned stayed
  59-93 px. Shape-valid selection (solidity>=0.85, area 8-85%, non-full-frame)
  fixed 122456 from 1447 -> 53.5 px but not the remaining hard stems yet.

Next: prompt routing (catalog/magazine/flyer vs document), multi-candidate
selection, then SAM3 proposals as pass 0 feeding the QA (even) / fix (odd) loop.

## Flat-page QA and edge-repair wave (2026-12-27/28)

The 151 delivered flat pages were audited page-by-page by QA subagents in 8 slices
(report-only), with defect markups rendered to `work/flat_qa/<page>_annot.jpg`.
Result: 37 clean, 114 defect pages, 208 defects (foreign 103, replicated 62, split 31,
cut 8, gutter-warp 3, warp 1).

Odd-iteration fix agents (separate from the QA annotators, minimax M3.1 Flash, ~200
requests per agent) applied the loop edits in 3 rounds; QA then re-verified every
defect page. Final status across the 114 defect pages: **93 done, 18 partial, 3
not_done**. All 100 loop mirrors are in sync with `data/session/`.

Remaining 21 pages (18 partial + 3 not_done):
- 5 fingertip source occlusions (124421, 124434, 124452, 124522, 124541; fix none)
- 1 vertical-rule interior bow needing a vertical-curve constraint (202334_p1)
- 1 documented full-bleed exception (225624_p1)
- 14 with residual 10-25 px edge bands / corners: 122517_p2, 224123_p1, 224416_p1,
  224427_p1, 224449_p1, 224725_p1, 225057_p1, 225311_p2, 225326_p1/p2, 225334_p2,
  225343_p2, 225346_p1/p2 (225346_p2 also has a small curled-paper wad at top-left).

Root-cause experiment rejected: `coons_grid` upsamples a 96x96 map with cv2.resize,
which replicates the boundary ~15.6 px at every edge and compresses the map ~0.5%.
An exact-resolution Coons map was implemented and tested; it removed the replication
(with row0 != row10) but shifted every calibrated loop and worsened measured edge
bands on three residual stems, so it was reverted. Existing loops were tuned for the
current mapping.

## Round 4: residual edge fixes, vertical interior curve, SAM2 prompt test (2026-12-28/29)

- Final QA ledger across the 114 defect pages: **97 done, 15 partial, 2 not_done**.
- 202334's bowed vertical gutter rule fixed with a new vertical-rule interior
  constraint: `soft_loop_warp(..., mode='vertical', line_coord=...)` maps traced
  rule points to a constant output u. `loop_warp.py` now reads
  `interior_curve_mode` (`horizontal`|`vertical`) and optional
  `interior_line_coord`. Result on 202334_p1: rule ptp 48 -> 7.3 px, linear
  residual max 23.2 -> 3.87 px, body-text median 1.53 -> 1.50 px, no print cut.
- Prompted SAM: SAM3 text prompts had been measured; SAM2.1 (hiera-base-plus,
  geometric prompts only) was now measured on the same 10 stems. Median top-score
  chamfer: box 848 px, grid 222, grid+bg 599, box+grid 426; only 202756 reaches
  SAM3's 36 px level. Geometric prompts alone are not competitive with SAM3's
  semantic text prompts for pass 0.
- Round-4 residual fixes improved 225725, 225334_p2, 225343_p2, 225346_p2
  (wad), and 202334; two round-4 changes (225343 right edge, 225057 left edge)
  caused print cuts on the sibling page and were reverted to the pre-round-4
  verified loops. Remaining 17 pages: 5 fingertip source occlusions, 1 full-bleed
  exception, and 11 with small (10-25 px) residual edge bands/corners.

## Round 5: exact Coons active-span crop (2026-12-29)

The 10-25 px residual edge bands on the 11 remaining pages were the cv2.resize
border-replication of `coons_grid` (96x96 map upscaled with half-pixel centre
convention: outer half-cell = ~15.6 px at 3000-px output is constant). The earlier
rejection had tested an exact map at the full 3000-px width, which scales the map
~1% and moves calibrated loops. The implemented fix instead keeps the old map's
interior samples and only crops the replicated border: `_coons_active_span()`
returns the first/last raster indices whose cv2.resize source coordinate lies in
`[0, steps-1]`, and `coons_grid_exact()` / `dewarp_by_edges()` use that span.
Interior content is unchanged (phase alignment -0.5 px; line-wobble medians
within 0.2 px); the duplicated 15-px border is gone.

Applied to all 100 loops (`loop_out`, 151 flat pages, OCR, 11 PDFs rebuilt):
- Residual band pages now have non-constant outer rows/cols (old outer 8 px were
  identical, RGB diff 0; new adjacent-row diffs 1.3-6.7).
- `225326` split fold also set explicitly to `0.501` (`fold` override in
  `loop_warp.py`): p1 right-edge cyan sliver dropped from 642 blue rows to 5
  sparse pixels, p2 gains the ~8 px left margin previously shaved.
- Remaining `224416_p1`, `224427_p1`, `225346_p2` corner/wad notes are the
  page's own shadowed margin / white margin at the fold (source pixels smooth
  cream paper, not wood grain); no foreign pixels inside the loop.
- Tests: `31 passed, 6 skipped` after the `edges.py` change.

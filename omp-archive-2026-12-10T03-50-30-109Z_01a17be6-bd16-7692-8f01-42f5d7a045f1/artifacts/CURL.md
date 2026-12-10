Done. `work/lat85_225038.json` written and verified.

## Result

| | before (`lat81_f0`) | after (`lat85_225038`) |
|---|---|---|
| probe max dev (3000-wide out) | **22.6 px** (median 6.3) | **3.4 px** (median 0.6) |
| gate | PASS (aspect 1.00, aniso 1.27, area 1.07) | **PASS** (aspect 1.01, aniso 1.26, area 1.04, ocr 3917/3574) |
| band OCR (bottom 12 %, unsplit) | 62 chars | 65 chars |
| whole-page OCR | 3617 | 3917 |

`{"IMG_20260506_225038": {"points": [85], "split_at": 0.49965, "probe_before_px": 22.6, "probe_after_px": 3.4, "gate": {...}, "passes": 5, "note": "..."}}`

Construction: 5×17; row 1 on the flat bottom edge, **row 5 on the curled paper edge** (17 traced points), columns 1/17 resampled on the page sides, column 9 snapped to the fold (x 4552→4562), all interior knots Coons, no interior point placed by hand.

## Two things you need to know

1. **`probe_straightness.py` was inverted** — it evaluated the fitted *dst→source* TPS at the probe's *source* points, so it reported a different map. Self-test: a perfectly straight source line (a lattice's own edge row) scored 138 px. It now solves the preimage `G(p)=q` by Newton. Both numbers above come from the corrected tool; the old one would have printed lat81 = 50.7 px and an unrelated value for mine.
2. **`gate.py` only accepted 9×9** (`reshape(9,9)` → crash on 85 points). Added `grid_shape(n)` (5×17 / 9×9 / 4×5 / 4×4) and made it split the spread at `cf[cols//2]`, so the fold column is used instead of hardcoded index 4. 81- and 20-point lattices behave exactly as before.

## Where the curled edge actually is

Not the image's right side: the page is rotated 180° in the photo, so the **footer band runs across the image's top**. The warp built with row 1 = image bottom comes out upright and readable (gate ocr 3917 vs 3574 rotated), and its bottom edge — the footer band — is lattice row 5 at source y 986…1473 (image top). What runs down the image's right side is the *stack* (copies' yellow band edges) plus the DIA DIA masthead, and the folded newspaper covers the source's left end (x 900–2500), which is why the probe covers x 2900–7700 (77 % of the page width) and row 5 there is a smooth extrapolation.

The edge was traced as the **lower boundary of the shadow the lifted edge casts on the copy below** (colour alone cannot separate poster from copies — both are the same yellow), then moved ≤22 px by Gauss-Newton on the 17 heights so the band's printed upper edge (yellow→white, sub-pixel by saturation) straightens. A first lattice that used one shared y-vector for both side corners silently pulled row 5 up to 244 px off the paper — that version warped the stack in and is discarded (this is why `curl_build85.py` now derives each side edge between its own two corners).

Visual: footer band straight and level, slogan and URLs intact, **no stack below the band**; the only remaining sliver is ~35 px of the copies along the readable-right edge, inherited from the `lat45_verified` side annotation (x=897 vs paper ≈1000), not from this change.

Trace/optimizer kept at `work/curl_build85.py`, `work/curl_opt.py`, `work/curl_eval.py` (reproduces the warp + both metrics).
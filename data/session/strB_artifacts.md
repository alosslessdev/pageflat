# StrB — graphics/display exclusion evidence (probe-artifact closure)

Probe: `scripts/session/line_straightness.py` on the rendered sheet; components verified by native-resolution zoom
of each judged line (`work/StrB_tmp/lines_*`). "Genuine" = body/caption/price text on paper; display/graphic
components are named below.

| stem | raw probe (lines / median) | excluded judged components (verified by zoom) | genuine text lines measured | genuine median |
|---|---|---|---|---|
| 224655 | 7 / 5.90 px | `EVOLUCIÓN TECNOLÓGICA` masthead logo (rms 6.88); tilted designed callout box "Desde los comienzos..." (rms 8.43); medieval-painting photo + curved rule (rms 8.02); one 3-line merged paragraph block (rms 5.90) which splits into 3 visual lines 2.46 / 2.72 / 2.72 | right column 2.14–3.56 px; left column 3.26–4.53 px; yellow masthead band is display (not judged) | ~3.0 px |
| 225242 | 4 / 8.09 px | top garland/trim band (rms 0.00, depth-0 boundary); `SONY` giant logo (rms 2.41); 3-line TV description merged with PhotoShare/USB icon boxes + red price (rms 13.77); 32" TV/speaker product photo block with glow (rms 44.02) | TV description text block, PS3 bundle caption, prices/feature lists: 0.19–3.70 px (visual split; most 0.8–2.5) | ~1.5 px |
| 225246 | 4 / 13.27 px | row of four product-screen photographs + yellow band (rms 36.47); right-top panel text merged with price/icon block (rms 23.58); small yellow-box text lines are genuine (rms 1.41, 2.96) | yellow-box feature text, right-panel headings/body, left-page converter text: 0.71–3.24 px (visual split; median 1.21) | ~1.2 px |

All three sheets: `check_loop_edges.py` weak 0 (min grad ≥ 12), all four sheet borders are paper (no dark table/stack
bands; bottom "dark" on 225242/225246 is the printed maroon Christmas/Pioneer footer banner, verified complete),
no printed content cut. No loop change was made for these three stems.

## 224637 (fixed)
- Raw probe 23 / 9.46 px -> 26 / 1.99 px after pulling point 2 off the pale folded-back margin peak
  (0.5503,0.8924) onto the fold crease (0.44,0.8439). The boundary tent skewed the whole interior
  (EVOLUCIÓN logo slope -11.9 deg, body/right-box lines curved). Judged genuine text visual lines now
  0.56–3.21 px (median 1.77); excluded: `FERIA CIENTÍFICA DEL INGENIO 2012` display title and the yellow
  SENACYT banner display (merged multi-row top profiles, rms 31–37 despite being straight/horizontal).
- weak 0, min grad 14.2.

## 225048 (fixed, boundary + interior curve)
- Raw probe 8 / 6.62 px; judged left-page body visual lines median 5.16 px (4 lines 5.0–6.4 px, bow up in middle).
- Boundary passes 1–2: left edge below readable y~0.66 sat on wood/black (p22–p25), BL corner p22 at
  (0.157,0.8035) vs paper corner (0.168,0.800); bottom-right p15/p16 10–17 src px below the yellow edge;
  right edge p9–p15 pulled 0.004 inward off the edge-shadow/neighbour sliver. After pass 1: weak 0, min grad 22.1,
  borders clean; bow unchanged (median 3.78 visual, lines still 5.0–6.4) -> proves interior bulge, not edge error.
- Interior curve (ONE): traced top profile of the first body line "Los paisajes que parecen tener el mismo
  aspecto dia tras dia..." (70 points, readable x 0.15–0.50, y~0.228; original-image fractions in the mirror's
  `interior_curve`), rendered by `loop_warp.py` `soft_loop_warp` with `interior_lam` 1e-3.
  Result: raw probe 8 / 3.64 px; judged body visual lines 0.84–3.66 px, median 2.00 px; aniso 1.09, area 1.15
  (surface smooth, no tear); weak 0.

# Final refined loop-edge audit (100 mirrors)

Tool: `scripts/session/check_loop_edges.py` (refined classifier, 2026-12-26).

Rule per loop point: strongest gradient on both sides along the local perpendicular (inside vs outside, oriented from the polygon signed area) within +-40 px; if >= 12 -> `ok`. If featureless on both sides, compare point / inside / outside Lab colour against the page paper colour (median brighter interior pixels): continuous with paper -> `inside-margin` (acceptable, not weak); differs by >30 Lab -> `defect` (weak).

**Summary**: 100 mirrors audited — **3 defect stems / 3 defect points**; 5 inside-margin stems / 16 points (acceptable, not counted); 92 stems clean.

## Defect list

| stem | pts | defect pts | defect indices | worst point | worst idx | min grad | class | why (verified) |
|---|---:|---:|---|---|---:|---:|---|---|
| IMG_20260506_224412 | 33 | 1 | [2] | (779,4901) | 2 | 0.0 | **defect** | featureless pure-white blown-out bag/over-exposed corner (point L~255 vs page paper L~202); true paper edge hidden under bag |
| IMG_20260506_224716 | 31 | 1 | [0] | (5389,8259) | 0 | 0.0 | **defect** | featureless pure-white blown-out bag/over-exposed corner (point L~255 vs page paper L~203); true paper edge hidden under bag |
| IMG_20260506_224719 | 27 | 1 | [0] | (5764,8258) | 0 | 10.0 | **defect** | featureless blown-out white corner (point L~252 vs page paper L~196; outside white bag/glare, paper shadow ~100 px inside) |

## Inside-margin points (acceptable, NOT counted as weak)

| stem | margin pts | indices |
|---|---:|---|
| IMG_20251229_122456 | 1 | [22] |
| IMG_20260104_124421 | 4 | [11, 12, 14, 16] |
| IMG_20260104_124434 | 3 | [27, 28, 32] |
| IMG_20260104_124541 | 7 | [14, 15, 16, 20, 21, 22, 23] |
| IMG_20260506_224625 | 1 | [2] |

## Verification of the classifier change

- StrA weak stems reclassified to `inside-margin` (weak 0): `IMG_20260104_124421` (4 pts), `IMG_20260104_124434` (3 pts), `IMG_20260104_124541` (7 pts); `IMG_20260104_124612` and `IMG_20260506_224522` remain clean (ok).
- Known true defect — bag pivot on `IMG_20260506_225339`: the file at commit `39fcfdf` in this repo is already the repaired loop (pivot moved from `[0.864, 0.554]` to `[0.8286, 0.5558]`; see docs/RESULTS.md) and classifies clean (min grad 14.0, ok). The pre-repair bag-pivot loop is commit `8831eb2` (pivot `[0.864, 0.554]`, pixel BGR 255,255,255): it classifies **1 defect** at idx 6 (min grad 4.5, class `defect`), as required.
- JSON detail: `work/final_audit_refined.json`.

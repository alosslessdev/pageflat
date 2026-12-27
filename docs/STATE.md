# STATE 2026-12-26 (acceptance-loop wave)

## Goal in force
User-mandated: subagents iterate annotation passes until the FINISHED SHEET has all text
lines straight/horizontal and image blocks rectangular, paper only, nothing cut. Corrections
are EDGE adjustments first (foreground page uncropped, nothing foreign inside); interior
constraint curves only for the 225048 bulge class (measured unreachable by boundary warps).
Second strategy: residual-warp-driven edge correction (sheet's wobble profile localises the
boundary error). Contract: docs/ANNOTATION.md (sections: Acceptance loop, Residual-warp...,
Boundary replication...).

## Wave board (nine stems)
DELIVERED (mirror final, loop_out render fresh, data/session synced, RESULTS recorded):
- 224412 curve fix (30->32 pts); user-approved reference; straightness p1 3.20 p2 1.09 sheet 0.79; OCR 1145->1340 @3000px.
- 122456 AccA pass 7; straightness 1.56 px; gradients 19.7/24.9/17.2/25.9; OCR 56->57 (glossy, OCR-blind).
- 202756 AccD2 pass 12, 40 pts; 12 lines 2.73 px; 0 wood px borders; OCR 1112->1125 @3000px.
- 224633 AccB2; 29 lines 2.15 px; OCR +340.
- 225339 AccB2; p2 4.67 px (was 18.89); p1 17.52 = merged price-banner artifact (eye-verified straight); residual ~20px dark sliver p1 bottom queued for border audit; OCR +216.
- 224649 AccC2; 19 lines 2.28 px; OCR +159.
- 224658 AccC2; 12 lines 2.44 px; OCR +353.
- 224716 AccC2; 11 lines 2.45 px; one 0-grad point on extrapolated hidden edge; 10.2 px worst line = interior fold (225048 class); OCR -14 (noise).
IN FLIGHT:
- AccA2 -> 224625 (handoff: top edge vs fanned cream stack; bag x0.64-0.90; extrapolation ~18px short unverified; worst line 37px points at left/right sides; margin cross-check + zoom verify required before shipping).
- AccD2 -> border audit of ALL 100 loop_out sheets (background colour + coons replicated bands), report-only to work/border_audit.md; fixes need my authorisation per stem.
FIX WAVE (launched after border audit, 39 stems, disjoint ownership):
- FixB1: 122443,122504,122507,122517,122522,122528,124421,124434,124452,124522
- FixB2: 124541,124612,124615,224210,224218,224416,224418,224427,224505,224512
- FixB3: 224547,224551,224559,224602,224643,224716,225038,225045,225112,225128
- FixB4: 225252,225339,225346,225350,225358,225606,225624,225632,224351(re-render first)
Method: pull only affected border segments inward until outer 16px sample paper; exceptions
for full-bleed print (never crop); re-warp --mask into work/loop_out; batch loops_FixB*.json.
Audit: work/border_audit.md (38 stems/62 borders; hue-only classifier VOID, see RESULTS).

## Border fix wave: COMPLETE on disk (2026-12-26)
Audit (AccD2): 38 stems/62 borders with 8-16px foreign/replicated bands; 61 clean; 224351
stale->re-rendered. FixB1-4 fixed all 39 owned stems (mirrors==batches, sheets fresh,
weak 0 except documented invisible-edge points 224716 idx0 / 224412 curve pt / 122456 fold
11.0). Exceptions with evidence (print reaches paper edge, NOT pulled): 224210 L+R, 224218 R,
224418 top, 224427 top, 225252 bottom. Deep pulls: 225346/225350 (135-370px under-copy),
224716 left (~400px under-copy fan), 224602 left (~300px, audit-missed). 225624 20.27px
wobble = detector artifact (garland band + display lettering), eye-verified straight.
Content: acceptance wave 10606->11759 chars; 224412 at 3000px 1145->1340.
IN FLIGHT: FixB1 + FixB2 cross second-opinions (read-only) -> work/second_opinion_fixwave.md.

## Straightness wave: CLOSED 10/10 (2026-12-26)
StrA: 124421 7.96->1.07, 124434 7.19->1.18, 124541 5.33->1.01, 224522 6.04->1.77 (boundary
pass 1); 124612 7.86->1.31 via traced 70-pt interior curve lam 1e-3 (aniso 1.25/area 1.33,
calendar complete, weak 0). StrB: 224637 9.46->1.99 (boundary, one point off folded-margin
tent); 225048 body 5.16->2.00 via ONE soft interior curve (bulge class CLOSED); 224655/
225242/225246 closed as probe-artifact class with per-component evidence (genuine text
1.2-3.0 px). Closing audit: edge defects 5 (documented), straightness p50 2.75 px.
Deliverable current: 100 stems/151 pages/151 OCR/11 PDFs (rebuild3, flat pages fresh).
Repo hygiene: soft_loop_warp+interior_curve MUST stay in loop_warp.py (restored f70caca).
IN FLIGHT: StrB - check_loop_edges two-sided classifier (inside-margin vs defect) +
refined 100-stem audit to work/final_audit_refined.md.

## After the wave
1. wave_check.py over all nine stems (verified parsing).
2. rebuild_deliverable.sh (assemble --warp-stale -> ocr_stage -> make_pdfs).
3. Commit data/session syncs + RESULTS; push (gh auth switch --user alosslessdev first).
4. Border-audit fixes if authorised; then rebuild again.

## Environment traps (still true)
- TMPDIR=/home/asdf/pagedewarp/tmp3 always; /tmp small.
- ocr_text returns (text, conf, words) tuple - never len() it (bug withdrawn in RESULTS).
- OCR comparisons at max_side=1600 are noise-floor for small print; use 3000 for verdicts.
- tesseract psm3 blind on photo-heavy pages; ocr_text falls back psm11.
- Corpus volume: TOSHIBA ext, mount /run/media/asdf/94d5d3c6-...; symlinks work/pages100.
- Dead-agent echoes: kill zombie job via proc://<name>/kill to stop replay wakes.
- Agents die at ~1M ctx: pass-0 batch claim rule (write batch file first) prevents loss.
- Subagent model: task override minimax-code/MiniMax-M3.1-Flash:high (global cfg).

## Key paths
loops: work/loop_<STEM>.json; renders: work/loop_out/; batches: work/loops_Acc*.json;
examples+README: work/annotation_examples/; baselines: work/wave_ocr_before.json;
tools: repo/scripts/session/{loop_warp,line_straightness,check_loop_edges,wave_check,
rebuild_deliverable.sh,loop_defect_bundle,assemble_pages,ocr_stage,make_pdfs}.py(sh).
Repo: github.com/alosslessdev/pageflat @ 99438bf (branch master).

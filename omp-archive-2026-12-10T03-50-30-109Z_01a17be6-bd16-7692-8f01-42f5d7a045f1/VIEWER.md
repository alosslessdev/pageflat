# Session archive — viewer excluded

This directory is a complete omp session archive (`omp-session-archive/v1`) for the page-dewarping session
"PAGE: Find 60MP JPEG book page images", 2026-10-27 → 2026-12-10.

**`viewer.html` is deliberately absent.** It is a single self-contained file of ~362 MB — over GitHub's 100 MB
per-file limit — and it embeds only what the other files in this directory already hold. Everything is here
(`session.jsonl`, `agents.json`, `jobs.json`, `manifest.json`, `artifacts/` with all 277 subagent transcripts and
1183 tool-output logs), so the viewer can be regenerated from the archive, not the other way round.

What the session produced, in readable form, is in `docs/SESSION.md` and `docs/RESULTS.md` at the repository root.

#!/bin/sh
# Rebuild the deliverable from the current mirrors: flat pages -> OCR text -> PDFs.
# Incremental by design: assemble re-warps only stale sheets, ocr_stage re-runs only
# pages whose png is newer than its txt, make_pdfs re-embeds from the flat pages.
set -e
cd /home/asdf/pagedewarp/repo
export TMPDIR=/home/asdf/pagedewarp/tmp3
PY=../.venv/bin/python
$PY scripts/session/assemble_pages.py --warp-stale
$PY scripts/session/ocr_stage.py
$PY scripts/session/make_pdfs.py
echo "--- deliverable:"
python3 -c "
import json
m=json.load(open('/home/asdf/pagedewarp/work/flat_manifest.json'))
pages=list(m['pages']) if isinstance(m,dict) and 'pages' in m else list(m)
print('stems', len({p['stem'] for p in pages}), 'pages', len(pages))
import glob; print('pdfs', len(glob.glob('/home/asdf/pagedewarp/work/pdfs/*.pdf')))
t=json.load(open('/home/asdf/pagedewarp/work/ocr_manifest.json'))
print('ocr entries', len(t))
"

"""Assemble one PDF per document from the flat pages, at native resolution.

Reads work/documents.json (the grouping stage's output): each document is an ordered list of page ids
("<STEM>_p<N>"). Pages come from work/flat_pages/. Embedding is JPEG q95 by default - visually lossless at a
quarter of the lossless size, and the deliverable is 151 pages of 3000 px sheets; --lossless embeds the PNGs
unchanged for archival copies.

Usage: make_pdfs.py [--lossless] [--out DIR]
"""
import sys, json, os
import cv2
import img2pdf

W = '/home/asdf/pagedewarp/work'
lossless = '--lossless' in sys.argv
outdir = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else f'{W}/pdfs'
os.makedirs(outdir, exist_ok=True)

docs = json.load(open(f'{W}/documents.json'))
report = []
for doc in docs:
    name = doc['doc'].replace('/', '_').replace(' ', '_')
    imgs = []
    for page in doc['pages']:
        src = f'{W}/flat_pages/{page}.png'
        if not os.path.exists(src):
            raise SystemExit(f'missing page {src}')
        if lossless:
            imgs.append(src)
        else:
            tmp = f'{outdir}/.{page}.jpg'
            im = cv2.imread(src)
            cv2.imwrite(tmp, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            imgs.append(tmp)
    pdf = f'{outdir}/{name}.pdf'
    with open(pdf, 'wb') as fh:
        fh.write(img2pdf.convert(imgs))
    for p in imgs:
        if not lossless:
            os.remove(p)
    report.append((name, len(doc['pages']), os.path.getsize(pdf) // 1024))
    print(f'{name}: {len(doc["pages"])} pages, {os.path.getsize(pdf) // 1024} KiB')

json.dump([{'doc': r[0], 'pages': r[1], 'kib': r[2]} for r in report],
          open(f'{W}/pdf_manifest.json', 'w'), indent=1)
print(f'{len(report)} PDFs in {outdir}')

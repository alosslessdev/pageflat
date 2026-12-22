"""CLI: turn photos of pages into flat scans."""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .pipeline import Settings, process_batch_gpu, process_image

_DETECTOR = None


def _init_worker(args) -> None:
    global _DETECTOR
    import cv2
    import torch

    # every worker process is one of several: OpenCV's and torch's default
    # "use all cores" thread pools oversubscribe the machine badly
    cv2.setNumThreads(1)
    torch.set_num_threads(1 if args.device == "cuda" else 2)
    from .models import DocTrPipeline

    _DETECTOR = DocTrPipeline(device=args.device, weights_dir=args.weights)
    if args.sam:
        from .samseg import SamPageSegmenter

        _DETECTOR.sam = SamPageSegmenter(args.sam_weights, device=args.device)


def _work(item) -> list[dict]:
    path, out_dir, settings = item
    return [process_image(path, out_dir, _DETECTOR, settings).__dict__]


def _work_batch(group) -> list[dict]:
    """One GPU batch: the pixel stages of several images go to the device together.

    A batch mixes source shapes; two of the device kernels assume a uniform one and
    raise TypeError/ValueError on some pairs (measured 6/200 on the wide corpus).
    Those groups fall back to per-image processing, which is always shape-safe.
    """
    group = list(group)
    out_dir, settings = group[0][1], group[0][2]
    paths = [path for path, _, _ in group]
    try:
        return [res.__dict__ for res in process_batch_gpu(paths, out_dir, _DETECTOR, settings)]
    except (TypeError, ValueError):
        return [res.__dict__ for res in process_batch_gpu([p], out_dir, _DETECTOR, settings)
                for p in paths]


def collect_inputs(inputs: list[str], recursive: bool = True) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            pattern = "**/*" if recursive else "*"
            files.extend(sorted(q for q in p.glob(pattern) if q.suffix.lower() in
                               {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}))
        elif p.is_file():
            files.append(p)
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Flatten photographed pages into scanner-like images")
    ap.add_argument("inputs", nargs="*", help="image files or directories")
    ap.add_argument("-o", "--out", required=True, help="output directory")
    ap.add_argument("--list", help="text file with one input path per line")
    ap.add_argument("--dewarp", choices=["doctr", "dewnet", "uvdoc", "best", "none"], default="doctr")
    ap.add_argument("--illum", choices=["classical", "doctr", "none"], default="classical")
    ap.add_argument("--long-side", type=int, default=3508, help="output long side in px (3508 = A4@300dpi)")
    ap.add_argument("--no-split", action="store_true", help="keep two-page spreads together")
    ap.add_argument("--debug", action="store_true", help="save boundary overlays")
    ap.add_argument("--paper-reach", type=float, default=0.0,
                    help="reach past a crop that cut into the text (fraction of edge length)")
    ap.add_argument("--no-depth", action="store_true",
                    help="leave the monocular-depth candidate out of --dewarp best")
    ap.add_argument("--pick-metric", choices=["ocr", "bow", "drift"], default="ocr",
                    help="how --dewarp best chooses between candidates")
    ap.add_argument("--content-route", action="store_true",
                    help="classify each page and pick the strategy (clef when --route-url is set)")
    ap.add_argument("--route-url", default="",
                    help="llama-server with a Clef model; routes each photo to a "
                         "segmentation strategy and rejects non-pages early")
    ap.add_argument("--sam", action="store_true", help="refine the page mask with SAM (topmost sheet)")
    ap.add_argument("--sam-weights", default=str(Path(__file__).resolve().parents[1] / "weights" / "sam_vit_b.pth"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-path", action="store_true",
                    help="keep the pixel stages (mask, warp, unwarp, illumination) "
                         "on the GPU end to end instead of hopping through numpy")
    ap.add_argument("--gpu-batch", type=int, default=1,
                    help="images per GPU batch on --gpu-path (1 keeps them sequential)")
    ap.add_argument("--weights", default=str(Path(__file__).resolve().parents[2] / "weights"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1,
                    help="concurrent images inside one process; keeps the GPU busy "
                         "while the CPU decodes/encodes the neighbouring images")
    ap.add_argument("--json", help="write a JSON report of all results here")
    ap.add_argument("--cp-dewarp", action="store_true",
                    help="derive control points from the page mask contour and dewarp "
                         "through them (Xie et al., Document Dewarping with Control Points)")
    ap.add_argument("--cp-arbitrate", action="store_true",
                    help="with --edges-file, keep the quad or the control-point warp per source "
                         "whichever cuts least text (measured: never beats either run alone)")
    ap.add_argument("--cp-count", type=int, default=24,
                    help="control points sampled around the page contour for --cp-dewarp")
    ap.add_argument("--edges-file", default="",
                    help="JSON {stem: {corners: [[x,y]x4], edges: {top,right,bottom,left: "
                         "[[x,y],...]}}} of boundary control points, normalised to the source; "
                         "dewarped by the four curves (DRCCBI / cubic-grid method)")
    ap.add_argument("--trim-file", default="",
                    help="JSON {source stem: {top,bottom,left,right}} fractions to trim per side, "
                         "annotated offline; the preferred crop is per page and per side")
    ap.add_argument("--orient-file", default="",
                    help="JSON {source stem: 0|90|180|270} of orientation decisions annotated "
                         "offline; wins over the detectors")
    ap.add_argument("--quads-file", default="",
                    help="JSON {source stem: [[x,y] x4]} of sheet corners, normalised 0-1; "
                         "produced offline by a vision model, one page at a time")
    ap.add_argument("--quad-url", default="",
                    help="vision model (llama-server) that places the sheet's four corners, "
                         "for pages where the learned mask over-reaches onto pale surfaces; "
                         "~40 s per page, falls back to the mask when it does not answer")
    ap.add_argument("--orient-url", default="",
                    help="vision model (llama-server) used to decide orientation on pages "
                         "where OCR has nothing to read; ~40 s per such page")
    ap.add_argument("--no-edge-shear", action="store_true",
                    help="do not shear rows to straighten the sheet's own edge")
    ap.add_argument("--no-tilt", action="store_true",
                    help="do not rotate out the lean of the page's vertical structure")
    ap.add_argument("--resume", action="store_true",
                    help="skip sources that already have output in --out, so an "
                         "interrupted long run can be restarted without duplicating pages")
    ap.add_argument("--jpeg-quality", type=int, default=0,
                    help="write pages as JPEG at this quality instead of PNG (0, the default, "
                         "keeps lossless PNG; 92+ is visually lossless and ~5x smaller)")
    args = ap.parse_args(argv)

    settings = Settings(
        scan_long_side=args.long_side,
        dewarp=args.dewarp,
        illum_mode=args.illum,
        split_spreads=not args.no_split,
        use_sam=args.sam,
        route_url=args.route_url,
        content_route=args.content_route,
        pick_metric=args.pick_metric,
        use_depth=not args.no_depth,
        paper_reach=args.paper_reach,
        orient_url=args.orient_url,
        quad_url=args.quad_url,
        quads_file=args.quads_file,
        orient_file=args.orient_file,
        trim_file=args.trim_file,
        edges_file=args.edges_file,
        cp_dewarp=args.cp_dewarp,
        cp_arbitrate=args.cp_arbitrate,
        cp_count=args.cp_count,
        straighten_edges=not args.no_edge_shear,
        fix_tilt=not args.no_tilt,
        save_debug=args.debug,
        gpu_path=args.gpu_path,
        gpu_batch=max(1, args.gpu_batch),
        jpeg_quality=args.jpeg_quality,
    )

    files = collect_inputs(args.inputs)
    if args.resume:
        out_dir = Path(args.out)
        if out_dir.exists():
            # a source's pages are written as `<stem>[_sN][_pN].<ext>`, so the stem with the
            # sheet and page suffixes stripped is what marks the source as done
            done = {re.sub(r"(_[ps]\d+)+$", "", q.stem)
                    for ext in ("*.png", "*.jpg") for q in out_dir.glob(ext)}
            before = len(files)
            files = [f for f in files if f.stem not in done]
            if before != len(files):
                print(f"resume: {before - len(files)} sources already produced, "
                      f"{len(files)} to go", flush=True)
    if args.list:
        files = [Path(line.strip()) for line in Path(args.list).read_text().splitlines() if line.strip()]
    if not files:
        print("no input images", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(out_dir), settings) for f in files]
    results: list[dict] = []

    batched = settings.gpu_path and settings.gpu_batch > 1
    work = _work_batch if batched else _work
    groups = ([jobs[i:i + settings.gpu_batch] for i in range(0, len(jobs), settings.gpu_batch)]
              if batched else jobs)

    def emit(group: list[dict]) -> None:
        for res in group:
            results.append(res)
            print(f"[{len(results)}/{len(jobs)}] {res['status']:<8} {res['source']}",
                  flush=True)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(args,)) as pool:
            for group in pool.map(work, groups):
                emit(group)
    elif args.threads > 1:
        from concurrent.futures import ThreadPoolExecutor

        _init_worker(args)
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            for group in pool.map(work, groups):
                emit(group)
    else:
        _init_worker(args)
        for group in groups:
            emit(work(group))

    ok = sum(1 for r in results if r["status"] == "ok")
    print(f"done: {ok}/{len(results)} pages accepted")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

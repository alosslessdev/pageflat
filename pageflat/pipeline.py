"""End-to-end page -> flat scan pipeline."""
from __future__ import annotations

import difflib
import hashlib
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from . import geom, gpu_ops, illum, orientation, quality, router, spine
from . import lines, perspective
from .io import load_image, resize_long_side


@dataclass
class Settings:
    scan_long_side: int = 3508          # A4 @ 300dpi
    mask_work_side: int = 1600
    use_sam: bool = False
    route_url: str = ""            # llama-server with a Clef model, optional
    trim_background: bool = False  # opt-in: drop saturated background (bed sheets, table cloth)
    trim_edges: bool = True         # take the strip of table / neighbour off the frame edge
    straighten_edges: bool = True   # shear rows so the sheet's own edge is a straight line
    orient_url: str = ""            # vision model for pages where OCR cannot decide
    quad_url: str = ""              # vision model for the sheet's four corners
    quads_file: str = ""            # precomputed {stem: [[x,y]x4]} quads, 0-1 normalised
    orient_file: str = ""           # precomputed {stem: 0|90|180|270} orientation decisions
    trim_file: str = ""             # precomputed {stem: {top,bottom,left,right}} fractions to trim
    edges_file: str = ""            # precomputed {stem: {corners, edges}} boundary control points
    cp_dewarp: bool = False         # derive control points from the page mask and dewarp
    cp_arbitrate: bool = False      # choose the outline per source after splitting; measured
                                    # four ways and never dominates, so off by default
    cp_count: int = 24              # how many control points around the contour
    align_axes: bool = False        # OFF: the padded squareness rotation measured worse on the
                                    # full set (squareness 0.42 -> 0.56 deg, pages above 1 deg
                                    # 11 -> 17) even though it helped the pages that suggested it
    fix_tilt: bool = False          # OFF: the rule-based lean squares the *content*, not
                                    # the page (see docs/LOOP.md) and made the page edge
                                    # worse on 13 of 30 pages
    dewarp: str = "doctr"               # doctr | uvdoc | best | none
    illum_mode: str = "classical"       # classical | doctr | none
    jpeg_quality: int = 0               # 0 writes PNG (default, lossless); 1-100 writes JPEG at
                                        # that quality - a 4 260-page corpus does not fit any
                                        # volume as PNG, and q92+ is visually lossless for print
    split_spreads: bool = True
    auto_orient: bool = True
    deskew: bool = True
    split_sheets: bool = True           # one homography per physical sheet
    max_sheets: int = 3
    quad_margin: float = 0.012          # expand each quad so paper edges survive
    paper_reach: float = 0.0            # >0: reach past a crop that cut into the text
    content_route: bool = False         # classify the page and pick a strategy
    use_depth: bool = True              # include the monocular-depth candidate in "best"
    use_aligner: bool = True            # DocAligner corners first, mask as fallback
    aligner_conf: float = 0.4
    pick_metric: str = "ocr"            # "bow": choose the straightest candidate without OCR
    route_url: str = ""                 # clef (llama-server) endpoint for the classifier
    line_straighten: bool = True        # word-line bow removal (kept only if OCR agrees)
    line_min_gain: float = 0.5          # OCR points the grid must win to be kept
    save_debug: bool = False
    min_quad_area: float = 0.05
    min_rectangularity: float = 0.65
    min_ink: float = 0.0025
    min_lines: int = 3
    max_texture: float = 30.0
    min_paper: float = 0.45
    max_intermediate: int = 3508
    gpu_path: bool = False              # keep the pixel stages on the device
    gpu_batch: int = 1                  # images per GPU batch on that path


def _write_page(out_dir: Path, stem: str, suffix: str, page, settings: Settings) -> Path:
    """Write one rectified page as PNG (default) or JPEG at settings.jpeg_quality.

    Keeps the collision tag behaviour of the old inline writes: a stem that already owns a
    file in out_dir gets a hash suffix so two sources never overwrite each other.
    """
    ext = ".png" if settings.jpeg_quality <= 0 else ".jpg"
    out_path = out_dir / f"{stem}{suffix}{ext}"
    if out_path.exists():
        tag = hashlib.sha1(str(out_dir / f"{stem}{suffix}").encode()).hexdigest()[:6]
        out_path = out_dir / f"{stem}_{tag}{suffix}{ext}"
    if settings.jpeg_quality <= 0:
        cv2.imwrite(str(out_path), page, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    else:
        cv2.imwrite(str(out_path), page, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
    return out_path


@dataclass
class PageResult:
    source: str
    status: str                         # ok | rejected | error
    reason: str = ""
    quad: list = field(default_factory=list)
    area_frac: float = 0.0
    rectangularity: float = 0.0
    rotation: int = 0
    dewarp: str = ""
    content: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)
    trim: dict = field(default_factory=dict)   # edge-trim result
    kind: str = ""                         # page type from the content classifier
    pick: dict = field(default_factory=dict)  # candidate scores in "best" mode
    route: str = ""
    pages: int = 0
    outputs: list = field(default_factory=list)
    elapsed_s: float = 0.0


def _quad_from_mask(detector, small: np.ndarray, mask: np.ndarray, scale: float,
                    settings: Settings, shape: tuple[int, int],
                    use_sam: bool | None = None) -> Optional[geom.PageQuad]:
    """Page quad from a mask at the mask-work scale, in full-image coordinates."""
    quad = geom.mask_to_quad(mask)
    if quad is None:
        return None
    sam = getattr(detector, "sam", None)
    want_sam = settings.use_sam if use_sam is None else use_sam
    if want_sam and sam is not None:
        pts = quad.points
        cx, cy = pts.mean(axis=0)
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        m2 = sam.mask(small, [[cx, cy]], box=(x, y, x + w, y + h), prior=mask)
        if m2 is not None:
            q2 = geom.mask_to_quad(m2)
            if q2 is not None and q2.area_frac > 0.03:
                quad = q2
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    quad.points = geom.refine_quad(gray, quad.points, search_frac=0.02)
    quad.points = (quad.points / scale).astype(np.float32)
    h, w = shape[:2]
    quad.points[:, 0] = quad.points[:, 0].clip(0, w - 1)
    quad.points[:, 1] = quad.points[:, 1].clip(0, h - 1)
    return quad


def detect_page(detector, img: np.ndarray, settings: Settings,
                use_sam: bool | None = None) -> Optional[geom.PageQuad]:
    small, scale = resize_long_side(img, settings.mask_work_side)
    mask = detector.page_mask(small)
    return _quad_from_mask(detector, small, mask, scale, settings, img.shape, use_sam)


def page_kind(rect: np.ndarray, settings: Settings) -> str:
    """What kind of page this is, from the content classifier.

    Returns ``"unknown"`` when routing is off or the classifier cannot answer,
    and callers then keep the conservative behaviour.
    """
    if not settings.content_route:
        return "unknown"
    try:
        from . import content
        return content.classify(rect, url=settings.route_url or None).kind
    except Exception:  # noqa: BLE001 - routing is an optimisation, never a hard dependency
        return "unknown"


_QUADS: dict | None = None
_ORIENT: dict | None = None
_TRIM: dict | None = None
_EDGES: dict | None = None


def _load_edges(path: str) -> dict:
    global _EDGES
    if _EDGES is None:
        import json

        try:
            _EDGES = json.loads(Path(path).read_text())
        except Exception:  # noqa: BLE001
            _EDGES = {}
    return _EDGES


def _load_trim(path: str) -> dict:
    global _TRIM
    if _TRIM is None:
        import json

        try:
            _TRIM = json.loads(Path(path).read_text())
        except Exception:  # noqa: BLE001
            _TRIM = {}
    return _TRIM


_EDGE_GEOM = {}


def edge_geom_pre():
    if not _EDGE_GEOM:
        from . import edges as _e

        _EDGE_GEOM["dewarp_with_control_points"] = _e.dewarp_with_control_points
    return _EDGE_GEOM


def _cut_lines(page: np.ndarray, edge: int = 6) -> int:
    """Text lines touching the frame -- the content-loss signal used for arbitration."""
    from .charlines import detect_lines

    n = 0
    h, w = page.shape[:2]
    for line in detect_lines(page):
        if len(line.boxes) < 3:
            continue
        if (line.left <= edge or line.right >= w - edge
                or min(b[1] for b in line.boxes) <= edge
                or max(b[1] + b[3] for b in line.boxes) >= h - edge):
            n += 1
    return n


def _band_score(page: np.ndarray, frac: float = 0.03) -> float:
    """How far the frame's border strips are from paper -- higher is more background."""
    from .perspective import _paper_like

    h, w = page.shape[:2]
    b = max(4, int(frac * min(h, w)))
    p = _paper_like(page)
    return max(1 - float(p[:b].mean()), 1 - float(p[-b:].mean()),
               1 - float(p[:, :b].mean()), 1 - float(p[:, -b:].mean()))


def _apply_trim(page: np.ndarray, page_name: str, trim_file: str = "") -> np.ndarray:
    """Trim fractions of each side. The crop a reader prefers is per page and per
    side -- a fixed 3 % trim was wrong on six of eight pages -- so it comes from an
    annotation rather than from a threshold."""
    pre = _load_trim(trim_file) if trim_file else {}
    key = Path(page_name).stem
    spec = pre.get(key) or pre.get(key.split("_p")[0])
    if not spec:
        return page
    h, w = page.shape[:2]
    t = int(h * float(spec.get("top", 0.0)))
    b = int(h * float(spec.get("bottom", 0.0)))
    l = int(w * float(spec.get("left", 0.0)))
    r = int(w * float(spec.get("right", 0.0)))
    if t + b >= h or l + r >= w:
        return page
    out = page[t:h - b, l:w - r]
    if not out.size:
        return page
    # Guard: an annotation can be wrong, and a wrong one silently removes text.
    # Measured on the benchmark, the annotated outlines took one page from 196 words
    # to none and another from 105 to 53 without any check noticing.
    keep = float(pre.get(key, pre.get(key.split("_p")[0], {}) or {}).get("_keep", 0.9))
    before = ocr_text(page)[2]
    if before >= 8:
        after = ocr_text(out)[2]
        if after < keep * before:
            return page
    return out


def _rotate_quad(q, angle: int):
    """Rotate normalised quad corners by the same clockwise angle as the image, so the
    annotation stays valid after the page is turned. Not doing this was why the
    annotated run cut more pages than the baseline: the corners were applied to the
    rotated image and landed somewhere else."""
    out = []
    for x, y in q:
        if angle == 90:
            out.append([1.0 - y, x])
        elif angle == 180:
            out.append([1.0 - x, 1.0 - y])
        elif angle == 270:
            out.append([y, 1.0 - x])
        else:
            out.append([x, y])
    return out


def _load_orient(path: str) -> dict:
    global _ORIENT
    if _ORIENT is None:
        import json

        try:
            _ORIENT = json.loads(Path(path).read_text())
        except Exception:  # noqa: BLE001
            _ORIENT = {}
    return _ORIENT


def _load_quads(path: str) -> dict:
    global _QUADS
    if _QUADS is None:
        import json

        try:
            _QUADS = json.loads(Path(path).read_text())
        except Exception:  # noqa: BLE001
            _QUADS = {}
    return _QUADS


def rectified_sheets(img: np.ndarray, detector, settings: Settings,
                     page: str | Path = ""
                     ) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Perspective correction first: one homography per physical sheet.

    Returns ``(rectified, quad, area_frac, rectangularity)`` per sheet. Two
    sheets touching on the table used to share one hull quad, and the warp
    then clipped whichever sheet sat further inside the hull.
    """
    small, scale = resize_long_side(img, settings.mask_work_side)
    if settings.quads_file:
        # A vision model annotates the sheet outline offline, page by page, and the
        # run consumes the answers. This is the only route that decides the outline
        # per page instead of applying one mask to all of them.
        quads = _load_quads(settings.quads_file)
        key = Path(page).stem if page else ""
        entry = quads.get(key) or quads.get(key.split("_p")[0])
        if entry:
            pts = np.array(entry, np.float32)
            if pts.max() <= 1.5:                       # normalised 0-1
                pts = pts * np.array([img.shape[1], img.shape[0]], np.float32)
            rect = perspective.warp_sheet(img, pts, max_side=settings.max_intermediate)
            area = abs(cv2.contourArea(pts)) / float(img.shape[0] * img.shape[1])
            return [(rect, pts, area, 1.0)]
    if settings.quad_url:
        # A strong vision model places the four corners where the learned mask
        # over-reaches onto pale furniture (measured: 782 px against a true edge of
        # 780, where the mask says 893). Only attempted when the endpoint answers;
        # the mask below is the fallback, so a missing model changes nothing.
        from .segment import ask_quad

        quad = ask_quad(settings.quad_url, small)
        if quad is not None and cv2.contourArea(quad.astype(np.float32)) > 0.05 * small.size / 3:
            pts = (quad / scale).astype(np.float32)
            rect = perspective.warp_sheet(img, pts, max_side=settings.max_intermediate)
            area = abs(cv2.contourArea(quad)) / float(small.shape[0] * small.shape[1])
            return [(rect, pts.astype(np.float32), area, 1.0)]
    if settings.use_aligner:
        # a trained corner regressor beats a mask hull on cluttered tables; it
        # also says how sure it is, so a bad frame is refused instead of guessed
        from . import align
        found = align.corners(img, min_conf=settings.aligner_conf)
        if found is not None:
            quad, conf = found
            quad = perspective.expand_quad(quad, settings.quad_margin, img.shape)
            rect = perspective.warp_sheet(img, quad, max_side=settings.max_intermediate)
            res_quad = quad.astype(np.float32)
            area = abs(cv2.contourArea(quad)) / float(img.shape[0] * img.shape[1])
            return [(rect, res_quad, area, 1.0)]
    mask = detector.page_mask(small)
    if not mask.any():
        return []
    alt_parts = None
    sam_mask = None
    if settings.use_sam and getattr(detector, "sam", None) is not None:
        # SAM follows the sheet where the learned model follows colour, and a pale
        # table is paper-coloured. Measured on IMG_20251229_122443: docTR's mask
        # reaches y=893 of 900, SAM's stops at 780 where the sheet actually ends
        # (an independent vision model put the same edge at 867 of a 1000-grid).
        # It is not a free win though — a tighter mask can clip text — so the two
        # candidates are arbitrated further down by how many lines each one cuts.
        from .segment import extend_to_lines

        sam_mask = detector.sam.sheet_mask(small, (mask >= 0.5).astype(np.uint8) * 255)
        if sam_mask is not None and float((sam_mask >= 0.5).mean()) > 0.05:
            # only what both witnesses call sheet, then grown back over the text:
            # neither the learned model's over-reach nor SAM's under-reach survives,
            # and a page may never lose a line to either.
            both = ((mask >= 0.5) & (sam_mask >= 0.5)).astype(np.float32)
            if float(both.mean()) > 0.03:
                # keep it as an *alternative*, not a replacement: which mask is right
                # is a per-page question, settled below by how many text lines each
                # one cuts (SAM alone clipped five lines on IMG_20251229_122456 where
                # the learned mask clipped none).
                grown, _grow = extend_to_lines(small, both)
                alt_parts = [(grown >= 0.5).astype(np.uint8)]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if settings.split_sheets:
        kind = page_kind(small, settings) if settings.content_route else "unknown"
        parts = perspective.sheet_masks(small, mask, max_sheets=settings.max_sheets,
                                        kind=kind)
    else:
        parts = [(mask >= 0.5).astype(np.uint8)]
    if alt_parts:
        # Warp both candidates and keep the one that cuts fewer text lines.
        def _cuts(part):
            from .charlines import detect_lines

            q = geom.mask_to_quad(part)
            if q is None or not part.any():
                return None
            w = perspective.warp_sheet(img, perspective.expand_quad(
                (geom.refine_quad(gray, q.points, search_frac=0.02) / scale).astype(np.float32),
                settings.quad_margin, img.shape), max_side=1400)
            n = 0
            for line in detect_lines(w):
                if len(line.boxes) < 3:
                    continue
                if (line.left <= 6 or line.right >= w.shape[1] - 6
                        or min(b[1] for b in line.boxes) <= 6
                        or max(b[1] + b[3] for b in line.boxes) >= w.shape[0] - 6):
                    n += 1
            return n
        a = _cuts(parts[0]) if len(parts) == 1 else None
        b = _cuts(alt_parts[0])
        if a is not None and b is not None and b < a:
            parts = alt_parts
    out = []
    for part in parts:
        quad = geom.mask_to_quad(part)
        if quad is None or not part.any():
            continue
        pts = geom.refine_quad(gray, quad.points, search_frac=0.02)
        pts = (pts / scale).astype(np.float32)
        # only reach past the mask when ink already touches it: that is a
        # crop inside the page. A page with its margin intact needs nothing,
        # and reaching out there drags in whatever lies next to it.
        if settings.paper_reach > 0 and perspective.edge_has_ink(img, pts):
            pts = perspective.extend_to_paper(img, pts, max_frac=settings.paper_reach)
        pts = perspective.expand_quad(pts, settings.quad_margin, img.shape)
        rect = perspective.warp_sheet(img, pts, max_side=settings.max_intermediate)
        out.append((rect, pts, quad.area_frac, quad.rectangularity))
    return out


def trim_background(img_bgr: np.ndarray, min_removed: float = 0.03) -> np.ndarray:
    """Trim saturated background that survived segmentation.

    A page photographed on a coloured bed sheet often keeps a strip of fabric
    around the sheet. The paper is neutral and bright, the fabric is neither, so
    keep the largest paper-like component that contains the centre.
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    paper = ((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 110)).astype(np.uint8)
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(paper, 8)
    if n <= 1:
        return img_bgr
    centre = labels[h // 2, w // 2] or (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    x, y, bw, bh, area = stats[centre]
    if area < 0.25 * h * w:
        return img_bgr
    crop = img_bgr[y:y + bh, x:x + bw]
    if crop.size == 0:
        return img_bgr
    removed = 1.0 - (bw * bh) / float(h * w)
    if removed < min_removed:
        return img_bgr
    if crop.shape[0] < 0.4 * h or crop.shape[1] < 0.3 * w:
        return img_bgr
    return crop


def _tilt_final(page: np.ndarray) -> np.ndarray:
    """One more vertical pass on the finished page.

    Measured on the it1 output: the rotation plus the per-row shear takes the
    median tilt from 1.29 to 0.95 deg and the pages above 1 deg from 37 to 27 on a
    57-page sample, where the rotation alone left p90 worse than before. It is
    cheap here because the page is already at its final size and the rules are
    detected on a 1400-px copy.
    """
    from .vlines import rectify as _vrect

    # One pass. Two were measured offline as 1.15 -> 0.87 -> 0.79 deg on the same
    # pages, but in the pipeline (it3) they left the median at 1.17 against 1.10
    # with one, at twice the runtime. The offline gain does not survive the run.
    out, info = _vrect(page)
    return out if info.get("corrected") else page


def _rotate_expand(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate without losing corners, then crop back to the page."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    rot = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
    from .segment import print_region

    area = print_region(rot)
    ys, xs = np.where(area)
    if ys.size < 1000:
        return rot
    pad = int(0.01 * max(nw, nh))
    y0, y1 = max(0, ys.min() - pad), min(nh, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(nw, xs.max() + pad)
    if (y1 - y0) < 0.3 * nh or (x1 - x0) < 0.3 * nw:
        return rot
    return rot[y0:y1, x0:x1]


def _deskew_final(page: np.ndarray, max_angle: float = 12.0) -> tuple[np.ndarray, float]:
    """Remove the fine rotation on the finished page.

    `deskew` is called earlier in the pipeline too, but the warp that follows puts
    the angle back: measured on three of the worst pages, the finished output still
    carried 9.5, 10.0 and 9.5 degrees of skew, and running the same function on
    those pages takes them to 0.4, 0.0 and 0.0. Same lesson as orientation — the
    stage that changes the pixels has to come after the stages that do.
    """
    h, w = page.shape[:2]
    small = page
    if max(h, w) > 1200:
        s_ = 1200 / float(max(h, w))
        small = cv2.resize(page, (int(w * s_), int(h * s_)), interpolation=cv2.INTER_AREA)
    # Rotate into a *padded* canvas. The earlier squareness rotation lost the page's
    # corners to the frame, and the content checks then rejected nine of a hundred
    # pages: the geometry was right and the canvas was wrong. `rotate_expand` keeps
    # every pixel and crops back to the sheet afterwards.
    # Axis alignment now happens once, before the dewarp (see `align_axes`): one
    # authority, measured on the sheet rather than on the finished page.
    out, angle = orientation.deskew(small, max_angle=max_angle)
    if abs(float(angle)) < 0.3:
        return page, float(angle)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
    return cv2.warpAffine(page, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE), float(angle)


def _orient_final(page: np.ndarray, detector, orient_url: str = "",
                  orient_file: str = "", page_name: str = "") -> tuple[np.ndarray, int]:
    """Turn the finished page upright, but only when two detectors agree.

    The fast classifier is a MobileNet that sees a thumbnail; on half a spread it
    will call an upright page upside down with confidence, and rotating on that
    call makes the page worse. The OCR-scored detector is slower but reads the
    text, so it is used as the second opinion — and only for the pages the fast
    one wants to turn, which is a quarter of them.
    """
    # The OCR-scored detector, on every page. Trusting the thumbnail classifier
    # when it says "upright" was tried and is not safe: on four pages it called a
    # sideways page upright, and the output kept 90 and 180 degree rotations. The
    # classifier is only a hint; the text decides.
    h, w = page.shape[:2]
    small = page
    if max(h, w) > 1600:
        s_ = 1600 / float(max(h, w))
        # INTER_LINEAR, matching the resample the benchmark uses to judge this:
        # detect_rotation scores OCR of four rotations, and INTER_AREA's
        # softening is enough to flip the answer on a graphic page (the same page
        # reads 180 with one interpolation and 0 with the other).
        small = cv2.resize(page, (int(w * s_), int(h * s_)), interpolation=cv2.INTER_LINEAR)
    if orient_file:
        # Annotated decisions are applied where the page is first turned, not here:
        # rotating here as well turned the page twice. So this is a no-op.
        key = Path(page_name).stem if page_name else ""
        pre = _load_orient(orient_file)
        if any(k in pre for k in (key, key.split("_p")[0])):
            return page, int(pre.get(key, pre.get(key.split("_p")[0], 0))) % 360
    angle = orientation.detect_rotation(small)
    if angle not in _ROTATE and orient_url:
        # no rotation was earned: this is the class where OCR is blind (15 % of the
        # benchmark), and a vision model is the only thing that reads it
        from .charlines import detect_lines

        if len([l for l in detect_lines(small) if len(l.boxes) >= 6]) < 5:
            vis = orientation.ask_vision(orient_url, page)
            if vis in _ROTATE and vis:
                return cv2.rotate(page, _ROTATE[vis]), vis
        return page, angle
    if angle in _ROTATE:
        # A text-grid and second-opinion guard lived here and was measured net
        # negative on the full set (misoriented 7 -> 12 with it), so rotation is
        # decided by the OCR score alone. Its early return is what fixed the
        # KeyError(0) that dropped every gridless page; do not reintroduce a path
        # that sets `angle = 0` and then indexes `_ROTATE`.
        # A detector that answers the same angle for a page and for that page
        # rotated by it is contradicting itself — three pages do exactly this. Ask
        # a different model rather than trusting an answer that cannot be acted on.
        probe = cv2.rotate(small, _ROTATE[angle])
        if orientation.detect_rotation(probe) == angle:
            alt = orientation.detect_rotation_fast(page, device=str(detector.device))
            if alt in _ROTATE and alt != angle:
                angle = alt
            else:
                return page, 0
        return cv2.rotate(page, _ROTATE[angle]), angle
    return page, angle


def _finish_size(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / float(max(h, w))
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def ocr_quality(img_bgr: np.ndarray, max_side: int = 1600) -> float:
    """Mean tesseract word confidence; higher means cleaner, straighter text."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        tmp = fh.name
    cv2.imwrite(tmp, small)
    def _confs(psm: str) -> list[float]:
        cmd = ["tesseract", tmp, "stdout", "--psm", psm]
        if orientation.ocr_lang():
            cmd += ["-l", orientation.ocr_lang()]
        out = subprocess.run(cmd + ["tsv"], capture_output=True, text=True, timeout=120).stdout
        cs = []
        for line in out.splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 12:
                try:
                    c = float(parts[10])
                except ValueError:
                    continue
                if len(parts[11].strip()) > 2:
                    cs.append(c)
        return cs
    try:
        # Same fallback as ocr_text: psm 3 returns nothing on photo-heavy spreads, so without
        # psm 11 this measured the layout analyser's silence and returned 0.0 for every image.
        confs = _confs("3") or _confs("11")
    except Exception:
        return 0.0
    finally:
        Path(tmp).unlink(missing_ok=True)
    if not confs:
        return 0.0
    return float(np.mean(confs))


_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
           270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def process_image_gpu(path: str | Path, out_dir: str | Path, detector,
                      settings: Settings) -> PageResult:
    """`process_image` with the pixel stages kept on the GPU."""
    return process_batch_gpu([path], out_dir, detector, settings)[0]


def process_batch_gpu(paths, out_dir: str | Path, detector,
                      settings: Settings) -> list[PageResult]:
    """`process_image` with the pixel stages batched onto the GPU.

    The U2NETP mask forward, the GeoTr flow forward, the perspective warp, the
    flow resample and the illumination pass run on the device; the parts that
    decide *what* to render (quad fit, page orientation, deskew, spine split,
    quality gates) and the PNG encoder stay on the CPU, unchanged.

    `paths` holds one file for a plain run, or up to ``settings.gpu_batch``
    files: the model forwards then go through as one batch and the per-image
    kernels are queued without syncing, so the device stays busy while the CPU
    finishes the previous image.  ``elapsed_s`` is the amortised per-image wall
    clock when the batch is larger than one.
    """
    paths = [Path(p) for p in paths]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_batch = time.time()
    dev = torch.device(detector.device)
    results = [PageResult(source=str(p), status="error") for p in paths]
    states: list[dict] = []
    live: list[dict] = []
    failure = ""

    for res, path in zip(results, paths):
        try:
            img = load_image(path, min_long_side=4200)
        except Exception as exc:  # noqa: BLE001
            res.reason = f"load failed: {exc}"
            continue
        try:
            if settings.route_url:
                route = router.decide(img, settings.route_url)
                res.route = route.kind
                if route.kind == "not_page" and route.confidence >= 0.6:
                    res.status, res.reason = "rejected", "router: not a page"
                    continue
            small, scale = resize_long_side(img, settings.mask_work_side)
        except Exception as exc:  # noqa: BLE001
            res.reason = repr(exc)
            continue
        states.append({"res": res, "path": path, "img": img, "small": small,
                       "scale": scale, "quad": None, "rect_t": None, "rect": None})

    try:
        # --- segmentation: one forward for the batch, quad fit on the CPU
        masks = gpu_ops.page_masks(detector, [s["small"] for s in states]) if states else []
        for s, mask in zip(states, masks):
            res = s["res"]
            s["mask"] = mask
            s["mask_shape"] = tuple(np.asarray(mask).shape[:2])
            try:
                quad = None
                alt_quad = None
                if settings.quads_file:
                    # The GPU path builds its own quad and so bypassed the
                    # annotated-outline branch in `rectified_sheets`: a run with
                    # `--gpu-path --quads-file` silently ignored the file, which is
                    # how an earlier "quads fix the band" comparison was confounded.
                    quads = _load_quads(settings.quads_file)
                    key = Path(str(s["path"])).stem
                    entry = quads.get(key) or quads.get(key.split("_p")[0])
                    if entry:
                        pts = np.array(entry, np.float32)
                        if pts.max() <= 1.5:
                            pts = pts * np.array([s["img"].shape[1], s["img"].shape[0]],
                                                 np.float32)
                        q_annot = geom.PageQuad(
                            points=pts,
                            area_frac=float(abs(cv2.contourArea(pts))
                                            / (s["img"].shape[0] * s["img"].shape[1])),
                            rectangularity=1.0, score=1.0)
                        # Keep both: a tighter outline removes background but takes
                        # content with it (band 0.69 -> 0.47 but cut pages 6 -> 13 on
                        # the 25 worst), so which one is right is a per-page question.
                        alt_quad = q_annot
                mask_quad = _quad_from_mask(detector, s["small"], mask, s["scale"], settings,
                                            s["img"].shape, settings.use_sam)
                if alt_quad is not None and mask_quad is not None:
                    # Arbitrate on the words each outline keeps, not on how many
                    # lines touch the frame: measured on the 25 worst-band pages, the
                    # annotated outline lowered the band 0.69 -> 0.47 but destroyed
                    # text on about a third of them (one page went from 196 words to
                    # none), and the cut-line test caught almost none of that.
                    def _words(q):
                        from .pipeline import ocr_text

                        w = perspective.warp_sheet(s["img"], q.points, max_side=1400)
                        return ocr_text(w)[2]

                    w_mask = _words(mask_quad)
                    w_alt = _words(alt_quad)
                    quad = alt_quad if w_alt >= 0.9 * max(1, w_mask) else mask_quad
                else:
                    quad = alt_quad or mask_quad
            except Exception as exc:  # noqa: BLE001
                res.reason = repr(exc)
                continue
            s["small"] = None
            if quad is None:
                res.status, res.reason = "rejected", "no page mask"
                continue
            res.quad = quad.points.round(2).tolist()
            res.area_frac = round(quad.area_frac, 4)
            res.rectangularity = round(quad.rectangularity, 4)
            if quad.area_frac < settings.min_quad_area:
                res.status, res.reason = "rejected", "page too small in frame"
                continue
            if quad.rectangularity < settings.min_rectangularity:
                res.status, res.reason = "rejected", "boundary not page-like"
                continue
            s["quad"] = quad
            live.append(s)

        # --- rectification: upload once, warp on the device, queue the batch
        for s in live:
            res = s["res"]
            try:
                edge_entry = None
                if settings.edges_file:
                    keys = (Path(str(s["path"])).stem, Path(str(s["path"])).stem.split("_p")[0])
                    payload = _load_edges(settings.edges_file)
                    edge_entry = next((payload[k] for k in keys if k in payload), None)
                if edge_entry is None and settings.cp_dewarp:
                    # Control points can also come straight from the mask: the paper's
                    # warp is driven by the ordered walk around the page border, so a
                    # binary mask is sufficient input when no annotation exists.
                    from . import edges as edge_geom

                    cp = edge_geom.control_points_from_mask(s.get("mask"), settings.cp_count)
                    if cp is not None:
                        # the mask lives at mask_work_side, so normalise by the size the
                        # points were measured in, not by the full image
                        mh, mw = s.get("mask_shape") or (1, 1)
                        edge_entry = {"control_points": (cp / np.array(
                            [mw, mh], np.float64)).tolist()}
                if edge_entry:
                    # Control-point rectification (Xie et al. ICDAR 2021): the annotated
                    # points walk the page edge, the reference walks the rectangle, and
                    # the remap is built on the reference spacing. Falls back to the
                    # four boundary curves of the DRCCBI paper when the annotation only
                    # carries corners and sides.
                    from . import edges as edge_geom

                    ih, iw = s["img"].shape[:2]
                    per_page = edge_entry.get("pages")
                    if per_page and len(per_page) > 1:
                        # A spread carries one walk per printed page. Outlining it as a
                        # single sheet is what stopped the split and cost the most
                        # content measured this session, so each page is warped on its
                        # own outline and no splitting is needed at all.
                        warped_pages = []
                        for walk in per_page:
                            pts = np.asarray(walk, np.float64) * np.array([iw, ih], np.float64)
                            pg = edge_geom_pre()["dewarp_with_control_points"](
                                s["img"], pts, max_side=settings.max_intermediate)
                            if pg.size:
                                warped_pages.append(pg)
                        if warped_pages:
                            s["edge_pages"] = warped_pages
                            continue
                    cp = edge_entry.get("control_points")
                    if cp and len(cp) >= 8:
                        pts = np.asarray(cp, np.float64) * np.array([iw, ih], np.float64)
                        warped = edge_geom.dewarp_with_control_points(
                            s["img"], pts, max_side=settings.max_intermediate)
                    else:
                        sides = edge_geom.sides_from_annotation(edge_entry, iw, ih)
                        warped = edge_geom.dewarp_by_edges(s["img"], sides,
                                                           settings.max_intermediate)
                    if warped.size:
                        s["edge_warped"] = warped
                        if not settings.cp_arbitrate:
                            continue
                        # Build the quad warp as well and keep whichever outline cuts
                        # fewer text lines, breaking ties on the band. A run-level
                        # choice cannot do this: the walk wins on background and the
                        # quad wins on content, and which one is right differs per page.
                        try:
                            out_w, out_h = geom.quad_target_size(
                                s["quad"].points, settings.max_intermediate)
                            src = torch.from_numpy(np.ascontiguousarray(s["img"])).to(dev)
                            s["rect_t"] = gpu_ops.warp_quad_gpu(
                                src, s["quad"].points, out_w, out_h)
                            del src
                            s["quad_warp"] = True
                        except Exception:  # noqa: BLE001
                            s["edge_warped"] = None
                        continue
                out_w, out_h = geom.quad_target_size(s["quad"].points,
                                                     settings.max_intermediate)
                src = torch.from_numpy(np.ascontiguousarray(s["img"])).to(dev)
                s["rect_t"] = gpu_ops.warp_quad_gpu(src, s["quad"].points, out_w, out_h)
                del src
                if not settings.save_debug:
                    s["img"] = None            # free the host copy early
            except Exception as exc:  # noqa: BLE001
                res.status, res.reason = "error", repr(exc)

        # --- orientation needs the numpy page (one download per image)
        for s in live:
            if s.get("edge_pages"):
                # Per-page walks arrive already warped into pages, so each page is
                # oriented on its own and the state is made "ready" by exposing the
                # first one; the gates loop consumes the whole list.
                pages = []
                first = 0
                for i, pg in enumerate(s["edge_pages"]):
                    a = orientation.detect_rotation_fast(pg, device=str(detector.device))
                    if a in _ROTATE:
                        pg = cv2.rotate(pg, _ROTATE[a])
                    if i == 0:
                        first = a
                    pages.append(pg)
                s["edge_pages"] = pages
                s["rect"] = pages[0]
                s["res"].rotation = first
                continue
            if s["rect_t"] is None and s.get("edge_warped") is None:
                continue
            if s.get("edge_warped") is not None and s.get("quad_warp"):
                # Both outlines exist for this page: keep the one that cuts fewer text
                # lines, and only break a tie on how much background it leaves. Done per
                # page because the winner genuinely differs page to page -- the walk
                # wins on background, the quad on content -- and a run-level choice pays
                # one of those costs on every page at once.
                edge = s["edge_warped"]
                quad = s["rect_t"].cpu().numpy()
                s["rect_t"] = None
                s["quad_warp"] = False
                s["edge_warped"] = None
                # Keep both until the page has been split: the split differs between
                # the two warps, so the choice has to be made on split pages (see the
                # gates loop), not on the unsplit rectangle.
                rect = edge
                res.pick["outline"] = "control_points"
                s["alt_rect"] = quad
                s["alt_label"] = "quad"
            elif s.get("edge_warped") is not None:
                rect = s["edge_warped"]
                s["edge_warped"] = None
            else:
                rect = s["rect_t"].cpu().numpy()
            s["rect_t"] = None                     # free the device copy at once
            angle = 0
            if settings.auto_orient:
                annotated = None
                if settings.orient_file:
                    pre = _load_orient(settings.orient_file)
                    key = Path(str(s["path"])).stem
                    for k in (key, key.split("_p")[0]):
                        if k in pre:
                            annotated = int(pre[k]) % 360
                            break
                if annotated is not None:
                    # The annotation does not get to overrule the detector on its own:
                    # measured on the 100-source benchmark the detector was right on all
                    # but 6 pages while the annotated orientations left 25 needing a
                    # further turn, so on a disagreement the one that OCRs better wins.
                    det = orientation.detect_rotation_fast(rect, device=str(detector.device))
                    if det in _ROTATE and det != annotated and annotated in _ROTATE:
                        alt = cv2.rotate(rect, _ROTATE[annotated])
                        if ocr_text(alt)[2] > ocr_text(rect)[2]:
                            rect = alt
                            angle = annotated
                        else:
                            angle = det
                    elif annotated in _ROTATE:
                        rect = cv2.rotate(rect, _ROTATE[annotated])
                        angle = annotated
                    else:
                        angle = 0
                else:
                    angle = orientation.detect_rotation_fast(rect, device=str(detector.device))
                    if angle in _ROTATE:
                        rect = cv2.rotate(rect, _ROTATE[angle])
            s["res"].rotation = angle
            s["rect"] = rect
        ready = [s for s in live if s["rect"] is not None]

        # --- unwarp: one GeoTr forward for the batch, then one page at a time so
        # only a single full-resolution grid and source tensor are ever resident
        doctr = [s for s in ready if settings.dewarp == "doctr"]
        if doctr:
            flows = gpu_ops.page_flow_small(detector, [s["rect"] for s in doctr])
            for flow, s in zip(flows, doctr):
                try:
                    h, w = s["rect"].shape[:2]
                    grid = gpu_ops.flow_grid(flow, h, w)
                    # numpy in, numpy out: the tail below is all cv2
                    s["rect"] = gpu_ops.dewarp_page(s["rect"], grid)
                    s["res"].dewarp = "doctr"
                    del grid
                except Exception as exc:  # noqa: BLE001
                    s["rect"] = None
                    s["res"].status, s["res"].reason = "error", repr(exc)
            del flows
        for s in ready:
            if settings.dewarp == "doctr":
                continue
            if settings.dewarp == "uvdoc":
                try:
                    from .models import UVDocDewarper
                    s["rect"] = UVDocDewarper().rectify(s["rect"])
                    s["res"].dewarp = "uvdoc"
                except Exception as exc:  # noqa: BLE001
                    s["rect"] = None
                    s["res"].status, s["res"].reason = "error", repr(exc)
            elif settings.dewarp == "best":
                try:
                    from .models import UVDocDewarper
                    cand_a = detector.rectify(s["rect"])
                    cand_b = UVDocDewarper().rectify(s["rect"])
                    qa, qb = ocr_quality(cand_a), ocr_quality(cand_b)
                    s["res"].dewarp = "doctr" if qa >= qb else "uvdoc"
                    s["rect"] = cand_a if qa >= qb else cand_b
                except Exception as exc:  # noqa: BLE001
                    s["rect"] = None
                    s["res"].status, s["res"].reason = "error", repr(exc)

        # --- gates, illumination and PNG writing: exactly the CPU path, per page
        for s in ready:
            res, rect = s["res"], s["rect"]
            if rect is None:            # a failed stage already set status/reason
                continue
            try:
                if settings.deskew:
                    rect, _ = orientation.deskew(rect, max_angle=10.0)
                if settings.align_axes:
                    from .aad import rotate_to_align

                    rect, _ai = rotate_to_align(rect)
                    res.pick["align"] = _ai
                    if settings.straighten_edges:
                        from .edges import straighten_edge

                        rect, _ei = straighten_edge(rect, side="left")
                        res.pick["edge_shear"] = _ei

                if settings.illum_mode == "doctr":
                    rect = detector.illuminate(rect)
                if settings.trim_background:
                    rect = trim_background(rect)

                # Per-page walks: a spread annotated page by page arrives already warped
                # into its pages, so there is nothing left to split or arbitrate.
                if s.get("edge_pages"):
                    pages = list(s["edge_pages"])
                    s["edge_pages"] = None
                    s["alt_rect"] = None
                    res.pick["outline"] = "control_points_per_page"
                    res.pick["split"] = len(pages)
                else:
                    # Otherwise choose the outline here rather than before the split:
                    # the two warps cover a spread differently, so arbitrating earlier
                    # compared pipelines on different page sets. Both candidates are
                    # split first, then the better one is kept.
                    candidates = [(rect, res.pick.get("outline", "single"))]
                    alt = s.get("alt_rect")
                    if alt is not None and settings.cp_arbitrate:
                        candidates.append((alt, s.get("alt_label", "quad")))
                    chosen, chosen_pages, best = None, None, None
                    for cand, label in candidates:
                        cpages = [cand]
                        if settings.split_spreads:
                            cpages, _ = spine.split_without_losing_text(cand)
                        cuts = sum(1 for pg in cpages if _cut_lines(pg) > 0)
                        # Pages first: a candidate that failed to split has one page and
                        # looks better on a raw cut count, which quietly threw the split
                        # away. Keep the most pages, then the fewest cut pages, then the
                        # lighter crop.
                        score = (-len(cpages), cuts, max(_band_score(pg) for pg in cpages))
                        if best is None or score < best:
                            best, chosen, chosen_pages = score, label, cpages
                    s["alt_rect"] = None
                    pages = chosen_pages
                    if len(candidates) > 1:
                        res.pick["outline"] = chosen
                        res.pick["outline_cuts"] = best[0]
                    if settings.split_spreads:
                        res.pick.setdefault("split", len(pages))
                kept = []
                for page in pages:
                    surface_ok, m_surface = quality.surface_checks(
                        page, max_texture=settings.max_texture,
                        min_paper=settings.min_paper)
                    if settings.illum_mode == "classical":
                        page = gpu_ops.scan_finish_gpu(page, device=dev)
                    elif settings.illum_mode == "doctr":
                        page = illum.auto_contrast(page)
                    # strip of table / neighbouring page at the frame edge; the
                    # GPU path needs its own copy of this, as it has its own loop
                    if settings.trim_edges:
                        from .crop import trim_borders

                        page, edge_info = trim_borders(page)
                        res.trim = edge_info
                    content_ok, m_content = quality.content_checks(
                        page, settings.min_ink, settings.min_lines)
                    res.content = {**m_surface, **m_content}
                    if surface_ok and content_ok:
                        kept.append(page)
                if not kept:
                    res.status = "rejected"
                    res.reason = res.reason or "no page content (ink/lines/paper)"
                    continue
                for i, page in enumerate(kept):
                    page = _finish_size(page, settings.scan_long_side)
                    # orientation on the page as written: the GPU path decided on
                    # the pre-warp sheet and left pages sideways while reporting 0
                    if settings.auto_orient:
                        # One pass, on the page as written. Two passes (an early one
                        # on the rectified sheet plus this) measured worse: 13 of 128
                        # misoriented in it6 against 7 with this alone.
                        if settings.fix_tilt:
                            page = _tilt_final(page)
                        page, _ang = _orient_final(page, detector, settings.orient_url,
                                                   settings.orient_file, str(s["path"]))
                        if _ang in _ROTATE:
                            res.rotation = _ang
                        if settings.deskew:
                            page, _sk = _deskew_final(page)
                            res.pick["deskew_final"] = round(_sk, 2)
                    page = _apply_trim(page, str(s["path"]), settings.trim_file)
                    suffix = "" if len(kept) == 1 else f"_p{i + 1}"
                    out_path = _write_page(out_dir, s["path"].stem, suffix, page, settings)
                    res.outputs.append(str(out_path))
                    if settings.save_debug and s["img"] is not None:
                        dbg = s["img"].copy()
                        cv2.polylines(dbg, [s["quad"].points.astype(np.int32)], True,
                                      (0, 0, 255), 12)
                        cv2.imwrite(str(out_dir / f"{s['path'].stem}{suffix}_debug.jpg"), dbg,
                                    [cv2.IMWRITE_JPEG_QUALITY, 80])
                res.pages = len(kept)
                res.status = "ok"
            except Exception as exc:  # noqa: BLE001
                res.status, res.reason = "error", repr(exc)
    except Exception as exc:  # noqa: BLE001
        failure = repr(exc)
    finally:
        per_image = (time.time() - t_batch) / max(1, len(results))
        for res in results:
            res.elapsed_s = round(per_image, 2)
            if res.status == "error" and not res.reason:
                res.reason = failure or "gpu path produced no result"
        states.clear()
        live.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return results


def process_image(path: str | Path, out_dir: str | Path, detector,
                  settings: Settings) -> PageResult:
    if settings.gpu_path and detector.device.type == "cuda":
        try:
            return process_image_gpu(path, out_dir, detector, settings)
        except Exception as exc:  # noqa: BLE001 - never take the batch down
            res = PageResult(source=str(path), status="error", reason=repr(exc))
            return res
    path = Path(path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = PageResult(source=str(path), status="error")

    try:
        img = load_image(path, min_long_side=4200)
    except Exception as exc:  # noqa: BLE001
        res.reason = f"load failed: {exc}"
        return res

    try:
        route = None
        if settings.route_url:
            route = router.decide(img, settings.route_url)
            res.route = route.kind
            if route.kind == "not_page" and route.confidence >= 0.6:
                res.status, res.reason = "rejected", "router: not a page"
                return res
        sheets = rectified_sheets(img, detector, settings, page=path)
        if not sheets:
            res.status, res.reason = "rejected", "no page mask"
            return res
        first = sheets[0]
        res.quad = first[1].round(2).tolist()
        res.area_frac = round(first[2], 4)
        res.rectangularity = round(first[3], 4)
        if first[2] < settings.min_quad_area:
            res.status, res.reason = "rejected", "page too small in frame"
            return res
        if first[3] < settings.min_rectangularity:
            res.status, res.reason = "rejected", "boundary not page-like"
            return res

        outputs: list[tuple[np.ndarray, int, int]] = []
        for s_idx, (rect, quad_pts, _af, _rq) in enumerate(sheets):
            if settings.auto_orient:
                angle = orientation.detect_rotation_fast(rect, device=str(detector.device))
                if angle == 90:
                    rect = cv2.rotate(rect, cv2.ROTATE_90_CLOCKWISE)
                elif angle == 180:
                    rect = cv2.rotate(rect, cv2.ROTATE_180)
                elif angle == 270:
                    rect = cv2.rotate(rect, cv2.ROTATE_90_COUNTERCLOCKWISE)
                res.rotation = angle

            if settings.dewarp == "doctr":
                rect = detector.rectify(rect)
                res.dewarp = "doctr"
            elif settings.dewarp == "dewnet":
                if not hasattr(detector, "dewnet"):
                    from .models import DewarpNetDewarper
                    detector.dewnet = DewarpNetDewarper(device=str(detector.device))
                rect = detector.dewnet.rectify(rect)
                res.dewarp = "dewnet"
            elif settings.dewarp == "uvdoc":
                from .models import UVDocDewarper
                rect = UVDocDewarper().rectify(rect)
                res.dewarp = "uvdoc"
            elif settings.dewarp == "best":
                # No single model wins: on three pages measured from source,
                # "none" won once, DocTr once, DewarpNet once. So every
                # candidate is produced, the ones that keep the text are kept,
                # and the straightest of those is used.
                from .models import DewarpNetDewarper, UVDocDewarper
                if not hasattr(detector, "dewnet"):
                    detector.dewnet = DewarpNetDewarper(device=str(detector.device))
                cands = {"none": rect}
                from . import depthwarp
                names = [("doctr", detector.rectify), ("dewnet", detector.dewnet.rectify),
                         ("uvdoc", UVDocDewarper().rectify)]
                if settings.use_depth:
                    names.append(("depth", lambda im: depthwarp.rectify(im)[0]))
                for name, fn in names:
                    try:
                        cands[name] = fn(rect)
                    except Exception:  # noqa: BLE001
                        continue
                # Tesseract is the cost here, not the GPU (which sat at 6-10 %):
                # one line-detection pass per candidate, and the OCR confidence
                # only when it is the chosen criterion.
                from .sharp import row_sharpness
                from .detect import text_lines
                from .blocks import blocks_of
                scored = []
                for name, cand in cands.items():
                    gray = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY)
                    ink = float((255.0 - gray.astype(np.float32)).mean())
                    if settings.pick_metric == "drift":
                        # score by the rule itself: the median distance of the
                        # text blocks from rectangles, negated so higher is better
                        blocks = blocks_of(text_lines(cand))
                        drifts = sorted(b.rect_error for b in blocks)
                        score = -(drifts[len(drifts) // 2]) if drifts else -1e6
                    else:
                        score = row_sharpness(cand)
                    scored.append((name, cand, score, ink))
                # a candidate that cropped the page keeps less ink; a candidate
                # that blurred it loses sharpness. Text must be there first.
                most_ink = max(x[3] for x in scored)
                keep = [x for x in scored if x[3] >= 0.85 * most_ink] or scored
                if settings.pick_metric == "ocr" and len(keep) > 1:
                    confs = {n: ocr_quality(c) for n, c, _, _ in keep}
                    best_conf = max(confs.values())
                    keep = [x for x in keep if confs[x[0]] >= best_conf - 2.0]
                    name, rect, sharp, ink = max(keep, key=lambda x: x[2])
                    # `confs` only holds the candidates that survived the ink filter,
                    # and the report lists every candidate scored: indexing it directly
                    # raised KeyError('uvdoc') and silently failed those pages in every
                    # "best" run — 8 to 9 of every 100 sources.
                    res.pick = {"ocr": round(confs[name], 1), "sharp": round(sharp, 1),
                                "of": {n: [round(confs[n], 1) if n in confs else None,
                                           round(v, 1)]
                                       for n, _, v, _ in scored}}
                else:
                    name, rect, sharp, ink = max(keep, key=lambda x: x[2])
                    res.pick = {"sharp": round(sharp, 1),
                                "of": {n: [0.0, round(v, 1)] for n, _, v, _ in scored}}
                res.dewarp = name

            if settings.deskew:
                rect, _ = orientation.deskew(rect, max_angle=10.0)
            if settings.align_axes:
                from .aad import rotate_to_align

                rect, _ai = rotate_to_align(rect)
                res.pick["align"] = _ai
            if settings.straighten_edges:
                from .edges import straighten_edge

                rect, _edge_info = straighten_edge(rect, side="left")
                res.pick["edge_shear"] = _edge_info
            if settings.fix_tilt:
                from .vlines import vertical_drift, rectify as _vrect

                _t0 = vertical_drift(rect)["tilt_deg"]
                rect, _ti = _vrect(rect)
                if _ti.get("corrected"):
                    res.pick["tilt"] = {"before": round(_t0, 2) if _t0 is not None else None,
                                        "after": vertical_drift(rect)["tilt_deg"]}

            # the sheet is flat now; what is left is the paper's own bow, which
            # only the text lines can measure — and a picture has no lines to
            # measure, so the grid must not be forced onto it
            kind = page_kind(rect, settings)
            res.kind = kind
            text_page = kind in ("single_text", "single_text_curled", "unknown")
            if settings.line_straighten and text_page and kind != "graphic":
                # The grid is only kept when tesseract agrees: the measured bow
                # can fall while the text gets worse (IMG_20251211_164318 lost
                # 14 OCR points that way), so the downstream metric decides.
                cand, line_info = lines.unwarp(rect)
                if line_info.get("corrected"):
                    if ocr_quality(cand) > ocr_quality(rect) + settings.line_min_gain:
                        rect = cand
                    else:
                        line_info["rejected"] = "ocr_no_gain"
                res.lines = line_info

            if settings.illum_mode == "doctr":
                rect = detector.illuminate(rect)

            # saturated background (bed sheet, table cloth) that survived segmentation
            if settings.trim_background:
                rect = trim_background(rect)

            # spreads were already split at the gutter, before the warp, so each
            # page got its own homography; splitting again here only re-cuts
            # pages whose shadow happens to look like a spine
            split_here = settings.split_spreads and not settings.split_sheets
            pages = [rect]
            if split_here:
                pages, _split_info = spine.split_without_losing_text(rect)
                res.pick["split"] = _split_info
            kept = []
            for page in pages:
                surface_ok, m_surface = quality.surface_checks(
                    page, max_texture=settings.max_texture, min_paper=settings.min_paper)
                if settings.illum_mode == "classical":
                    page = illum.scan_finish(page)
                elif settings.illum_mode == "doctr":
                    page = illum.auto_contrast(page)
                # whatever the sheet lies on, left at the frame edge by the crop:
                # a table strip or a sliver of the neighbouring page. Per page,
                # after the split, so a spread's two halves are trimmed on their
                # own edges. Undone when it costs OCR.
                if settings.trim_edges:
                    from .crop import trim_borders

                    page, edge_info = trim_borders(page)
                    res.trim = edge_info
                content_ok, m_content = quality.content_checks(page, settings.min_ink,
                                                               settings.min_lines)
                res.content = {**m_surface, **m_content}
                if surface_ok and content_ok:
                    kept.append(page)
            for i, page in enumerate(kept):
                outputs.append((page, s_idx, i if len(kept) > 1 else -1))
        if not outputs:
            res.status, res.reason = "rejected", res.reason or "no page content (ink/lines/paper)"
            return res
        multi_sheet = len(sheets) > 1
        for page, s_idx, p_idx in outputs:
            page = _finish_size(page, settings.scan_long_side)
            # Check orientation on the page as it will be written, not on an
            # intermediate buffer: the GPU path decides on the pre-warp sheet and
            # was leaving 34 of 148 pages sideways or upside down while reporting
            # rotation 0. One classifier pass here costs ~10 ms and cannot disagree
            # with the pixels that get saved.
            if settings.auto_orient:
                if settings.fix_tilt:
                    page = _tilt_final(page)
                page, final_angle = _orient_final(page, detector, settings.orient_url,
                                                  settings.orient_file, str(path))
                if final_angle in _ROTATE:
                    res.rotation = final_angle
                if settings.deskew:
                    page, _sk = _deskew_final(page)
                    res.pick["deskew_final"] = round(_sk, 2)
            suffix = ""
            if multi_sheet:
                suffix += f"_s{s_idx + 1}"
            if p_idx >= 0:
                suffix += f"_p{p_idx + 1}"
            out_path = _write_page(out_dir, path.stem, suffix, page, settings)
            res.outputs.append(str(out_path))
            if settings.save_debug:
                dbg = img.copy()
                q = sheets[s_idx][1]
                cv2.polylines(dbg, [q.astype(np.int32)], True, (0, 0, 255), 12)
                cv2.imwrite(str(out_dir / f"{path.stem}{suffix}_debug.jpg"), dbg,
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
        res.pages = len(outputs)
        res.status = "ok"
    except Exception as exc:  # noqa: BLE001
        res.status, res.reason = "error", repr(exc)
    finally:
        res.elapsed_s = round(time.time() - t0, 2)
        if detector.device.type == "cuda":
            import torch
            torch.cuda.empty_cache()
    return res


def ocr_text(img_bgr: np.ndarray, max_side: int = 1600) -> tuple[str, float, int]:
    """Recognised text, its mean confidence, and the word count."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    small = (cv2.resize(img_bgr, (int(w * scale), int(h * scale)),
                        interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        tmp = fh.name
    cv2.imwrite(tmp, small)
    def _run(psm: str) -> str:
        cmd = ["tesseract", tmp, "stdout", "--psm", psm]
        if orientation.ocr_lang():
            cmd += ["-l", orientation.ocr_lang()]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout

    try:
        out = _run("3")
        # Automatic page segmentation returns nothing on photo-heavy spreads: measured on
        # a two-page layout it gave 0 characters against 3068 for sparse text. Without
        # this fallback any comparison involving an unsplit spread was measuring the
        # layout analyser's opinion of the page, not its text.
        if len(out.strip()) < 32:
            alt = _run("11")
            if len(alt.strip()) > len(out.strip()):
                out = alt
    except Exception:  # noqa: BLE001
        return "", 0.0, 0
    finally:
        Path(tmp).unlink(missing_ok=True)
    words = out.split()
    return out, ocr_quality(img_bgr, max_side), len(words)


def keeps_text(before: np.ndarray, after: np.ndarray, min_chars: float = 0.95,
               max_conf_drop: float = float("inf")) -> tuple[bool, dict]:
    """Does this correction still produce the page's words?

    Confidence is the wrong question: OCR reads a warped page perfectly well,
    and a resampled one slightly worse, so confidence measures legibility, not
    straightness — and it is what an earlier gate used, wrongly. What the
    correction must not do is *lose content*: crop a column, blank a region,
    smear a line out of recognition. So the test is the transcription itself —
    how many characters of the original survive.
    """
    text_a, conf_a, words_a = ocr_text(before)
    text_b, conf_b, words_b = ocr_text(after)
    a = " ".join(text_a.split())
    b = " ".join(text_b.split())
    common = 0
    if a and b:
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        common = sum(block.size for block in sm.get_matching_blocks())
    kept = common / max(1, len(a))
    # character-overlap is too strict on a resampled image (re-OCR jitters at
    # margins: a fully preserved page measured 0.755); what must not happen is
    # *losing* words — a cropped column or a blanked region shows up as a
    # collapse in the count, not as a shift in glyphs
    enough_words = words_b >= 0.85 * max(1, words_a)
    ok = enough_words and (len(b) >= 0.8 * len(a) if a else True)
    return ok, {"chars_kept": round(kept, 3), "words": [words_a, words_b],
                "conf": [round(conf_a, 1), round(conf_b, 1)]}


_ROTATE4 = ((0, None), (90, cv2.ROTATE_90_CLOCKWISE),
            (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE))


def choose_upright(page: np.ndarray, min_gain: float = 1.25) -> tuple[np.ndarray, int]:
    """Pick the rotation that OCRs best, not the one the detector prefers.

    Walk-warped pages defeat the geometric orientation detectors -- one benchmark page
    came out as `30 AM3T2I2 NAñO 30 OIGUA 3109`, its own text reversed, with the detector
    reporting 0. Recognised-character count times confidence over the four rotations is a
    slower signal but it is the one that cannot be fooled by a mirrored layout, so it is
    used as the final word, and only when it wins by a clear margin.
    """
    best = None
    scored = []
    for angle, code in _ROTATE4:
        cand = page if code is None else cv2.rotate(page, code)
        text, conf, _ = ocr_text(cand)
        score = len(text) * max(conf, 1.0)
        scored.append((score, angle, code))
        if best is None or score > best[0]:
            best = (score, angle, code)
    base = next(s for s, a, _ in scored if a == 0)
    if best[1] != 0 and base > 0 and best[0] >= min_gain * base:
        code = best[2]
        return (page if code is None else cv2.rotate(page, code)), best[1]
    return page, 0

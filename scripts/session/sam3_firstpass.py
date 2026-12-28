"""Measure SAM3 text-prompt first-pass boundary proposals against verified loops.

Pass 0 of the iteration protocol: a prompting segmentation model proposes the page
boundary; the even QA pass annotates its defects; the odd fix pass (a VLM) refines.
SAM3 supports open-vocabulary text prompts (concepts). This script tests prompt
variants and reports boundary chamfer distance to the verified loop.

Usage: sam3_firstpass.py STEM [STEM...]
   or: sam3_firstpass.py --all (reads work/sam_firstpass.json keys if present)
Writes work/sam3_firstpass.json and overlay work/sam3_{stem}.jpg
"""
import json
import pathlib
import sys

import cv2
import numpy as np
import torch
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "session"))
from sam3.model_builder import build_sam3_image_model  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402


# --- upstream SAM3 dtype workaround -----------------------------------------
# sam3/perflib/fused.py unconditionally casts the MLP to bfloat16, so with a
# float32 model fc1 returns bf16 while the following layers stay float32
# ("mat1 and mat2 must have the same dtype").  Match the model's dtype instead.
import sam3.model.vitdet as _sam3_vitdet  # noqa: E402
import torch as _torch  # noqa: E402


def _sam3_addmm_act(activation, linear, mat1):
    bias = linear.bias.detach().to(linear.weight.dtype)
    mat2 = linear.weight.detach()
    mat1 = mat1.to(mat2.dtype)
    y = _torch.ops.aten._addmm_activation(
        bias, mat1.reshape(-1, mat1.shape[-1]), mat2.t(), beta=1, alpha=1,
        use_gelu=(activation in (_torch.nn.functional.gelu, _torch.nn.GELU)))
    return y.view(mat1.shape[:-1] + (y.shape[-1],))


_sam3_vitdet.addmm_act = _sam3_addmm_act
# ---------------------------------------------------------------------------

WORK = pathlib.Path("/home/asdf/pagedewarp/work")
SRC = WORK / "pages100"
CKPT = "/mnt/vmroot/models/sam3/sam3.pt"

PROMPTS = [
    "paper",
    "sheet of paper",
    "document",
    "page",
    "magazine page",
    "printed paper",
]


def resample(c, n=256):
    c = np.asarray(c, float)
    cc = np.r_[c, c[:1]]
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(cc, axis=0).T))]
    if d[-1] <= 0:
        return c[:1].repeat(n, axis=0)
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.stack([np.interp(t, d, cc[:, 0]), np.interp(t, d, cc[:, 1])], axis=1)


def chamfer(a, b):
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return float(d.min(axis=1).mean()), float(d.min(axis=1).max())


def boundary(mask):
    m = (mask > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cc = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)


def verified_poly(stem, shape):
    rec = json.load(open(WORK / f"loop_{stem}.json"))
    p = np.array(rec["points"], float)
    if p.max() > 1.5:
        p = p / np.array([shape[1], shape[0]])
    return p * [shape[1], shape[0]]


def run_prompt(processor, img_pil, state, prompt, orig_shape, small_shape):
    out = processor.set_text_prompt(prompt=prompt, state=state)
    masks = out.get("masks")
    scores = out.get("scores")
    if masks is None or len(masks) == 0:
        return 0, None
    scores = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
    masks_np = masks.detach().cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
    best_i = int(np.argmax(scores))
    m = masks_np[best_i]
    while m.ndim > 2:
        m = m[0]
    m = cv2.resize(m.astype(np.uint8), (small_shape[1], small_shape[0]), interpolation=cv2.INTER_NEAREST)
    b = boundary(m)
    if b is None:
        return len(scores), None
    # scale boundary from small to original image coordinate system
    sx = orig_shape[1] / small_shape[1]
    sy = orig_shape[0] / small_shape[0]
    b = np.stack([b[:, 0] * sx, b[:, 1] * sy], axis=1)
    return len(scores), (b, float(scores[best_i]))


def main():
    stems = sys.argv[1:]
    if not stems or stems == ["--all"]:
        p = WORK / "sam_firstpass.json"
        if p.exists():
            stems = list(json.load(open(p)).keys())
    if not stems:
        print("no stems")
        return
    print("loading SAM3...", file=sys.stderr)
    model = build_sam3_image_model(checkpoint_path=CKPT, load_from_HF=False,
                                   device="cuda" if torch.cuda.is_available() else "cpu",
                                   eval_mode=True)
    processor = Sam3Processor(model, device="cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for stem in stems:
        img = cv2.imread(str(SRC / f"{stem}.jpg"))
        if img is None:
            print(f"{stem}: unreadable")
            continue
        orig_shape = img.shape
        hs, ws = img.shape[:2]
        scale = min(1.0, 1400.0 / max(hs, ws))
        small_bgr = cv2.resize(img, (int(ws * scale), int(hs * scale)), interpolation=cv2.INTER_AREA)
        small_pil = Image.fromarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))
        ver = resample(verified_poly(stem, orig_shape))
        state = processor.set_image(small_pil)
        row = {}
        for prompt in PROMPTS:
            try:
                n, res = run_prompt(processor, small_pil, state, prompt, orig_shape, small_bgr.shape[:2])
            except Exception as e:
                row[prompt] = {"error": str(e)[:200]}
                continue
            if res is None:
                row[prompt] = {"n_masks": n, "chamfer_mean_px": None}
                continue
            b, score = res
            r = resample(b)
            mean, mx = chamfer(r, ver)
            row[prompt] = {"n_masks": n, "score": round(score, 3),
                           "chamfer_mean_px": round(mean, 1),
                           "chamfer_max_px": round(mx, 1)}
            if prompt == PROMPTS[1]:
                ov = img.copy()
                cv2.polylines(ov, [r.astype(int)], True, (0, 0, 255), 6)
                cv2.polylines(ov, [ver.astype(int)], True, (0, 255, 0), 4)
                cv2.imwrite(str(WORK / f"sam3_{stem}.jpg"),
                            cv2.resize(ov, (1400, int(1400 * ov.shape[0] / ov.shape[1]))))
        out[stem] = row
        print(stem, json.dumps(row))
    json.dump(out, open(WORK / "sam3_firstpass.json", "w"), indent=1)


if __name__ == "__main__":
    main()

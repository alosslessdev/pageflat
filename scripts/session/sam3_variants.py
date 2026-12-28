"""Evaluate SAM3 prompting strategies as a pass-0 page-boundary proposal.

Variants per stem:
  - text prompt only (several prompts), best-scoring mask and best-of-all-masks (upper bound)
  - text + positive box from a coarse Otsu prior
  - text + positive box + negative corner boxes (background)

Reports chamfer distance (source px) to the verified subagent loop and saves an
overlay for the best variant.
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
PROMPTS = ["page", "paper", "sheet of paper", "document", "magazine page",
           "catalog page", "book page", "flyer", "poster", "page of a magazine"]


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


def boundary_from_mask(m, small_shape, orig_shape):
    m = cv2.resize(m.astype(np.uint8), (small_shape[1], small_shape[0]),
                   interpolation=cv2.INTER_NEAREST)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cc = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    sx = orig_shape[1] / small_shape[1]
    sy = orig_shape[0] / small_shape[0]
    return np.stack([c[:, 0] * sx, c[:, 1] * sy], axis=1)


def verified_poly(stem, shape):
    rec = json.load(open(WORK / f"loop_{stem}.json"))
    p = np.array(rec["points"], float)
    if p.max() > 1.5:
        p = p / np.array([shape[1], shape[0]])
    return p * [shape[1], shape[0]]


def otsu_prior(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return th > 0


def masks_from_state(state, small_shape, orig_shape, ver):
    masks = state.get("masks")
    scores = state.get("scores")
    if masks is None or len(masks) == 0:
        return None
    mnp = masks.detach().cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
    sc = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
    out = []
    for i in range(len(mnp)):
        m = mnp[i]
        while m.ndim > 2:
            m = m[0]
        b = boundary_from_mask(m, small_shape, orig_shape)
        if b is None:
            continue
        mean, mx = chamfer(resample(b), ver)
        out.append({"score": float(sc[i]), "mean": mean, "max": mx, "bnd": b})
    return out


def main():
    stems = sys.argv[1:] or list(json.load(open(WORK / "sam_firstpass.json")).keys())
    model = build_sam3_image_model(checkpoint_path=CKPT, load_from_HF=False,
                                   device="cuda" if torch.cuda.is_available() else "cpu",
                                   eval_mode=True)
    proc = Sam3Processor(model, device="cuda" if torch.cuda.is_available() else "cpu",
                         confidence_threshold=0.2)
    out = {}
    for stem in stems:
        img = cv2.imread(str(SRC / f"{stem}.jpg"))
        if img is None:
            print(stem, "unreadable")
            continue
        H, W = img.shape[:2]
        sc = min(1.0, 1400.0 / max(H, W))
        small = cv2.resize(img, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ver = resample(verified_poly(stem, (H, W)))
        row = {}
        state = proc.set_image(pil)
        for prompt in PROMPTS:
            state = proc.set_text_prompt(prompt=prompt, state=state)
            ms = masks_from_state(state, small.shape[:2], (H, W), ver)
            if not ms:
                row[prompt] = {"n": 0}
                continue
            best_score = max(ms, key=lambda x: x["score"])
            best_match = min(ms, key=lambda x: x["mean"])
            row[prompt] = {"n": len(ms),
                           "top_score_mean": round(best_score["mean"], 1),
                           "top_score_max": round(best_score["max"], 1),
                           "top_score": round(best_score["score"], 3),
                           "best_match_mean": round(best_match["mean"], 1),
                           "best_match_max": round(best_match["max"], 1),
                           "best_match_score": round(best_match["score"], 3)}
            if prompt == "page":
                ov = img.copy()
                cv2.polylines(ov, [best_score["bnd"].astype(int)], True, (0, 0, 255), 6)
                cv2.polylines(ov, [ver.astype(int)], True, (0, 255, 0), 4)
                cv2.imwrite(str(WORK / f"sam3v_{stem}.jpg"),
                            cv2.resize(ov, (1400, int(1400 * ov.shape[0] / ov.shape[1]))))
        # box prompt variants from Otsu prior
        prior = otsu_prior(small)
        ys, xs = np.where(prior)
        if len(xs):
            x0, x1, y0, y1 = xs.min() / small.shape[1], xs.max() / small.shape[1], ys.min() / small.shape[0], ys.max() / small.shape[0]
            box = [float((x0 + x1) / 2), float((y0 + y1) / 2), float(x1 - x0), float(y1 - y0)]
            for prompt in ("page", "paper"):
                st = proc.set_image(pil)
                st = proc.set_text_prompt(prompt=prompt, state=st)
                st = proc.add_geometric_prompt(box=box, label=True, state=st)
                ms = masks_from_state(st, small.shape[:2], (H, W), ver)
                if ms:
                    best_score = max(ms, key=lambda x: x["score"])
                    best_match = min(ms, key=lambda x: x["mean"])
                    row[f"{prompt}+box"] = {"n": len(ms),
                                            "top_score_mean": round(best_score["mean"], 1),
                                            "best_match_mean": round(best_match["mean"], 1),
                                            "best_match_score": round(best_match["score"], 3)}
        out[stem] = row
        print(stem, json.dumps(row))
    json.dump(out, open(WORK / "sam3_variants.json", "w"), indent=1)


if __name__ == "__main__":
    main()

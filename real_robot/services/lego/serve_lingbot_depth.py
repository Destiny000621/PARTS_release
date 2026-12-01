"""lingbot-depth vial detector service (backend "lingbot_depth", 2026-08-04).

Depth-completion perception lane: RGB (+ optional aligned sensor depth +
intrinsics) -> metric depth (MDM ViT-L/14) -> table-plane raised-blob geometry
-> vial detections with TRUE-3D standing/fallen classification. Built for the
two measured SAM3 blind spots: the transparent tube (SAM3's mask only catches
the cap -> fallen vials read "standing") and verdict staleness (SAM3 ~1.7 s/
verdict on a saturated server vs ~0.11 s here on GPU).

Benchmark (2026-08-03, GT frames, RGB-only mode): standing/fallen 5/6 with the
raw classifier, 6/6 with the min-size gate below; GPU 112 ms median, CPU ~13 s.

Run (GPU when the box has ~2 GB free; CPU works for functional tests):
    /path/to/lingbot-venv/bin/python $PARTS_ROOT/real_robot/services/lego/serve_lingbot_depth.py \
        --port 8115 --device cuda
Client: perception.make_vial_detector(backend="lingbot_depth")  (SUBRL_LINGBOT_URL
overrides http://127.0.0.1:8115).
"""

from __future__ import annotations

import argparse
import base64
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

# Vial geometry gates (meters; vial = ~7.5 cm tall, cap ~2.5 cm across)
MIN_LONG_M = 0.02          # smaller = rack-hole speck / noise (fixed the 1 miss)
MAX_LONG_M = 0.13          # larger = table edge / scene structure, not a vial
FALLEN_ELONG = 2.0         # footprint aspect: lying tube vs compact cap
FALLEN_MIN_LONG_M = 0.05
PROT_M = 0.012             # raised above the table plane by at least this
DEFAULT_FX = 615.0         # RealSense 640x480 color intrinsics (client may override)

app = FastAPI()
MODEL = None
DEV = "cpu"


def _patch_cpu_attention():
    """xformers kernels are CUDA-only; on CPU swap in SDPA with a materialized
    block-diagonal mask (same numerics, slower)."""
    import mdm.model.dinov2_rgbd.layers.attention as A

    def sdpa_mea(q, k, v, attn_bias=None):
        qq, kk, vv = (t.transpose(1, 2) for t in (q, k, v))
        mask = None
        if attn_bias is not None:
            mask = (attn_bias.materialize((qq.shape[0], qq.shape[1], qq.shape[2], kk.shape[2]),
                                          dtype=qq.dtype, device=qq.device)
                    if hasattr(attn_bias, "materialize") else attn_bias)
        return F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask).transpose(1, 2)

    A.memory_efficient_attention = sdpa_mea


class DetectRequest(BaseModel):
    image_base64: str                      # PNG/JPEG, RGB or BGR-as-encoded
    depth_base64: str | None = None        # optional uint16 PNG, aligned, mm or 100um
    depth_scale: float = 0.001             # meters per depth unit
    fx: float = DEFAULT_FX
    fy: float = DEFAULT_FX
    cx: float | None = None
    cy: float | None = None


def _classify(depth: np.ndarray, rgb: np.ndarray, fx: float, fy: float):
    """The EXACT GPU-benchmarked classifier (2026-08-03, 6/6 on the GT set):
    table plane (masked median) -> raised blobs -> CENTER-NEAREST blob only ->
    size + elongation gates -> one primary verdict. Multi-blob counting was
    tried and reverted (RGB-only depth halos at 224-640 px make peripheral
    gating unreliable; robust counts await the real D405 depth input mode).
    Returns [] or [one detection]."""
    H, W = depth.shape
    dark = rgb.mean(axis=2) < 60           # gripper fingers / dark structures
    core = depth[H // 6:5 * H // 6, W // 6:5 * W // 6]
    valid = core[~dark[H // 6:5 * H // 6, W // 6:5 * W // 6]]
    if valid.size < 100:
        return []
    table = float(np.median(valid))
    prot = table - depth                   # raised toward the camera
    blob = (prot > PROT_M) & (~dark)
    blob[:, :W // 8] = blob[:, -W // 8:] = False
    n, lab, stats, cent = cv2.connectedComponentsWithStats(blob.astype(np.uint8))
    best, bestd = None, 1e9
    for i in range(1, n):
        if stats[i, 4] < 40 or stats[i, 4] > 0.2 * H * W:
            continue
        dist = float(np.hypot(cent[i][0] - W / 2, cent[i][1] - H / 2))
        if dist < bestd:
            best, bestd = i, dist
    if best is None:
        return []
    ys, xs = np.where(lab == best)
    z = float(depth[ys, xs].mean())
    w_m = (xs.max() - xs.min()) * z / fx
    h_m = (ys.max() - ys.min()) * z / fy
    long_m = max(w_m, h_m)
    if long_m < MIN_LONG_M or long_m > MAX_LONG_M:
        return []
    elong = long_m / max(min(w_m, h_m), 1e-3)
    pose = "fallen" if (elong > FALLEN_ELONG and long_m > FALLEN_MIN_LONG_M) else "standing"
    return [{"bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
             "pose": pose, "long_m": round(float(long_m), 4),
             "elong": round(float(elong), 2),
             "prot_m": round(float(prot[ys, xs].max()), 4),
             "center": [float(cent[best][0]), float(cent[best][1])]}]


@app.post("/detect")
def detect(req: DetectRequest):
    t0 = time.time()
    buf = np.frombuffer(base64.b64decode(req.image_base64), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    if req.depth_base64:
        dbuf = np.frombuffer(base64.b64decode(req.depth_base64), np.uint8)
        d_in = cv2.imdecode(dbuf, cv2.IMREAD_UNCHANGED).astype(np.float32) * req.depth_scale
        depth_in = torch.from_numpy(d_in)[None]
    else:
        depth_in = torch.zeros(1, H, W)    # RGB-only completion (benchmarked mode)
    cx = req.cx if req.cx is not None else W / 2.0
    cy = req.cy if req.cy is not None else H / 2.0
    K = torch.tensor([[[req.fx, 0.0, cx], [0.0, req.fy, cy], [0.0, 0.0, 1.0]]])
    img = torch.from_numpy(rgb).float().permute(2, 0, 1)[None] / 255.0
    with torch.no_grad():
        out = MODEL.infer(img.to(DEV), depth_in=depth_in.to(DEV), intrinsics=K.to(DEV))
    depth = out["depth"].squeeze().float().cpu().numpy()
    dets = _classify(depth, rgb, req.fx, req.fy)
    standing = [d for d in dets if d["pose"] == "standing"]
    fallen = [d for d in dets if d["pose"] == "fallen"]
    # primary bbox = center-nearest STANDING blob (grasp-target convention),
    # else center-nearest of any
    def _dist(d):
        return (d["center"][0] - W / 2) ** 2 + (d["center"][1] - H / 2) ** 2
    primary = min(standing or dets, key=_dist) if dets else None
    return {"found": bool(dets), "standing_count": len(standing),
            "fallen_count": len(fallen),
            "bbox": primary["bbox"] if primary else None,
            "pose": primary["pose"] if primary else None,
            "detections": dets, "elapsed_s": round(time.time() - t0, 3),
            "backend": "lingbot_depth", "device": DEV}


@app.get("/health")
def health():
    return {"ok": True, "device": DEV}


def main():
    global MODEL, DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8115)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    DEV = args.device
    if DEV == "cpu":
        _patch_cpu_attention()
    from mdm.model.v2 import MDMModel
    MODEL = MDMModel.from_pretrained("robbyant/lingbot-depth-pretrain-vitl-14-v0.5").to(DEV).eval()
    print(f"[lingbot-depth] model loaded on {DEV}; serving :{args.port}/detect", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

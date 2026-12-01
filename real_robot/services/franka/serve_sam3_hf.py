"""SAM3 perception server (:8114) — HF-transformers backend, cap-x wire contract.

Drop-in replacement for cap-x's ``launch_sam3_server.py`` on stations without a
cap-x checkout: same endpoint, same payloads, backed by the gated ``facebook/sam3``
checkpoint via transformers (promptable concept segmentation with a text prompt).

    POST /segment  {"image_base64": <b64 PNG/JPEG bytes>, "text_prompt": "..."}
      -> {"results": [{"box": [x1,y1,x2,y2], "score": float,
                       "mask_base64": <b64 uint8 H*W>, "shape": [h, w],
                       "area_frac": float}, ...]}
    GET /healthz  -> {"ok": true, "model": ..., "device": ...}

Prereq: ``huggingface-cli login`` with an account granted access to facebook/sam3.

Run:
    ~/venvs/subrl/bin/python real_robot/services/franka/serve_sam3_hf.py --port 8114
"""

# NOTE: no `from __future__ import annotations` — FastAPI cannot resolve
# stringified annotations for the function-local SegmentRequest model (the
# request body silently degrades to a query param and every call 422s).
import base64
import dataclasses
import io

import numpy as np
import tyro


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8114
    model: str = "facebook/sam3"
    device: str = "cuda"
    score_threshold: float = 0.05  # return low-score hits too; clients filter
    max_results: int = 16


def main(args: Args) -> None:
    import torch
    import uvicorn
    from fastapi import FastAPI
    from PIL import Image
    from pydantic import BaseModel
    from transformers import Sam3Model, Sam3Processor

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"loading {args.model} on {device} ...")
    processor = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device).eval()
    print("model ready")

    app = FastAPI()

    class SegmentRequest(BaseModel):
        image_base64: str
        text_prompt: str

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "model": args.model, "device": device}

    @app.post("/segment")
    def segment(req: SegmentRequest) -> dict:
        img = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
        w, h = img.size
        inputs = processor(images=img, text=req.text_prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        res = processor.post_process_instance_segmentation(
            outputs,
            threshold=args.score_threshold,
            mask_threshold=0.5,
            target_sizes=[(h, w)],
        )[0]
        results = []
        masks = res.get("masks")
        boxes = res.get("boxes")
        scores = res.get("scores")
        n = 0 if scores is None else min(len(scores), args.max_results)
        order = [] if n == 0 else torch.argsort(scores, descending=True)[:n].tolist()
        for i in order:
            mask = masks[i].to(torch.uint8).cpu().numpy() if masks is not None else None
            box = (
                [float(x) for x in boxes[i].tolist()]
                if boxes is not None
                else _mask_box(mask)
            )
            results.append(
                {
                    "box": box,
                    "score": float(scores[i]),
                    "mask_base64": (
                        "" if mask is None else base64.b64encode(mask.tobytes()).decode()
                    ),
                    "shape": [h, w],
                    "area_frac": 0.0 if mask is None else float(mask.sum()) / float(h * w),
                }
            )
        return {"results": results}

    def _mask_box(mask: np.ndarray | None) -> list[float]:
        if mask is None or not mask.any():
            return [0.0, 0.0, 0.0, 0.0]
        ys, xs = np.nonzero(mask)
        return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main(tyro.cli(Args))

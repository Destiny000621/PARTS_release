"""Local DINOv2 alignment-verifier service for the earbud-insert sub-task
(user 2026-08-15: replace the VLM reward verifier — latency contaminated
rollouts and gemini produced a live false-success).

Serves the head trained by train_dinov2_verifier.py:
  POST /verify {"left_b64": ..., "right_b64": ...}   (JPEG base64, no data: prefix)
    -> {"aligned": bool, "prob": float, "threshold": float, "ms": float}
  GET /healthz -> {"ok": true, "n_samples": ..., "threshold": ...}

Run (CPU, ~70 ms/verdict; GPU left to the policy serve):
  ~/venvs/sam3/bin/python serve_dinov2_verifier.py --port 8118
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch

PARTS_ROOT = pathlib.Path(os.environ.get("PARTS_ROOT", pathlib.Path(__file__).resolve().parents[2]))
HEAD = PARTS_ROOT / "checkpoints" / "dinov2_align_head.npz"
IMAGENET_MU = np.array([0.485, 0.456, 0.406])
IMAGENET_SD = np.array([0.229, 0.224, 0.225])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8118)
    args = ap.parse_args()

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
    torch.set_num_threads(4)
    head = np.load(HEAD)
    kind = str(head["kind"]) if "kind" in head else "logistic"
    mu, sd, thr = head["mu"], head["sd"], float(head["threshold"])
    if kind == "mlp":
        w1, b1 = torch.tensor(head["w1"]), torch.tensor(head["b1"])
        w2, b2 = torch.tensor(head["w2"]), torch.tensor(head["b2"])

        def head_logit(f):
            x = torch.tensor((f - mu) / sd, dtype=torch.float32)
            h = torch.relu(x @ w1.T + b1)
            return float((h @ w2.T + b2).reshape(-1)[0])
    else:
        w, b = head["w"], float(head["b"])

        def head_logit(f):
            return float(((f - mu) / sd) @ w + b)
    print(f"[dinov2-verifier] {kind} head: {int(head['n_samples'])} samples, "
          f"threshold {thr:.3f}, cv recall {int(head['cv_recall_at_thr'])}/{int(head['n_pos'])}, "
          f"cv FP {int(head['cv_fp_at_thr'])}")

    def embed(jpeg_b64: str) -> np.ndarray:
        buf = np.frombuffer(base64.b64decode(jpeg_b64), np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        img = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
        img = (img - IMAGENET_MU) / IMAGENET_SD
        x = torch.tensor(img.transpose(2, 0, 1)[None], dtype=torch.float32)
        with torch.no_grad():
            return model(x).numpy()[0]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/healthz"):
                self._send(200, {"ok": True, "n_samples": int(head["n_samples"]),
                                 "threshold": thr})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/verify"):
                self._send(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n))
                t0 = time.monotonic()
                f = np.concatenate([embed(req["left_b64"]), embed(req["right_b64"])])
                prob = float(1 / (1 + np.exp(-head_logit(f))))
                self._send(200, {"aligned": bool(prob > thr), "prob": round(prob, 4),
                                 "threshold": thr,
                                 "ms": round((time.monotonic() - t0) * 1000, 1)})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": str(e)[:200]})

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), H)
    print(f"[dinov2-verifier] listening on :{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()

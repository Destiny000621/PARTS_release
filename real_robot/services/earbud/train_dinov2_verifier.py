"""Train the local DINOv2 alignment verifier for the earbud-insert sub-task
(user 2026-08-15: VLM verdict latency contaminates rollouts + gemini produced
a live false-success — replace the reward verifier with a fast local model).

Data: SubRL-VLA/data/earbud_fail_corpus/align_frames.json (32 human-confirmed)
    + live_frames.json (harvested from live sessions, user-corrected labels).
Features: frozen DINOv2 ViT-S/14 CLS embeddings, LEFT+RIGHT wrist concatenated
    (768-d), CPU (~35 ms/frame -> ~70 ms/verdict).
Eval: GROUPED cross-validation (folds = source episode/scene — near-duplicate
    frames of one scene never straddle train/test). Operating threshold chosen
    for ZERO false-successes on pooled CV predictions (reward safety first).
Output: SubRL-VLA/checkpoints/dinov2_align_head.npz
    {w, b, mu, sd, threshold, meta...} for the serving script.

Run:  ~/venvs/sam3/bin/python train_dinov2_verifier.py
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import time

import cv2
import numpy as np
import torch

PARTS_ROOT = pathlib.Path(os.environ.get("PARTS_ROOT", pathlib.Path(__file__).resolve().parents[3]))
CORPUS = PARTS_ROOT / "data" / "earbud_fail_corpus"
OUT = PARTS_ROOT / "checkpoints" / "dinov2_align_head.npz"
IMAGENET_MU = np.array([0.485, 0.456, 0.406])
IMAGENET_SD = np.array([0.229, 0.224, 0.225])


def group_of(tag: str) -> str:
    """Scene/episode group for CV folds (no near-dup leakage)."""
    if tag.startswith("live"):
        return re.match(r"(live\d+_ep\d+)", tag).group(1)
    if "isneg" in tag or "ispos" in tag:
        return "demo_" + re.search(r"is(?:neg|pos)_(\d+)", tag).group(1)
    m = re.search(r"(?:alF|alE|alP)_(\d+_\d+)", tag)
    return "eval_" + (m.group(1) if m else tag)


def main() -> None:
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
    torch.set_num_threads(8)

    def embed(path: pathlib.Path) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        img = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
        img = (img - IMAGENET_MU) / IMAGENET_SD
        x = torch.tensor(img.transpose(2, 0, 1)[None], dtype=torch.float32)
        with torch.no_grad():
            return model(x).numpy()[0]

    samples = []
    for name in ("align_frames.json", "live_frames.json"):
        p = CORPUS / name
        if not p.exists():
            continue
        for fr in json.loads(p.read_text()):
            lp, rp = CORPUS / fr["left"], CORPUS / fr["right"]
            if not (lp.exists() and rp.exists()):
                continue
            samples.append((fr["tag"], bool(fr["truth_held"]), lp, rp))
    print(f"dataset: {len(samples)} dual-view samples, "
          f"{sum(1 for s in samples if s[1])} seated")

    t0 = time.time()
    X = np.stack([np.concatenate([embed(lp), embed(rp)]) for _, _, lp, rp in samples])
    y = np.array([int(t) for _, t, _, _ in samples])
    groups = np.array([group_of(t) for t, _, _, _ in samples])
    print(f"features {X.shape} in {time.time()-t0:.0f}s "
          f"({(time.time()-t0)/max(1,2*len(samples))*1000:.0f} ms/frame)")

    def train_logistic(Xtr, ytr, l2=1.0, iters=800, lr=0.1):
        w = np.zeros(Xtr.shape[1]); b = 0.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(Xtr @ w + b)))
            g = p - ytr
            w -= lr * (Xtr.T @ g / len(ytr) + l2 * w / len(ytr))
            b -= lr * g.mean()
        return ("logistic", w, b)

    def train_mlp(Xtr, ytr, hidden=256, epochs=300, lr=1e-3, seed=0):
        # 2026-08-16: the linear probe plateaued against the hard negatives
        # (wrong-pose/gemini-fooled scenes) — small MLP head, torch CPU.
        import torch
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.ReLU(),
            torch.nn.Dropout(0.3), torch.nn.Linear(hidden, 1))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        xt = torch.tensor(Xtr, dtype=torch.float32)
        yt = torch.tensor(ytr, dtype=torch.float32)
        lossf = torch.nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            opt.zero_grad()
            loss = lossf(net(xt).reshape(-1), yt)
            loss.backward(); opt.step()
        net.eval()
        return ("mlp", net)

    def predict(model, Xte):
        if model[0] == "logistic":
            _, w, b = model
            return 1 / (1 + np.exp(-(Xte @ w + b)))
        import torch
        with torch.no_grad():
            return torch.sigmoid(model[1](
                torch.tensor(Xte, dtype=torch.float32)).reshape(-1)).numpy()

    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    # grouped 10-fold CV (scene-level folds; leave-one-group-out is too slow
    # for the MLP at 169 groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    fold_of = {g: i % 10 for i, g in enumerate(rng.permutation(uniq))}
    fold = np.array([fold_of[g] for g in groups])

    results = {}
    for name, fit in (("logistic", train_logistic), ("mlp", train_mlp)):
        probs = np.zeros(len(y))
        for f in range(10):
            te = fold == f
            probs[te] = predict(fit(Xn[~te], y[~te]), Xn[te])
        neg_max = probs[y == 0].max()
        thr = max(0.5, float(neg_max) + 1e-6)
        tp = int(((probs > thr) & (y == 1)).sum())
        acc05 = int(((probs > 0.5) == y.astype(bool)).sum())
        # near-zero-FP alternative: allow 1% FP for a recall reading
        thr99 = max(0.5, float(np.quantile(probs[y == 0], 0.99)) + 1e-6)
        tp99 = int(((probs > thr99) & (y == 1)).sum())
        fp99 = int(((probs > thr99) & (y == 0)).sum())
        results[name] = (thr, tp, acc05, probs)
        print(f"[{name}] grouped-CV @0.5: {acc05}/{len(y)} | zero-FP thr {thr:.3f}: "
              f"recall {tp}/{int(y.sum())} | 1%-FP thr {thr99:.3f}: "
              f"recall {tp99}/{int(y.sum())} (FP {fp99})")

    best = max(results, key=lambda k: results[k][1])
    thr, tp, acc05, probs = results[best]
    fps05 = [samples[i][0] for i in range(len(y)) if y[i] == 0 and probs[i] > 0.5]
    print(f"WINNER: {best} | false-successes @0.5: {fps05[:12]}"
          f"{' ...' if len(fps05) > 12 else ''}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if best == "logistic":
        _, w, b = train_logistic(Xn, y)
        np.savez(OUT, kind="logistic", w=w, b=b, mu=mu, sd=sd, threshold=thr,
                 n_samples=len(y), n_pos=int(y.sum()), cv_recall_at_thr=tp, cv_fp_at_thr=0)
    else:
        model = train_mlp(Xn, y)[1]
        sd_ = model.state_dict()
        np.savez(OUT, kind="mlp", mu=mu, sd=sd, threshold=thr,
                 w1=sd_["0.weight"].numpy(), b1=sd_["0.bias"].numpy(),
                 w2=sd_["3.weight"].numpy(), b2=sd_["3.bias"].numpy(),
                 n_samples=len(y), n_pos=int(y.sum()), cv_recall_at_thr=tp, cv_fp_at_thr=0)
    print(f"saved {best} head -> {OUT}")


if __name__ == "__main__":
    main()

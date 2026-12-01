"""Learner-wire smoke for the Franka port (no robot, CPU, scratch ports).

Validates the full SubRL data path with Franka dimensions (z 2048 / proprio 10 /
action 10 / chunk 50): subrl_rl_service boots and spawns the openpi-RLT replay
child, /infer serves a (50, 10) zero residual pre-warmup, RLTTransition pushes to
/extend are accepted and journaled, /episode advances the warmup counter, the
TD3+BC learner starts updating once warmup passes, and /infer keeps serving.

Run:  SUBRL_RLT_SRC=~/Desktop/openpi-RLT/rlt_online_rl/src \
      ~/venvs/subrl/bin/python real_robot/services/smoke_franka_wire.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
import requests
from openpi_client import msgpack_numpy

HERE = pathlib.Path(__file__).resolve().parent
LEARNER = "http://127.0.0.1:9105"
REPLAY = "http://127.0.0.1:9106"
Z, P, C, A = 2048, 10, 50, 10


def _window(ep: int, k: int, done: bool, reward: float) -> dict:
    rew = np.zeros(C, np.float32)
    if done:
        rew[-1] = reward
    return {
        "z_rl": np.random.randn(Z).astype(np.float32),
        "proprio": np.random.randn(P).astype(np.float32),
        "ref_chunk": np.random.randn(C, A).astype(np.float32),
        "action_chunk": np.clip(np.random.randn(C, A), -1, 1).astype(np.float32),
        "rewards": rew,
        "done": bool(done),
        "next_z_rl": np.random.randn(Z).astype(np.float32),
        "next_proprio": np.random.randn(P).astype(np.float32),
        "next_ref_chunk": np.random.randn(C, A).astype(np.float32),
        "source": 1,
        "collection_phase": "online_rl",
        "success": int(done and reward > 0),
        "intervention_flag": False,
        "episode_id": ep,
        "step_id": k,
    }


def _infer() -> np.ndarray:
    payload = {
        "z_rl": np.random.randn(Z).astype(np.float32),
        "proprio": np.random.randn(P).astype(np.float32),
        "ref_chunk": np.random.randn(C, A).astype(np.float32),
        "request_id": uuid.uuid4().hex,
        "deterministic": False,
        "timestamp": time.time(),
    }
    r = requests.post(
        f"{LEARNER}/infer",
        data=msgpack_numpy.Packer().pack(payload),
        headers={"Content-Type": "application/octet-stream"},
        timeout=10,
    )
    r.raise_for_status()
    return np.asarray(msgpack_numpy.unpackb(r.content)["refined_chunk"], np.float32)


def main() -> None:
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="subrl_smoke_"))
    env = dict(os.environ)
    env.setdefault(
        "SUBRL_RLT_SRC", str(pathlib.Path.home() / "Desktop/openpi-RLT/rlt_online_rl/src")
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            str(HERE / "subrl_rl_service.py"),
            "--port", "9105", "--replay-url", REPLAY, "--device", "cpu", "--no-wandb",
            "--z-dim", str(Z), "--proprio-dim", str(P), "--action-dim", str(A),
            "--chunk-len", str(C), "--hidden", "512",
            "--utd", "2", "--batch-size", "64",
            "--warmup-min", "20", "--warmup-episodes", "5", "--update-interval-s", "0.2",
            "--skill", "smoke", "--snapshot-dir", str(scratch / "ckpt"),
            "--replay-journal", str(scratch / "replay_journal.pkl"),
        ],
        env=env,
    )
    try:
        for _ in range(60):
            try:
                if requests.get(f"{LEARNER}/healthz", timeout=1).ok:
                    break
            except Exception:  # noqa: BLE001, S110, PERF203
                time.sleep(0.5)
        else:
            raise RuntimeError("learner never came up (check ~/subrl_runs/replay.log)")

        chunk = _infer()
        assert chunk.shape == (C, A), chunk.shape
        assert not chunk.any(), "pre-warmup residual must be exactly zero"
        print(f"[smoke] /infer pre-warmup: shape {chunk.shape}, all-zero  OK")

        for ep in range(8):  # > warmup-episodes, > warmup-min windows
            windows = [_window(ep, k, k == 3, float(ep % 2)) for k in range(4)]
            r = requests.post(
                f"{REPLAY}/extend",
                data=msgpack_numpy.Packer().pack({"transitions": windows}),
                headers={"Content-Type": "application/octet-stream"},
                timeout=10,
            )
            r.raise_for_status()
            requests.post(
                f"{LEARNER}/episode",
                json={"episode": ep, "reward": float(ep % 2), "steps": 8, "outcome": "smoke"},
                timeout=5,
            ).raise_for_status()
        stats = requests.get(f"{REPLAY}/stats", timeout=5).json()
        assert stats["size"] >= 32, stats
        print(f"[smoke] replay accepted {stats['size']} windows, journal {stats['journal_path']}")

        deadline = time.monotonic() + 60
        updates = 0
        while time.monotonic() < deadline:
            updates = requests.get(f"{LEARNER}/healthz", timeout=5).json()["updates"]
            if updates > 0:
                break
            time.sleep(1.0)
        assert updates > 0, "learner never updated after warmup — check gating"
        print(f"[smoke] learner updating (updates={updates})")

        chunk = _infer()
        assert chunk.shape == (C, A) and np.isfinite(chunk).all()
        print(f"[smoke] /infer post-update: shape {chunk.shape}, |res| max {abs(chunk).max():.3f}")
        print("FRANKA LEARNER-WIRE SMOKE PASSED")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()

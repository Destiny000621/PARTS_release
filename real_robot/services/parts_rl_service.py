"""PARTS — Policy Adaptation with RL on Targeted Subtasks.

Real-robot actor (/infer) and online/offline TD3+BC learner in one process.
A reference-conditioned residual actor adapts selected action coordinates of a
frozen VLA. The replay service stores chunk transitions with explicit arm,
visual-feature, action-mask, and execution-horizon contracts. Human labels or
validated success verifiers provide terminal rewards through the robot collector.

Run from this directory (torch, numpy, requests, and openpi_client are required):
  python parts_rl_service.py --replay-url http://127.0.0.1:9102 --port 9101

The legacy subrl_rl_service.py entry point, SubRLLearner class name, replay
locations under ~/subrl_runs, and existing W&B project defaults remain compatible.
Use --no-learner --no-with-replay for checkpoint-only evaluation. The robot-side
configuration must also disable exploration and replay collection for evaluation.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from parts_side_contract import (parse_control_side, require_control_side,
                                 parse_visual_feature, require_visual_feature,
                                 parse_execute_steps, require_execute_steps, parse_valid_steps,
                                 require_wire_action_mask)

# Spawned replay child (if any): module-global so the learner loop's hard
# exits (_os._exit) can reap it — os._exit bypasses main()'s finally, which
# orphaned the child on the offline-complete path (review 2026-08-19).
_REPLAY_PROC = None


def _kill_replay_child() -> None:
    if _REPLAY_PROC is not None and _REPLAY_PROC.poll() is None:
        _REPLAY_PROC.terminate()      # journal is on disk (written per push)


try:
    from openpi_client import msgpack_numpy
except ImportError:  # fall back to limb's vendored copy WITHOUT importing the limb package
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "limb" / "limb" / "vendor"))
    from openpi_client import msgpack_numpy  # limb/limb/vendor/openpi_client (needs pip msgpack)


# ---- networks: reference-conditioned chunk actor and twin critics ----------------
def _mlp(inp, hidden, layers, out):
    dims = [inp] + [hidden] * layers + [out]
    mods = []
    for i in range(len(dims) - 1):
        mods.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            mods.append(nn.ReLU())
    return nn.Sequential(*mods)


class ChunkActor(nn.Module):
    def __init__(self, z_dim, p_dim, C, a_dim, hidden=256, layers=2):
        super().__init__()
        self.C, self.a_dim = C, a_dim
        self.z_proj = nn.Linear(z_dim, 256); self.z_ln = nn.LayerNorm(256)
        self.p_proj = nn.Linear(p_dim, 64); self.p_ln = nn.LayerNorm(64)
        self.r_proj = nn.Linear(C * a_dim, 256); self.r_ln = nn.LayerNorm(256)
        self.trunk = _mlp(256 + 64 + 256, hidden, layers, C * a_dim)

    def forward(self, z, p, ref):
        b = z.shape[0]
        zf = self.z_ln(self.z_proj(z))
        pf = torch.tanh(self.p_ln(self.p_proj(p)))
        rf = torch.tanh(self.r_ln(self.r_proj(ref.reshape(b, -1))))
        return torch.tanh(self.trunk(torch.cat([zf, pf, rf], -1))).reshape(b, self.C, self.a_dim)


class QNet(nn.Module):
    def __init__(self, z_dim, p_dim, C, a_dim, hidden=256, layers=2):
        super().__init__()
        self.z_proj = nn.Linear(z_dim, 256); self.z_ln = nn.LayerNorm(256)
        self.p_proj = nn.Linear(p_dim, 64); self.p_ln = nn.LayerNorm(64)
        self.a_proj = nn.Linear(C * a_dim, 256); self.a_ln = nn.LayerNorm(256)
        self.trunk = _mlp(256 + 64 + 256, hidden, layers, 1)

    def forward(self, z, p, a):
        b = z.shape[0]
        zf = self.z_ln(self.z_proj(z))
        pf = torch.tanh(self.p_ln(self.p_proj(p)))
        af = torch.tanh(self.a_ln(self.a_proj(a.reshape(b, -1))))
        return self.trunk(torch.cat([zf, pf, af], -1)).squeeze(-1)


def parse_action_mask(value, action_dim: int) -> tuple[float, ...]:
    """Select trainable residual coordinates without changing the wire/network shape."""
    if value is None:
        value = [1.0] * action_dim
    elif isinstance(value, str):
        value = value.split(",")
    try:
        mask = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("action mask must be a comma-separated list of 0 or 1") from exc
    if mask.shape != (action_dim,) or not np.isin(mask, [0.0, 1.0]).all() or not mask.any():
        raise ValueError(f"action mask must contain {action_dim} binary 0/1 values "
                         "with at least one enabled coordinate")
    return tuple(float(x) for x in mask)


def replay_contract_path(journal_path) -> pathlib.Path:
    journal = pathlib.Path(journal_path).expanduser()
    return journal.with_name(journal.name + ".contract.json")


def read_replay_contract(path: pathlib.Path) -> dict:
    """Read an explicit action-space identity; never infer one from stored rewards."""
    try:
        contract = json.loads(path.read_text())
        if contract["schema_version"] != 1:
            raise ValueError("unsupported schema_version")
        dims = {name: contract[name] for name in ("z_dim", "proprio_dim", "chunk_len", "action_dim")}
        if any(type(value) is not int or value <= 0 for value in dims.values()):
            raise ValueError("dimensions must be positive integers")
        # A sidecar, unlike a legacy checkpoint, must explicitly state its mask.
        if contract["action_mask"] is None:
            raise ValueError("action_mask is required")
        mask = parse_action_mask(contract["action_mask"], dims["action_dim"])
        side = parse_control_side(contract.get("control_side"))
        feature = parse_visual_feature(contract.get("visual_feature"))
        execute_steps = parse_execute_steps(contract.get("execute_steps"), dims["chunk_len"])
        identity = {"schema_version": 1, **dims, "action_mask": list(mask)}
        if side is not None:
            identity["control_side"] = side
        if feature is not None:
            identity["visual_feature"] = feature
        if execute_steps is not None:
            identity["execute_steps"] = execute_steps
        return identity
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError(f"Invalid replay contract {path}: {exc}") from exc


def ensure_replay_contract(args) -> pathlib.Path | None:
    """Refuse foreign replay before startup; establish identity only for empty data."""
    if args.no_learner:
        return None  # inference must not create or relabel a training journal
    mask = parse_action_mask(getattr(args, "action_mask", None), args.action_dim)
    side = parse_control_side(getattr(args, "control_side", None))
    feature = parse_visual_feature(getattr(args, "visual_feature", None))
    execute_steps = parse_execute_steps(getattr(args, "execute_steps", None), args.chunk_len)
    journal_value = getattr(args, "replay_journal", None)
    if not journal_value:
        if all(mask) and side is None and feature is None and execute_steps is None:
            return None  # historical all-coordinate training can use remote replay
        raise RuntimeError("Masked or explicit side/feature training requires --replay-journal "
                           "with an explicit replay contract")
    journal = pathlib.Path(journal_value).expanduser()
    path = replay_contract_path(journal)
    expected = {"schema_version": 1, "action_mask": list(mask),
                **{name: int(getattr(args, name))
                   for name in ("z_dim", "proprio_dim", "chunk_len", "action_dim")}}
    if side is not None:
        expected["control_side"] = side
    if feature is not None:
        expected["visual_feature"] = feature
    if execute_steps is not None:
        expected["execute_steps"] = execute_steps

    def check_existing():
        actual = read_replay_contract(path)
        if actual != expected:
            raise RuntimeError(f"Replay contract mismatch for {journal}: "
                               f"stored {actual}, requested {expected}. Use a new run/journal; "
                               "the existing replay and contract were not changed.")
        return path

    if path.exists():
        return check_existing()
    if journal.exists() and journal.stat().st_size > 0:
        if all(mask) and side is None and feature is None and execute_steps is None:
            return None  # preserve legacy all-coordinate data without certifying it
        raise RuntimeError(f"Replay {journal} contains legacy data but has no {path.name}. "
                           "Refusing masked or explicit side/feature training on unverified replay; "
                           "use a new run/journal.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as stream:
            stream.write(json.dumps(expected, indent=2) + "\n")
    except FileExistsError:
        return check_existing()  # another startup won creation; never overwrite it
    print(f"[replay] established action-space contract: {path}", flush=True)
    return path


def check_external_masked_replay(args) -> None:
    """External replay needs the same identity gate as the managed child path."""
    side = parse_control_side(getattr(args, "control_side", None))
    feature = parse_visual_feature(getattr(args, "visual_feature", None))
    execute_steps = parse_execute_steps(getattr(args, "execute_steps", None), args.chunk_len)
    if args.no_learner or args.with_replay or (side is None and feature is None and execute_steps is None and all(parse_action_mask(
            getattr(args, "action_mask", None), args.action_dim))):
        return
    import requests
    expected = pathlib.Path(args.replay_journal).expanduser().resolve()
    try:
        response = requests.get(f"{args.replay_url}/stats", timeout=2.0)
        response.raise_for_status()
        stats = response.json()
        value = stats.get("journal_path")
        actual = pathlib.Path(value).expanduser().resolve() if value else None
        require_control_side(side, stats.get("control_side"), "external replay")
        require_visual_feature(feature, stats.get("visual_feature"), "external replay")
        require_execute_steps(execute_steps, stats.get("execute_steps"), "external replay")
    except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"Cannot verify external masked replay at {args.replay_url}: {exc}") from exc
    if actual != expected:
        raise RuntimeError(f"External replay journal mismatch: {actual or 'UNKNOWN'}; "
                           f"expected {expected}. Refusing to train against a foreign replay.")


def valid_step_counts(batch, chunk_len, *, required=False):
    """Validate temporal metadata before touching model or reward-reservoir state."""
    raw_done = np.asarray(batch["done"]).reshape(-1)
    raw_valid = batch.get("valid_steps")
    if raw_valid is None:
        return [parse_valid_steps(None, chunk_len, required=required)] * len(raw_done)
    raw_valid = np.asarray(raw_valid)
    if raw_valid.shape != (len(raw_done),):
        raise ValueError("valid_steps must have one scalar count per batch row")
    return [parse_valid_steps(value, chunk_len, done=done) for value, done in zip(raw_valid, raw_done)]


class PARTSLearner:
    """Sub-task chunk TD3+BC (RLT-style, frozen VLA): trains ONLY on the verifier-rewarded
    sub-task transitions the limb collector pushes; ships actor params to /infer."""

    def __init__(self, args):
        self.a = args
        self.control_side = parse_control_side(getattr(args, "control_side", None))
        self.visual_feature = parse_visual_feature(getattr(args, "visual_feature", None))
        self.execute_steps = parse_execute_steps(getattr(args, "execute_steps", None), args.chunk_len)
        self.action_mask = parse_action_mask(getattr(args, "action_mask", None), args.action_dim)
        self.active_action_dim = int(sum(self.action_mask))
        d = (args.z_dim, args.proprio_dim, args.chunk_len, args.action_dim)
        hid = int(getattr(args, "hidden", 256))
        self.actor = ChunkActor(*d, hidden=hid); self.actor_t = ChunkActor(*d, hidden=hid)
        self.q1, self.q2 = QNet(*d, hidden=hid), QNet(*d, hidden=hid)
        self.q1_t, self.q2_t = QNet(*d, hidden=hid), QNet(*d, hidden=hid)
        self.dev = torch.device(getattr(args, "device", "cpu"))
        self._action_mask = torch.tensor(self.action_mask, device=self.dev).reshape(1, 1, -1)
        for net in (self.actor, self.actor_t, self.q1, self.q2, self.q1_t, self.q2_t):
            net.to(self.dev)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.q1_t.load_state_dict(self.q1.state_dict()); self.q2_t.load_state_dict(self.q2.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=args.lr)
        self.opt_c = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=args.lr)
        self.disc = torch.tensor([args.gamma ** i for i in range(args.chunk_len)], device=self.dev)
        # RLinf stability knob (adopted 2026-07-12, docs/rlinf_rlt_comparison.md verdict):
        # max grad-norm for critic+actor; 0 disables (= pre-2026-07-12 behavior).
        self.clip_grad = float(getattr(args, "clip_grad", 0.0))
        self.updates = 0
        self.param_version = 0
        self.lock = threading.Lock()
        self._warned_warmup_zero = False

    # -- actor inference (called by /infer) ---------------------------------------
    @torch.no_grad()
    def infer(self, z, p, ref, deterministic):
        # ZERO residual until the learner has trained (on-robot regression 2026-07-08
        # run 164734: the randomly-initialized actor's gripper residual flickered the
        # squeeze effort below LOAD_HOLD, the verifier's 15-frame stable-hold streak
        # never completed, and every episode timed out unrewarded). Warmup rollouts
        # are pure frozen-pi0.5, exactly like RLT's base-policy warmup collection.
        if self.updates == 0:
            if not self._warned_warmup_zero:
                self._warned_warmup_zero = True
                print("[actor] learner untrained (warmup) -> serving ZERO residual "
                      "(pure pi0.5) until updates begin", flush=True)
            return np.zeros((self.a.chunk_len, self.a.action_dim), np.float32)
        t = lambda x, dim: torch.as_tensor(np.asarray(x, np.float32), device=self.dev).reshape(1, *dim)
        z = t(z if np.asarray(z).size else np.zeros(self.a.z_dim), (self.a.z_dim,))
        p = t(p, (self.a.proprio_dim,))
        ref = t(ref, (self.a.chunk_len, self.a.action_dim))
        with self.lock:
            mu = self.actor(z, p, ref)
        if not deterministic:
            mu = torch.clamp(mu + self.a.fixed_std * torch.randn_like(mu), -1.0, 1.0)
        mu = mu * self._action_mask
        return mu[0].cpu().numpy().astype(np.float32)

    # -- one TD3+BC update on a sampled batch --------------------------------------
    def save(self, path) -> None:
        try:
            torch.save({"actor": self.actor.state_dict(), "q1": self.q1.state_dict(),
                        "q2": self.q2.state_dict(), "actor_t": self.actor_t.state_dict(),
                        "q1_t": self.q1_t.state_dict(), "q2_t": self.q2_t.state_dict(),
                        "updates": self.updates, "param_version": self.param_version,
                        "action_mask": list(self.action_mask), "control_side": self.control_side,
                        "visual_feature": self.visual_feature, "execute_steps": self.execute_steps},
                       str(path) + ".tmp")
            pathlib.Path(str(path) + ".tmp").replace(path)
        except Exception as e:
            print(f"[ckpt] save failed: {e}", flush=True)

    def load(self, path) -> bool:
        try:
            ck = torch.load(path, map_location=self.dev)
        except Exception:
            return False
        try:
            require_control_side(self.control_side, ck.get("control_side"), "checkpoint")
            require_visual_feature(self.visual_feature, ck.get("visual_feature"), "checkpoint")
            require_execute_steps(self.execute_steps, ck.get("execute_steps"), "checkpoint")
            # Legacy checkpoints trained every coordinate. A matching tensor shape
            # alone cannot establish compatibility with a gripper-only lineage.
            incoming_mask = parse_action_mask(ck.get("action_mask"), self.a.action_dim)
            if incoming_mask != self.action_mask:
                raise ValueError(f"action mask {incoming_mask} differs from {self.action_mask}")
            updates = int(ck.get("updates", 0))
            param_version = int(ck.get("param_version", 0))
            if updates < 0 or param_version < 0:
                raise ValueError("negative checkpoint counters")
            # Validate every network before mutating any of them. A late mismatch
            # otherwise leaves the actor loaded and the critics partly random.
            for name in ("actor", "q1", "q2", "actor_t", "q1_t", "q2_t"):
                current, incoming = getattr(self, name).state_dict(), ck[name]
                if current.keys() != incoming.keys() or any(
                        current[k].shape != incoming[k].shape for k in current):
                    raise ValueError(f"{name}: incompatible network keys or shapes")
                if any(not torch.isfinite(value).all() for value in incoming.values()):
                    raise ValueError(f"{name}: non-finite checkpoint weights")
            for name in ("actor", "q1", "q2", "actor_t", "q1_t", "q2_t"):
                getattr(self, name).load_state_dict(ck[name])
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as e:
            # review 2026-08-16: a checkpoint trained at a DIFFERENT chunk_len
            # (C=50 v2 ckpt vs --chunk-len 25 relaunch) used to crash the
            # service at boot with an uncaught size mismatch. Refuse the
            # incompatible weights without changing the initialized networks.
            print(f"[ckpt] !!! checkpoint {path} is INCOMPATIBLE with this "
                  f"config — refusing to load. ({str(e).splitlines()[0][:160]})",
                  flush=True)
            return False
        self.updates = updates
        self.param_version = param_version
        print(f"[ckpt] resumed: updates={self.updates} param_version={self.param_version}", flush=True)
        return True

    def update(self, batch):
        require_visual_feature(self.visual_feature, batch.get("visual_feature"), "learner batch")
        require_execute_steps(self.execute_steps, batch.get("execute_steps"), "learner batch")
        C = self.a.chunk_len
        valid = valid_step_counts(batch, C, required=self.execute_steps is not None)
        temporal_mask = (torch.arange(C, device=self.dev)[None, :] <
                         torch.as_tensor(valid, device=self.dev)[:, None]).unsqueeze(-1)
        # HARD SHAPE GATE (review 2026-08-16: a C=25 replay sampled into C=50
        # nets threw inside update(), the blanket except retried forever, and
        # a whole robot session collected with ZERO training — fail LOUD and
        # fatally instead).
        _rw = np.asarray(batch.get("rewards"))
        if _rw.ndim >= 1 and _rw.shape[-1] != self.a.chunk_len:
            import os as _os
            print(f"[learner] !!! FATAL: replay serves C={_rw.shape[-1]} windows "
                  f"but this learner was launched with --chunk-len "
                  f"{self.a.chunk_len}. Relaunch with --chunk-len "
                  f"{_rw.shape[-1]} (earbud v2 = 25).", flush=True)
            _kill_replay_child()
            _os._exit(3)
        g = lambda k, dt=np.float32: torch.as_tensor(np.asarray(batch[k], dt), device=self.dev)
        z, p, ref = g("z_rl"), g("proprio"), g("ref_chunk")
        act, rew = g("action_chunk"), g("rewards")
        # Apply to every replay source, including imported demonstrations. Critics
        # must see the same residual coordinates the runtime can execute.
        act = act * self._action_mask * temporal_mask
        rew = rew * temporal_mask.squeeze(-1)
        done = torch.as_tensor(np.asarray(batch["done"], np.float32), device=self.dev).reshape(-1)
        nz, npp, nref = g("next_z_rl"), g("next_proprio"), g("next_ref_chunk")
        C = self.a.chunk_len

        with torch.no_grad():
            na = self.actor_t(nz, npp, nref)
            na = torch.clamp(na + self.a.fixed_std * torch.randn_like(na), -1, 1)
            na = na * self._action_mask
            nq = torch.min(self.q1_t(nz, npp, na), self.q2_t(nz, npp, na))
            target = (rew * self.disc[None, :]).sum(-1) + (1 - done) * (self.a.gamma ** C) * nq
        q1, q2 = self.q1(z, p, act), self.q2(z, p, act)
        closs = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_c.zero_grad(); closs.backward()
        cgn = None
        if self.clip_grad > 0:
            cgn = float(torch.nn.utils.clip_grad_norm_(
                list(self.q1.parameters()) + list(self.q2.parameters()), self.clip_grad))
        self.opt_c.step()

        aloss = torch.tensor(0.0)
        if self.updates % self.a.actor_update_period == 0:
            keep = (torch.rand(len(z), 1, 1, device=self.dev) > self.a.ref_dropout).float()
            pred = self.actor(z, p, ref * keep) * self._action_mask * temporal_mask
            # BC anchor IN RESIDUAL SPACE: the actor's tanh output is a correction the
            # agent scales by +/-bound around pi0.5, so "stay near the frozen VLA" =
            # anchor to ZERO residual. (Anchoring to `ref` — absolute joint radians —
            # was a unit bug: tanh would saturate toward the joint SIGNS. RLT anchors
            # to ref because ITS actor predicts the absolute chunk; ours does not.)
            # SUCCESS-WEIGHTED BC (user 2026-08-16: "why didn't subrl update
            # toward success episodes' policy?" — the zero anchor never pulled
            # toward them; only the slow Q pathway did). Rows from SUCCESSFUL
            # episodes (success=1 stamped on every window since 2026-08-16)
            # are behavior-cloned toward their EXECUTED residuals; failure
            # rows keep the zero anchor. --succ-bc-clone 0 restores pure zero.
            if getattr(self.a, "succ_bc_clone", 1):
                # PURE FILTERED BC (user 2026-08-17: "we need to stay close to
                # success rl rollouts' policy distribution", NOT to pi0.5 —
                # its solo success rate is <20%, and a zero-anchor on failure
                # rows suppressed corrections exactly in the states that need
                # them). bc_weight clones SUCCESS rows toward their executed
                # residuals, normalized over success rows only so the pull's
                # scale doesn't dilute with batch mix; failure rows get
                # --bc-fail-weight toward zero (default 0 = no pi0.5 anchor:
                # failure regions are shaped by the critic + the network's
                # interpolation from nearby successes).
                succ = torch.as_tensor(
                    np.asarray(batch.get("success", np.zeros(len(act))), np.float32),
                    device=self.dev).reshape(-1, 1, 1)
                n_s = (succ * temporal_mask).sum().clamp(min=1.0)
                n_f = ((1.0 - succ) * temporal_mask).sum().clamp(min=1.0)
                bc_succ = ((pred - act).pow(2) * succ).sum() / (n_s * self.active_action_dim)
                bc_fail = (pred.pow(2) * (1.0 - succ)).sum() / (n_f * self.active_action_dim)
                bc = bc_succ + (float(getattr(self.a, "bc_fail_weight", 0.0))
                                / max(self.a.bc_weight, 1e-6)) * bc_fail
            else:
                bc = pred.pow(2).sum() / (temporal_mask.sum().clamp(min=1) * self.active_action_dim)
            q_pi = self.q1(z, p, pred)
            if self.a.td3bc_alpha > 0:
                # OPT-IN TD3+BC lambda normalization: qw = alpha / mean|Q| keeps the
                # BC:Q ratio constant as Q grows. OFF by default — both reference
                # stacks (openpi-RLT trainer.py, EXPO-FT) use FIXED weights.
                qw = self.a.td3bc_alpha / (q_pi.abs().mean().detach() + 1e-6)
            else:
                qw = self.a.q_weight
            aloss = self.a.bc_weight * bc - qw * q_pi.mean()
            with self.lock:
                self.opt_a.zero_grad(); aloss.backward()
                if self.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.clip_grad)
                self.opt_a.step()
                self.param_version += 1
            for tgt, src in ((self.actor_t, self.actor), (self.q1_t, self.q1), (self.q2_t, self.q2)):
                for tp, sp in zip(tgt.parameters(), src.parameters()):
                    tp.data.mul_(1 - self.a.tau).add_(self.a.tau * sp.data)
        self.updates += 1
        m = {"critic_loss": float(closs), "actor_loss": float(aloss),
             "q1_mean": float(q1.mean()), "target_q_mean": float(target.mean()),
             "batch_reward_rate": float((rew.max(-1).values > 0).float().mean())}
        if cgn is not None:
            m["critic_grad_norm"] = cgn      # PRE-clip norm — Q-stability telemetry
        return m


# Legacy imports and checkpoints may refer to this class name.
SubRLLearner = PARTSLearner


def _journal_episode_count(journal_path, fallback: int) -> int:
    """TRUE episode count in the replay journal = done=True terminals (each
    episode contributes exactly one). Episode ids restart per limb session,
    so max_episode_id undercounts (live 2026-08-16: 18 real episodes in the
    journal, only 11 distinct ids). One boot-time scan; unreadable journal
    falls back to the id estimate."""
    try:
        import pickle
        n = 0
        with open(pathlib.Path(journal_path).expanduser(), "rb") as f:
            while True:
                try:
                    o = pickle.load(f)
                except EOFError:
                    break
                for tr in (o if isinstance(o, list) else [o]):
                    try:
                        if bool(np.asarray(tr.get("done")).any()):
                            n += 1
                    except Exception:
                        pass
        print(f"[learner] journal scan: {n} episodes (done=True terminals)", flush=True)
        return max(n, fallback)
    except FileNotFoundError:
        print(f"[learner] no replay journal yet; using episode estimate {fallback}. "
              "For a new run, start robot collection to supply warmup data.", flush=True)
        return fallback
    except Exception as e:  # noqa: BLE001
        print(f"[learner] journal scan failed ({type(e).__name__}: {e}); using "
              f"max_episode_id estimate {fallback}", flush=True)
        return fallback


def learner_loop(L: PARTSLearner, args, wb):
    import requests
    packer = msgpack_numpy.Packer()
    waiting_for_new_data = (bool(getattr(args, "wait_for_new_data", False))
                            and int(getattr(args, "offline_updates", 0) or 0) <= 0)
    startup_adds = None
    while True:
        try:
            stats = requests.get(f"{args.replay_url}/stats", timeout=3).json()
            require_control_side(getattr(args, "control_side", None),
                                 stats.get("control_side"), "replay stats")
            require_visual_feature(getattr(args, "visual_feature", None),
                                   stats.get("visual_feature"), "replay stats")
            require_execute_steps(getattr(args, "execute_steps", None), stats.get("execute_steps"), "replay stats")
            if getattr(args, "require_action_mask", False):
                require_wire_action_mask(L.action_mask, stats.get("action_mask"), "replay stats", required=True)
            size = int(stats.get("size", 0))
            adds = int(stats.get("adds_total", size))
            if waiting_for_new_data and startup_adds is None:
                # Capture the baseline before warmup so data collected during
                # warmup also counts as new. The actor can serve its loaded
                # policy immediately; this gate affects learning only.
                startup_adds = adds
                actor_state = "loaded actor ready" if L.updates > 0 else "actor ready"
                print(f"[learner] {actor_state}; waiting for new replay data "
                      f"(updates={L.updates}, adds_total={startup_adds})", flush=True)
            # WARMUP (user 2026-07-08): no updates until >= warmup_episodes RL
            # rollouts are collected (episode ids are per-session, so this counts
            # the current session — the normal case for a fresh replay) AND a
            # minimum transition count is met.
            # EPISODE COUNT (live 2026-08-16 00:2x: warmup stuck at 11/25 while
            # transitions grew 43->68): the limb collector numbers episodes
            # from 0 in EVERY session, so max_episode_id can never pass the
            # longest session's count. Count monotonically instead: journal
            # episodes at boot (max_episode_id+1 — conservative for collided
            # journals: warmup runs slightly LONGER, never shorter) + every
            # /episode POST seen since.
            mei = int(stats.get("max_episode_id", -1)) + 1
            if not hasattr(learner_loop, "_boot_journal_eps"):
                learner_loop._boot_journal_eps = _journal_episode_count(
                    getattr(args, "replay_journal", None), fallback=mei)
            episodes = max(mei, learner_loop._boot_journal_eps
                           + int(getattr(L, "episodes_posted", 0)))
            if size < args.warmup_min or episodes < args.warmup_episodes:
                # print only on PROGRESS (or a 60 s heartbeat) — every-poll printing
                # flooded the terminal (user 2026-07-08).
                prog = (episodes, size)
                now = time.monotonic()
                if prog != getattr(learner_loop, "_last_prog", None) or \
                        now - getattr(learner_loop, "_last_beat", 0.0) >= 60.0:
                    learner_loop._last_prog = prog
                    learner_loop._last_beat = now
                    print(f"[learner] warmup: {episodes}/{args.warmup_episodes} episodes, "
                          f"{size}/{args.warmup_min} transitions", flush=True)
                time.sleep(5.0); continue
            # ONLINE-RL gating (RLT semantics: grad updates per COLLECTION cycle): burst
            # only when NEW data arrived. Without this, a stalled robot loop turns the
            # learner into an offline overfitter — run 0708-1800 did 17,600 updates on a
            # frozen 145-transition buffer (critic_loss collapsed to 3e-4) after the
            # control loop froze at 18:08.
            # OFFLINE PHASE (user 2026-08-17: "use existing episodes in the
            # replay buffer to do offline RL training" — TD3+BC is an offline
            # algorithm; ~1k updates = only ~23 passes over the 11k-window
            # buffer). --offline-updates N runs N updates on the FROZEN
            # buffer ignoring the adds-gate, saves candidates, then exits.
            # The BC anchor + pos-frac keep it well-posed
            # (the 2026-07-08 gate incident was a 145-transition buffer).
            if not hasattr(learner_loop, "_offline_left"):
                learner_loop._offline_left = int(getattr(args, "offline_updates", 0) or 0)
                if learner_loop._offline_left > 0:
                    print(f"[learner] OFFLINE phase: {learner_loop._offline_left} updates "
                          f"on the frozen buffer ({size} windows), then exit",
                          flush=True)
            in_offline = learner_loop._offline_left > 0
            if in_offline and not hasattr(learner_loop, "_off_next_save"):
                learner_loop._off_next_save = L.updates + max(1, args.offline_ckpt_every)
            if not in_offline:
                if waiting_for_new_data:
                    if adds <= startup_adds:
                        time.sleep(1.0); continue
                    waiting_for_new_data = False
                    print(f"[learner] new replay data arrived "
                          f"(adds_total {startup_adds} -> {adds}); online learning enabled", flush=True)
                if adds == getattr(learner_loop, "_last_adds", None):
                    time.sleep(1.0); continue
                learner_loop._last_adds = adds
            ms = []
            burst_updates = min(args.utd, learner_loop._offline_left) if in_offline else args.utd
            for _ in range(burst_updates):
                r = requests.post(f"{args.replay_url}/sample",
                                  data=packer.pack({"batch_size": min(args.batch_size, size),
                                                    "control_side": getattr(args, "control_side", None),
                                                    "visual_feature": getattr(args, "visual_feature", None),
                                                    **({"action_mask": list(L.action_mask)}
                                                       if getattr(args, "require_action_mask", False) else {}),
                                                    "execute_steps": getattr(args, "execute_steps", None)}),
                                  headers={"Content-Type": "application/octet-stream"}, timeout=10)
                r.raise_for_status()
                batch = msgpack_numpy.unpackb(r.content)
                require_control_side(getattr(args, "control_side", None),
                                     batch.get("control_side"), "replay sample")
                require_visual_feature(getattr(args, "visual_feature", None),
                                       batch.get("visual_feature"), "replay sample")
                require_execute_steps(getattr(args, "execute_steps", None), batch.get("execute_steps"), "replay sample")
                if getattr(args, "execute_steps", None) is not None or "valid_steps" in batch:
                    valid_step_counts(batch, args.chunk_len, required=getattr(args, "execute_steps", None) is not None)
                # REWARD-BALANCED BATCHES (run 5yu310rg diagnosis 2026-08-16:
                # stride-2 windows grew the buffer ~60x per episode and
                # batch_reward_rate COLLAPSED 0.11 -> 0.01 — the critic saw
                # ~2 rewarded rows per 256 and q_mean sank toward zero;
                # success_rate never trended). The learner keeps its own
                # reservoir of every rewarded window it has ever sampled
                # (dedup by episode_id+step_id) and rebuilds each batch with
                # at least --pos-frac rewarded rows. Replay server untouched.
                if args.pos_frac > 0:
                    rw = np.asarray(batch["rewards"], np.float32)
                    pos_rows = np.flatnonzero(rw.max(axis=-1) > 0)
                    bank = getattr(L, "_pos_bank", None)
                    if bank is None:
                        bank = L._pos_bank = {"keys": set(), "rows": []}
                    for i in pos_rows:
                        key = (int(np.asarray(batch["episode_id"][i]).reshape(-1)[0]),
                               int(np.asarray(batch["step_id"][i]).reshape(-1)[0]))
                        if key not in bank["keys"]:
                            bank["keys"].add(key)
                            bank["rows"].append({k: np.asarray(v[i]).copy()
                                                 for k, v in batch.items()
                                                 if k not in ("control_side", "visual_feature", "execute_steps")})
                    if len(bank["rows"]) > 4096:
                        del bank["rows"][:len(bank["rows"]) - 4096]
                    n_pos = min(int(len(rw) * args.pos_frac), len(bank["rows"]))
                    if n_pos > 0:
                        picks = np.random.default_rng().choice(
                            len(bank["rows"]), size=n_pos, replace=False)
                        for k in batch:
                            if k in ("control_side", "visual_feature", "execute_steps"):
                                continue
                            # msgpack-unpacked arrays are READ-ONLY views over
                            # the wire buffer — copy before overwriting rows
                            b = np.array(batch[k])
                            for j, pi in enumerate(picks):
                                b[j] = bank["rows"][int(pi)][k]
                            batch[k] = b
                ms.append(L.update(batch))
                if in_offline:
                    learner_loop._offline_left -= 1
            if ms and wb is not None and L.updates % args.log_every < args.utd:
                # Aggregate over the UTD burst. Logging only the LAST update's dict
                # aliased with the actor period + log gate (utd=5, actor=2, log=10):
                # every logged cycle ended on a NON-actor update, so wandb showed
                # actor_loss identically 0 while the actor trained fine
                # (run jkmzshv6, 2026-07-08).
                agg = {k: float(np.mean([mm[k] for mm in ms])) for k in ms[-1]}
                alosses = [mm["actor_loss"] for mm in ms if mm["actor_loss"] != 0.0]
                agg["actor_loss"] = float(np.mean(alosses)) if alosses else 0.0
                wb.log({**agg, "replay_size": size, "updates": L.updates,
                        "param_version": L.param_version})
            if in_offline:
                # OFFLINE saves (user 2026-08-17): NEVER the working ckpt, NEVER
                # the episode-numbered snapshot cadence — offline candidates go
                # to their own folder, named by UPDATE count, every
                # --offline-ckpt-every updates. The online working checkpoint
                # stays exactly as the offline run found it; promote a winner
                # by copying its learner.pt over the working path.
                offdir = (pathlib.Path(args.snapshot_dir) / args.skill / "offline")
                every = max(1, int(getattr(args, "offline_ckpt_every", 1500)))
                if not hasattr(learner_loop, "_off_next_save"):
                    learner_loop._off_next_save = L.updates + every
                if L.updates >= learner_loop._off_next_save or learner_loop._offline_left <= 0:
                    learner_loop._off_next_save = L.updates + every
                    d = offdir / f"{args.run_name}_off_upd{L.updates:06d}"
                    d.mkdir(parents=True, exist_ok=True)
                    L.save(d / "learner.pt")
                    (d / "meta.json").write_text(json.dumps(
                        {"offline": True, "updates": int(L.updates),
                         "param_version": int(L.param_version),
                         "args": {k: str(v) for k, v in vars(args).items()}}, indent=1))
                    print(f"[offline] snapshot upd{L.updates} -> {d}", flush=True)
                if learner_loop._offline_left % 1500 < args.utd:
                    print(f"[learner] offline: {learner_loop._offline_left} updates left",
                          flush=True)
                if learner_loop._offline_left <= 0:
                    learner_loop._offline_active_done = True
                    print(f"[learner] OFFLINE phase COMPLETE — candidates in {offdir}; "
                          "working checkpoint UNTOUCHED. Evaluate candidates and promote "
                          "one by copying its learner.pt over the working path. Exiting.",
                          flush=True)
                    import os as _os
                    _kill_replay_child()
                    _os._exit(0)
                continue      # offline: no burst-cadence saves, no episode-numbered snapshots
            # checkpoint every --ckpt-every-episodes, counted as BURSTS (2026-07-15):
            # the adds-gate runs exactly one burst per pushed episode, so bursts ==
            # episodes trained on — and unlike replay's max_episode_id (per-session
            # ids!) the burst count is monotonic across resumes. The old episode-id
            # bucket froze on resumed sessions whose ids stayed below the stored max:
            # run 0715-1554 trained 975 updates after its single boot save, then
            # Ctrl-C lost them all.
            if ms:
                learner_loop._bursts = getattr(learner_loop, "_bursts", 0) + 1
                if getattr(args, "ckpt", None) and \
                        learner_loop._bursts % max(1, args.ckpt_every_episodes) == 0:
                    L.save(args.ckpt)
                    print(f"[learner] checkpoint saved after {learner_loop._bursts} episode-"
                          f"bursts this session (updates={L.updates}) -> {args.ckpt}", flush=True)
                # IMMUTABLE SNAPSHOTS (user 2026-07-16; gate fixed 2026-07-27): a
                # dated, episode-numbered folder under <repository>/checkpoints/<skill>/
                # every time the EPISODE NUMBER (the printed "[episode] #N" counter,
                # warmup included — session 1407 reached #70 with only 46 bursts and
                # the old burst-count gate never fired) crosses a multiple of N.
                if not hasattr(learner_loop, "_boot_eps"):
                    learner_loop._boot_eps = episodes - learner_loop._bursts
                    learner_loop._snap_bucket = learner_loop._boot_eps // max(
                        1, getattr(args, "snapshot_every_episodes", 50) or 50)
                learner_loop._ep_no = learner_loop._boot_eps + learner_loop._bursts
                if getattr(args, "snapshot_every_episodes", 0) > 0:
                    bucket = learner_loop._ep_no // args.snapshot_every_episodes
                    if bucket > learner_loop._snap_bucket:
                        learner_loop._snap_bucket = bucket
                        write_snapshot(L, args, learner_loop._ep_no, size, learner_loop._bursts)
            time.sleep(args.update_interval_s)
        except Exception as e:
            print(f"[learner] {type(e).__name__}: {e}", flush=True)
            time.sleep(2.0)


def write_snapshot(L, args, ep_no: int, replay_size: int, session_bursts: int, tag: str = ""):
    """Immutable snapshot folder: <repository>/checkpoints/<skill>/ep<N>_<date>[_final]/."""
    import datetime as _dt
    import shutil as _sh
    snap = (pathlib.Path(args.snapshot_dir) / args.skill /
            f"ep{ep_no:04d}_{_dt.datetime.now():%Y%m%d_%H%M}{tag}")
    snap.mkdir(parents=True, exist_ok=False)
    L.save(snap / "learner.pt")
    if args.snapshot_replay:
        try:
            contract = replay_contract_path(args.replay_journal)
            identity = None
            if contract.exists():
                # Derived journals retain the same mask/dimensions as the source.
                identity = read_replay_contract(contract)
                require_control_side(L.control_side, identity.get("control_side"), "snapshot replay")
                require_visual_feature(L.visual_feature, identity.get("visual_feature"), "snapshot replay")
                require_execute_steps(L.execute_steps, identity.get("execute_steps"), "snapshot replay")
            elif L.control_side is not None or L.visual_feature is not None or L.execute_steps is not None:
                raise RuntimeError("Explicit snapshot replay is missing its identity contract")
            _sh.copy2(args.replay_journal, snap / "replay_journal.pkl")
            if identity is not None:
                with replay_contract_path(snap / "replay_journal.pkl").open("x") as stream:
                    stream.write(json.dumps(identity, indent=2) + "\n")
        except Exception as se:
            print(f"[snapshot] replay copy failed: {se}", flush=True)
    (snap / "meta.json").write_text(json.dumps(
        {"episodes_total": int(ep_no), "session_bursts": int(session_bursts),
         "updates": int(L.updates), "param_version": int(L.param_version),
         "replay_size": int(replay_size), "args": {k: str(v) for k, v in vars(args).items()}},
        indent=1))
    print(f"[snapshot] ep{ep_no:04d}{tag} -> {snap}", flush=True)


def make_actor_handler(L: PARTSLearner, args, wb=None):
    """Construct the HTTP boundary with identity checks before inference/metrics."""
    ep_rewards: list = []                     # rolling episode outcomes for success_rate_10

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/healthz":
                body = json.dumps({"ok": True, "param_version": L.param_version,
                                   "updates": L.updates, "chunk_len": args.chunk_len,
                                   "action_dim": args.action_dim, "z_dim": args.z_dim,
                                   "proprio_dim": args.proprio_dim, "hidden": args.hidden,
                                   "action_mask": list(L.action_mask),
                                   "require_action_mask": bool(getattr(args, "require_action_mask", False)),
                                   "control_side": L.control_side,
                                   "visual_feature": getattr(L, "visual_feature", None),
                                   "execute_steps": getattr(L, "execute_steps", None),
                                   "skill": getattr(args, "skill", None),
                                   "run_name": getattr(args, "run_name", None),
                                   "checkpoint": str(getattr(args, "ckpt", "") or ""),
                                   "replay_journal": str(getattr(args, "replay_journal", "") or ""),
                                   "learner_enabled": not args.no_learner}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/episode":
                if args.no_learner:
                    # Evaluation accepts inference only. A stray collector
                    # must not trigger rolling-rate snapshots or metric writes.
                    self.send_error(403, "episode updates are disabled for evaluation")
                    return
                # Per-episode outcome from the limb collector -> wandb learning curve
                # (user 2026-07-08): episode_reward (0/1), rolling success_rate_10.
                n = int(self.headers.get("Content-Length", "0"))
                try:
                    ep = json.loads(self.rfile.read(n))
                    require_control_side(L.control_side, ep.get("control_side"), "episode")
                    require_visual_feature(getattr(L, "visual_feature", None), ep.get("visual_feature"), "episode")
                    require_execute_steps(getattr(L, "execute_steps", None), ep.get("execute_steps"), "episode")
                    require_wire_action_mask(L.action_mask, ep.get("action_mask"), "episode",
                                             required=getattr(args, "require_action_mask", False))
                    r = float(ep.get("reward", 0.0))
                    ep_rewards.append(r)
                    # monotonic episode count for the warmup gate (2026-08-16):
                    # the collector restarts episode ids at 0 EVERY session, so
                    # replay's max_episode_id is capped at the longest session
                    L.episodes_posted = len(ep_rewards)
                    # success_rate_10 only once a FULL 10-episode window exists (user
                    # 2026-07-13): partial means over the first <10 episodes swing the
                    # early curve wildly (episode 0 logged 0.00 or 1.00).
                    # success_rate_20 (user 2026-08-17: 10-episode windows are
                    # too noisy under case-position randomization; the paper
                    # curve uses the 20-episode rolling rate)
                    rate20 = (float(np.mean(ep_rewards[-20:]))
                              if len(ep_rewards) >= 20 else None)
                    # BEST-RATE AUTO-SNAPSHOT (2026-08-16: the #135 peak at
                    # rate10=0.90 fell between the 50-episode snapshot cadence
                    # and a 25-burst overwrite — the peak params were LOST).
                    # Every NEW best rolling rate >= 0.5 writes an immutable
                    # snapshot immediately.
                    if rate20 is not None and rate20 >= 0.5 and \
                            rate20 > getattr(L, "_best_rate20", 0.0):
                        L._best_rate20 = rate20
                        try:
                            ep_no = (int(getattr(learner_loop, "_boot_journal_eps", 0))
                                     + len(ep_rewards))
                            write_snapshot(L, args, ep_no, -1,
                                           getattr(learner_loop, "_bursts", 0),
                                           tag=f"_best{int(round(rate20 * 100)):02d}")
                        except Exception as se:  # noqa: BLE001
                            print(f"[snapshot] best-rate snapshot failed: {se}",
                                  flush=True)
                    if wb is not None:
                        log = {"episode_reward": r, "episode_steps": int(ep.get("steps", 0)),
                               "episodes_seen": len(ep_rewards), "updates": L.updates}
                        if rate20 is not None:
                            log["success_rate_20"] = rate20
                        wb.log(log)
                    # GLOBAL episode number (2026-08-16: the collector's id
                    # restarts at 0 every `limb record` session — #40 -> #0
                    # read as "wrong count"): journal episodes at boot + posts
                    # since; the session-local id stays in parentheses.
                    glob_no = (int(getattr(learner_loop, "_boot_journal_eps", 0))
                               + len(ep_rewards))
                    print(f"[episode] #{glob_no} (session ep{ep.get('episode')}) "
                          f"outcome={ep.get('outcome')} "
                          f"reward={r:.0f} success_rate_20="
                          f"{f'{rate20:.2f}' if rate20 is not None else '—(<20 eps)'}", flush=True)
                    body = b'{"ok": true}'
                    self.send_response(200); self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body))); self.end_headers()
                    self.wfile.write(body)
                except Exception as e:
                    print(f"[episode] bad payload: {e}", flush=True)
                    self.send_error(400)
                return
            if self.path != "/infer":
                self.send_error(404); return
            n = int(self.headers.get("Content-Length", "0"))
            try:
                req = msgpack_numpy.unpackb(self.rfile.read(n))
                require_control_side(L.control_side, req.get("control_side"), "infer request")
                require_visual_feature(getattr(L, "visual_feature", None), req.get("visual_feature"), "infer request")
                require_execute_steps(getattr(L, "execute_steps", None), req.get("execute_steps"), "infer request")
                require_wire_action_mask(L.action_mask, req.get("action_mask"), "infer request",
                                         required=getattr(args, "require_action_mask", False))
                chunk = L.infer(req.get("z_rl"), req["proprio"], req["ref_chunk"],
                                bool(req.get("deterministic", False)))
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                self.send_error(400, str(exc))
                return
            body = msgpack_numpy.Packer().pack({
                "refined_chunk": chunk, "actor_param_version": L.param_version,
                "request_id": str(req.get("request_id", "")), "timestamp": time.time(), "source": 1,
                "control_side": L.control_side, "visual_feature": getattr(L, "visual_feature", None),
                "action_mask": list(L.action_mask),
                "execute_steps": getattr(L, "execute_steps", None)})
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return H


def serve_actor(L: PARTSLearner, args, wb=None, *, server=None):
    owns_server = server is None
    srv = (ThreadingHTTPServer((args.host, args.port), BaseHTTPRequestHandler)
           if owns_server else server)
    srv.RequestHandlerClass = make_actor_handler(L, args, wb)
    print(f"[actor] PARTS subtask actor on http://{args.host}:{args.port}/infer", flush=True)
    try:
        srv.serve_forever()
    finally:
        if owns_server:
            srv.server_close()


def restore_checkpoint(learner, args) -> bool:
    """Refuse broken resumes and evaluation without a trained checkpoint."""
    path = pathlib.Path(args.ckpt).expanduser() if args.ckpt else None
    loaded = False
    if path is not None and path.exists():
        loaded = learner.load(path)
        if not loaded:
            raise RuntimeError(f"Cannot restore checkpoint {path}; refusing to start or overwrite it")
    if args.no_learner and (not loaded or learner.updates <= 0):
        raise RuntimeError("Evaluation requires a compatible trained checkpoint (--ckpt); "
                           "use the dummy client explicitly for the frozen-VLA baseline")
    return loaded


def main():
    ap = argparse.ArgumentParser(description="PARTS: Policy Adaptation with RL on Targeted Subtasks (actor+learner)")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=9101)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="cuda = train on the 5090 (needs torch>=2.7/cu128 for Blackwell); cpu also works (small MLPs)")
    ap.add_argument("--replay-url", default="http://127.0.0.1:9102")
    ap.add_argument("--z-dim", type=int, default=2048); ap.add_argument("--proprio-dim", type=int, default=7)
    ap.add_argument("--hidden", type=int, default=256,
                    help="actor/critic trunk width (v5 2026-08-17: 512 with the "
                         "14-D both-arm proprio)")
    ap.add_argument("--chunk-len", type=int, default=50)   # = pi0.5 horizon (user 2026-07-08)
    ap.add_argument("--action-dim", type=int, default=7)
    ap.add_argument("--control-side", choices=("left", "right"), default=None,
                    help="Physical arm identity for actor, checkpoint and replay. Explicit-side "
                         "runs require matching stamped requests/artifacts; unset preserves legacy runs.")
    ap.add_argument("--visual-feature", type=parse_visual_feature, default=None,
                    help="Visual embedding identity; explicit features require matching requests, "
                         "checkpoints and replay. Unset retains the legacy visual features.")
    ap.add_argument("--execute-steps", type=int, default=None,
                    help="Execute this many predicted rows before replanning; explicit identity in [1, C].")
    ap.add_argument("--require-action-mask", action="store_true",
                    help="Require explicit matching action masks on actor/replay requests for isolated action-space runs")
    ap.add_argument("--action-mask", default=None,
                    help="comma-separated binary residual-coordinate mask; defaults to all ones. "
                         "LEGO right-gripper-only: 0,0,0,0,0,0,1. Network/wire remain 7D; "
                         "checkpoint masks must match.")
    ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--tau", type=float, default=5e-3)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--fixed-std", type=float, default=0.05)
    ap.add_argument("--ref-dropout", type=float, default=0.5)
    # bc 2.0 / q 0.1 (user 2026-07-10): strong zero-residual anchor, gentle Q pull —
    # response to run 0708-1932 where 1.0/1.0 let the growing Q term drag success
    # 0.82 -> 0.53. 20:1 keeps the policy near pi0.5; raise q-weight gradually if
    # learning stalls.
    ap.add_argument("--bc-weight", type=float, default=2.0); ap.add_argument("--q-weight", type=float, default=0.1)
    ap.add_argument("--td3bc-alpha", type=float, default=0.0,
                    help="0 = fixed bc/q weights (RLT-faithful, default); >0 enables "
                         "TD3+BC lambda normalization with this alpha (2.5 = paper value)")
    # RLinf stability knobs (adopted 2026-07-12, docs/rlinf_rlt_comparison.md verdict).
    # Both toggleable; defaults ON:
    ap.add_argument("--clip-grad", type=float, default=10.0,
                    help="max grad-norm for critic+actor updates (10 = RLinf realworld RLT "
                         "value); 0 turns clipping OFF (= pre-2026-07-12 behavior)")
    ap.add_argument("--allow-tf32", action="store_true",
                    help="re-enable TF32 tensor-core matmul on CUDA (speed over exactness). "
                         "Default OFF = strict fp32 (RLinf: 'fp32 for Q-learning and "
                         "target-update stability'; nets/optimizer are already fp32 — this "
                         "just closes the TF32 loophole)")
    ap.add_argument("--actor-update-period", type=int, default=2)
    ap.add_argument("--bc-fail-weight", type=float, default=0.0,
                    help="separate anchor of FAILURE rows toward zero residual "
                         "(pi0.5). 0 (default, user 2026-08-17): no pi0.5 anchor — "
                         "pure success-filtered BC; failure regions follow the "
                         "critic + interpolation from successes")
    ap.add_argument("--succ-bc-clone", type=int, default=1,
                    help="1 (default): BC-clone the executed residuals of SUCCESSFUL "
                         "episodes' windows (success=1), zero-anchor the rest — the "
                         "direct pull toward success behavior; 0 = pure zero anchor")
    ap.add_argument("--pos-frac", type=float, default=0.25,
                    help="min fraction of REWARDED windows per training batch, drawn "
                         "from a learner-side reservoir (2026-08-16: stride windows "
                         "diluted positives to ~1%% and the critic starved; 0 = off)")
    ap.add_argument("--offline-ckpt-every", type=int, default=1500,
                    help="offline mode: save a candidate every N updates into "
                         "<snapshot_dir>/<skill>/offline/ (never the working ckpt)")
    ap.add_argument("--offline-updates", type=int, default=0,
                    help="run this many updates on the FROZEN buffer at boot "
                         "(offline TD3+BC), save candidates, then exit")
    ap.add_argument("--wait-for-new-data", action="store_true",
                    help="Online only: serve the loaded actor immediately, but skip the "
                         "initial old-replay update burst until adds_total grows. "
                         "Ignored when --offline-updates is positive.")
    ap.add_argument("--utd", type=int, default=5,
                    help="updates per cycle (user 2026-08-16: align with the RLT paper — "
                         "UTD 5 with actor-update-period 2; was 25. With stride-2 chunk "
                         "subsampling each episode now yields ~10-20x more transitions, "
                         "so the effective updates-per-episode stays comparable)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--warmup-min", type=int, default=100, help="min transitions before training")
    ap.add_argument("--warmup-episodes", type=int, default=25,
                    help="min RL rollouts before training (user 2026-07-08)")
    ap.add_argument("--update-interval-s", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt", default="",
                    help="checkpoint path (loaded on boot; working saves land here). "
                         "Default '' = auto: <snapshot-dir>/<skill>/[<run-name>_]learner.pt "
                         "(default snapshot root: this repository's checkpoints directory). "
                         "Pass 'none' to disable checkpointing; "
                         "pass an explicit path to override (e.g. resuming a legacy "
                         "~/subrl_runs/learner.pt lineage).")
    ap.add_argument("--ckpt-every-episodes", type=int, default=25,
                    help="save the checkpoint only when the replay episode count crosses a "
                         "multiple of this. 25 since 2026-07-13: sessions run 20-70 episodes "
                         "and 2/4 runs crashed — at the old 100 no checkpoint was EVER "
                         "written (learner.pt absent after 4 sessions); one ~20 MB save "
                         "per ~25 episodes is negligible")
    ap.add_argument("--wandb-project", default="subrl-yam-grasp"); ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--run-name", default=None,
                    help="ISOLATED training run: "
                         "journal lives under ~/subrl_runs/<run-name>/; checkpoint under "
                         "<snapshot-dir>/<skill>/. A NEW name = a fresh empty "
                         "buffer + fresh learner, with every previous run's data untouched. "
                         "Explicit --replay-journal/--ckpt override this.")
    ap.add_argument("--with-replay", dest="with_replay", action="store_true", default=True,
                    help="merged T3+T4 (user 2026-07-16): if no replay answers at --replay-url, "
                         "SPAWN serve_replay.py as a child process (logs to ~/subrl_runs/replay.log); "
                         "an already-running replay is reused untouched")
    ap.add_argument("--no-with-replay", dest="with_replay", action="store_false")
    ap.add_argument("--replay-journal", default=str(pathlib.Path.home() / "subrl_runs/replay_journal.pkl"),
                    help="journal path for the spawned replay AND the source for snapshot copies")
    ap.add_argument("--skill", default="grasp_right", help="library skill name (snapshot folder)")
    ap.add_argument("--snapshot-dir", default=str(pathlib.Path(__file__).resolve().parents[2] / "checkpoints"),
                    help="immutable snapshot root (user 2026-07-16): <dir>/<skill>/ep<N>_<date>/")
    ap.add_argument("--snapshot-every-episodes", type=int, default=50,
                    help="write a snapshot folder every N trained episodes (0 disables)")
    ap.add_argument("--snapshot-replay", dest="snapshot_replay", action="store_true", default=True,
                    help="include a copy of the replay journal in each snapshot")
    ap.add_argument("--no-snapshot-replay", dest="snapshot_replay", action="store_false")
    ap.add_argument("--no-learner", action="store_true",
                    help="EVAL: serve /infer from the loaded checkpoint only (no replay "
                         "polling, no training, no checkpoint writes)")
    args = ap.parse_args()
    try:
        args.action_mask = list(parse_action_mask(args.action_mask, args.action_dim))
        args.execute_steps = parse_execute_steps(args.execute_steps, args.chunk_len)
    except ValueError as exc:
        ap.error(str(exc))

    # Retain the bound/listening socket throughout initialization: a probe that
    # closes it would let another launch claim the port before serve_actor().
    # No requests are handled until the learner and its contracts are ready.
    try:
        actor_server = ThreadingHTTPServer((args.host, args.port), BaseHTTPRequestHandler)
    except OSError as exc:
        ap.error(f"Cannot reserve actor endpoint {args.host}:{args.port}: {exc}. "
                 "If a learner already serves this port, use its existing log. "
                 "This launch stopped before learner, W&B, or replay initialization.")
    with actor_server:
        _run_service(args, ap, actor_server)


def _run_service(args, ap, actor_server):
    if args.run_name:
        base = pathlib.Path.home() / "subrl_runs" / args.run_name
        if not args.no_learner:
            base.mkdir(parents=True, exist_ok=True)
        if args.replay_journal == ap.get_default("replay_journal"):
            args.replay_journal = str(base / "replay_journal.pkl")
        print(f"[run] '{args.run_name}': journal {args.replay_journal}", flush=True)

    # ALL checkpoints live in the library archive (user 2026-07-28): the WORKING
    # checkpoint defaults into <snapshot-dir>/<skill>/ right next to the immutable
    # ep* snapshot folders — ~/subrl_runs keeps only the replay stores. A run-name
    # prefixes the filename so parallel lineages never overwrite each other.
    if args.ckpt.lower() == "none":
        args.ckpt = ""
    elif args.ckpt == "":
        _name = f"{args.run_name}_learner.pt" if args.run_name else "learner.pt"
        _d = pathlib.Path(args.snapshot_dir) / args.skill
        if not args.no_learner:
            _d.mkdir(parents=True, exist_ok=True)
        args.ckpt = str(_d / _name)
    print(f"[ckpt] working checkpoint path: {args.ckpt or 'DISABLED'}", flush=True)

    # Validate before starting replay, W&B, or serving actor requests.
    L = PARTSLearner(args)
    try:
        restore_checkpoint(L, args)
        ensure_replay_contract(args)
        check_external_masked_replay(args)
    except RuntimeError as e:
        ap.error(str(e))

    # Strict fp32 by default (stability knob): TF32 truncates fp32 matmul mantissas to
    # 10 bits on CUDA tensor cores; --allow-tf32 opts back into the speed path.
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)

    wb = None
    if not args.no_wandb:
        try:
            import wandb as wb
            # run name carries the load-bearing hypers (user 2026-07-08), e.g. with
            # current defaults: td3bc_c50_utd25_bs256_bc2_q0.1_clip10_cuda_0712-1639
            qtag = f"alpha{args.td3bc_alpha:g}" if args.td3bc_alpha > 0 else f"q{args.q_weight:g}"
            cliptag = f"_clip{args.clip_grad:g}" if args.clip_grad > 0 else ""
            rn = f"{args.run_name}_" if getattr(args, "run_name", None) else ""
            run_name = (f"{rn}td3bc_c{args.chunk_len}_utd{args.utd}_bs{args.batch_size}"
                        f"_bc{args.bc_weight:g}_{qtag}{cliptag}_{args.device}"
                        f"_{datetime.datetime.now():%m%d-%H%M}")
            wb.init(project=args.wandb_project, name=run_name, config=vars(args),
                    tags=["parts", "sub-task", "td3bc"])
            print(f"[wandb] run name: {wb.run.name}", flush=True)
        except Exception as e:
            print(f"[wandb] disabled: {e}", flush=True); wb = None

    # MERGED T3+T4 (user 2026-07-16): reuse a live replay, else spawn one as a
    # child process — one terminal for the whole RL backend. The child's stdout
    # goes to ~/subrl_runs/replay.log (serve_replay prints nothing by design).
    replay_proc = None
    if args.with_replay and not args.no_learner:
        import subprocess
        import requests as _rq
        alive = False
        try:
            alive = _rq.get(f"{args.replay_url}/healthz", timeout=1.0).ok
        except Exception:
            pass
        if alive:
            # IDENTITY CHECK (adversarial review 2026-08-19): "answers /healthz"
            # is NOT "serves THIS run's journal". A stale replay from a previous
            # lineage (e.g. lego_grasp_v1, C=50, or the vial-era default journal)
            # left alive on this port silently bypasses the fresh --run-name
            # journal: its first-seen-shape lock rejects every new-era push and
            # the learner wedges in warmup forever while the robot collects.
            _want = str(pathlib.Path(args.replay_journal).expanduser().resolve())
            _got = None
            _side_ok = False
            try:
                _stats = _rq.get(f"{args.replay_url}/stats", timeout=2.0).json()
                _got = _stats.get("journal_path")
                require_control_side(args.control_side, _stats.get("control_side"), "live replay")
                require_visual_feature(args.visual_feature, _stats.get("visual_feature"), "live replay")
                require_execute_steps(args.execute_steps, _stats.get("execute_steps"), "live replay")
                if args.require_action_mask:
                    require_wire_action_mask(L.action_mask, _stats.get("action_mask"), "live replay", required=True)
                    if not _stats.get("require_action_mask"):
                        raise ValueError("live replay does not enforce action masks")
                _side_ok = True
            except Exception:
                pass
            _got_r = (str(pathlib.Path(_got).expanduser().resolve()) if _got else None)
            if _got_r != _want or not _side_ok:
                print(f"[replay] !!! FATAL: a replay is already serving at "
                      f"{args.replay_url} but on journal\n"
                      f"          {_got_r or 'UNKNOWN (no /stats — pre-identity server?)'}\n"
                      f"        while this run needs\n          {_want}\n"
                      f"        Kill the stale replay (pkill -f serve_replay.py) and "
                      f"relaunch — refusing to train a fresh lineage against a "
                      f"foreign journal, control_side, visual_feature or execute_steps "
                      f"(expected {args.control_side!r}, {args.visual_feature!r}, {args.execute_steps!r}).", flush=True)
                sys.exit(4)
            print(f"[replay] reusing the replay already serving at {args.replay_url} "
                  f"(journal verified: {_want})", flush=True)
        else:
            sr = pathlib.Path(__file__).parent / "serve_replay.py"
            port = args.replay_url.rsplit(":", 1)[-1].split("/")[0]
            logf = open(pathlib.Path.home() / "subrl_runs/replay.log", "a")
            replay_command = [sys.executable, str(sr), "--port", port, "--journal", args.replay_journal]
            if args.control_side is not None:
                replay_command += ["--control-side", args.control_side]
            if args.visual_feature is not None:
                replay_command += ["--visual-feature", args.visual_feature]
            if args.execute_steps is not None:
                replay_command += ["--execute-steps", str(args.execute_steps)]
            if args.require_action_mask:
                replay_command += ["--action-mask", ",".join(str(int(v)) for v in L.action_mask),
                                   "--require-action-mask"]
            replay_proc = subprocess.Popen(replay_command,
                stdout=logf, stderr=logf)
            global _REPLAY_PROC
            _REPLAY_PROC = replay_proc
            for _ in range(30):
                try:
                    if _rq.get(f"{args.replay_url}/healthz", timeout=1.0).ok:
                        break
                except Exception:
                    time.sleep(0.5)
            else:
                print("[replay] spawned child did not come up in 15 s — check "
                      "~/subrl_runs/replay.log", flush=True)
            if replay_proc.poll() is None:
                print(f"[replay] spawned as child pid {replay_proc.pid} "
                      f"(journal {args.replay_journal}, log ~/subrl_runs/replay.log)", flush=True)

    print(f"[learner] device={L.dev} (torch {torch.__version__})", flush=True)
    if args.no_learner:
        # EVAL mode: /infer serves the loaded checkpoint; no replay polling, no
        # updates, no checkpoint writes — the training state cannot be touched.
        print("[learner] DISABLED (--no-learner): eval mode, serving the checkpoint "
              "actor only", flush=True)
    else:
        threading.Thread(target=learner_loop, args=(L, args, wb), daemon=True).start()
    try:
        serve_actor(L, args, wb, server=actor_server)
    except KeyboardInterrupt:
        print("\n[actor] Ctrl-C received; shutting down actor and owned replay child. "
              "Keep this service running while checking services or collecting robot data.",
              flush=True)
    finally:
        # SAVE ON SHUTDOWN (2026-07-15): Ctrl-C used to discard everything trained
        # since the last periodic save — run 0715-1554 lost 975 updates (the whole
        # session) because its resumed episode ids never crossed a save bucket.
        if getattr(learner_loop, "_offline_left", 0) > 0:
            print("[learner] offline phase interrupted — working checkpoint left "
                  "UNTOUCHED (offline candidates are in the offline/ folder)", flush=True)
        elif not args.no_learner and getattr(args, "ckpt", None) and L.updates > 0:
            L.save(args.ckpt)
            print(f"[learner] FINAL checkpoint saved on shutdown (updates={L.updates}) "
                  f"-> {args.ckpt}", flush=True)
            # session-final IMMUTABLE snapshot (2026-07-27: session 1407 ended at
            # episode #70 / 1175 updates with NOTHING in the repository checkpoints directory —
            # the converged state must always land in the archive, boundary or not).
            if getattr(args, "snapshot_every_episodes", 0) > 0 and \
                    getattr(learner_loop, "_bursts", 0) > 0:
                try:
                    write_snapshot(L, args, getattr(learner_loop, "_ep_no", 0), -1,
                                   learner_loop._bursts, tag="_final")
                except Exception as se:
                    print(f"[snapshot] final snapshot failed: {se}", flush=True)
        if replay_proc is not None and replay_proc.poll() is None:
            replay_proc.terminate()          # journal is already on disk (written per push)
            print("[replay] child stopped", flush=True)


if __name__ == "__main__":
    main()

"""Serve openpi-RLT's ReplayManager for the PARTS real-robot RL loop (:9102, CPU).

The ReplayManager is task-agnostic (generic chunk transitions), so it is reused as-is
from openpi-RLT; only OUR sub-task learner (parts_rl_service.py) consumes it.

Run (any python with numpy + the openpi_client msgpack dep, e.g. the openpi venv):
  python real_robot/services/serve_replay.py --port 9102 \
      --journal ~/subrl_runs/replay_journal.pkl
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import dataclasses
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import pickle
import sys
import numpy as np

from parts_side_contract import (parse_control_side, require_control_side, validate_journal_control_side,
                                 parse_visual_feature, require_visual_feature,
                                 parse_execute_steps, require_execute_steps, parse_valid_steps,
                                 parse_wire_action_mask, require_wire_action_mask)

RLT_SRC = os.environ.get(
    "PARTS_RLT_SRC",
    str(pathlib.Path(__file__).resolve().parents[3] / "openpi-RLT" / "rlt_online_rl" / "src"),
)


class ReplayControlSideError(ValueError):
    """Identity errors must never turn an existing journal into an empty replay."""


def _require_side(expected, actual, source="request"):
    try:
        require_control_side(expected, actual, source=source)
    except ValueError as exc:
        raise ReplayControlSideError(str(exc)) from exc


def _require_feature(expected, actual, source="request"):
    try:
        require_visual_feature(expected, actual, source=source)
    except ValueError as exc:
        raise ReplayControlSideError(str(exc)) from exc


def _require_execute_steps(expected, actual, source="request"):
    try:
        require_execute_steps(expected, actual, source=source)
    except ValueError as exc:
        raise ReplayControlSideError(str(exc)) from exc


def _validate_rows(rows, control_side, visual_feature=None, execute_steps=None, *, allow_missing=False):
    """Validate the entire batch before the RLT manager changes any counters."""
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            # Legacy callers may pass RLTTransition objects directly.
            _require_side(control_side, None, f"transition {index}")
            _require_feature(visual_feature, None, f"transition {index}")
            _require_execute_steps(execute_steps, None, f"transition {index}")
        elif not allow_missing or "control_side" in row:
            _require_side(control_side, row.get("control_side"), f"transition {index}")
        if isinstance(row, Mapping) and (not allow_missing or "visual_feature" in row):
            _require_feature(visual_feature, row.get("visual_feature"), f"transition {index}")
        if isinstance(row, Mapping) and (not allow_missing or "execute_steps" in row):
            _require_execute_steps(execute_steps, row.get("execute_steps"), f"transition {index}")


def create_replay_manager(*, capacity, journal, seed=0, control_side=None, visual_feature=None,
                          execute_steps=None, rlt_src=RLT_SRC, action_mask=None, require_action_mask=False):
    """Keep RLT's buffer/learning data format; bind its journal to one arm."""
    control_side = parse_control_side(control_side)
    visual_feature = parse_visual_feature(visual_feature)
    execute_steps = parse_execute_steps(execute_steps)
    journal = pathlib.Path(journal).expanduser()
    # Managed learner startup creates the contract. Replay only reads it, even
    # for an empty explicit-side journal, before mkdir or restore can mutate it.
    contract = validate_journal_control_side(journal, control_side, visual_feature, execute_steps)
    stored_mask = parse_wire_action_mask((contract or {}).get("action_mask"))
    action_mask = parse_wire_action_mask(action_mask)
    if action_mask is not None:
        require_wire_action_mask(action_mask, stored_mask, "replay contract", required=True)
    else:
        action_mask = stored_mask
    if require_action_mask and action_mask is None:
        raise ValueError("strict replay action_mask requires a matching journal contract")
    sys.path.insert(0, str(rlt_src))
    from rlt_online_rl.replay import ReplayManager, RLTTransition

    class TemporalTransition(RLTTransition):
        """RLT's storage accepts subclasses; retain the executed prefix count."""
        __slots__ = ("valid_steps",)

        @classmethod
        def from_record(cls, data):
            if isinstance(data, RLTTransition):
                data = data.to_journal_record()
            C = np.asarray(data["ref_chunk"]).shape[0]
            count = parse_valid_steps(data.get("valid_steps"), C,
                                      required=execute_steps is not None, done=data["done"])
            source = RLTTransition.from_mapping(data)
            record = cls(**{field.name: getattr(source, field.name) for field in dataclasses.fields(source)})
            record.valid_steps = count
            return record

        def to_numpy(self):
            return {**super().to_numpy(), "valid_steps": np.asarray(self.valid_steps, dtype=np.int32)}

        def to_journal_record(self):
            return {**super().to_journal_record(), "valid_steps": int(self.valid_steps)}

    class SideReplayManager(ReplayManager):
        def __init__(self):
            self.control_side = control_side
            self.visual_feature = visual_feature
            self.execute_steps = execute_steps
            self.action_mask = action_mask
            self.require_action_mask = require_action_mask
            super().__init__(capacity=capacity, journal_path=str(journal), seed=seed)

        def stats(self):
            return {**super().stats(), "control_side": self.control_side,
                    "visual_feature": self.visual_feature, "execute_steps": self.execute_steps,
                    "action_mask": None if self.action_mask is None else list(self.action_mask),
                    "require_action_mask": self.require_action_mask}

        def add_transition(self, transition):
            _validate_rows([transition], self.control_side, self.visual_feature, self.execute_steps)
            if isinstance(transition, Mapping):
                require_wire_action_mask(self.action_mask, transition.get("action_mask"), "transition")
            return super().add_transition(TemporalTransition.from_record(transition))

        def add_transitions(self, transitions):
            rows = list(transitions)
            _validate_rows(rows, self.control_side, self.visual_feature, self.execute_steps)
            for row in rows:
                if isinstance(row, Mapping):
                    require_wire_action_mask(self.action_mask, row.get("action_mask"), "transition")
            # Convert every row before the RLT manager can increment counters.
            return super().add_transitions([TemporalTransition.from_record(row) for row in rows])

        def _append_journal_many(self, records):
            if (self.control_side is None and self.visual_feature is None
                    and self.execute_steps is None and self.action_mask is None):
                return super()._append_journal_many(records)
            with open(self._journal_path, "ab") as stream:
                for record in records:
                    raw = {**record.to_journal_record(), "control_side": self.control_side}
                    if self.visual_feature is not None:
                        raw["visual_feature"] = self.visual_feature
                    if self.execute_steps is not None:
                        raw["execute_steps"] = self.execute_steps
                    if self.action_mask is not None:
                        raw["action_mask"] = list(self.action_mask)
                    pickle.dump(raw, stream, protocol=pickle.HIGHEST_PROTOCOL)
                stream.flush()
                os.fsync(stream.fileno())

        def _restore_from_journal(self):
            if not journal.exists():
                return
            # Validate raw metadata before RLTTransition.from_mapping discards it.
            # Peek for clean EOF: a truncated pickle is corruption, not success.
            with journal.open("rb") as stream:
                while stream.read(1):
                    stream.seek(-1, os.SEEK_CUR)
                    raw = pickle.load(stream)
                    if not isinstance(raw, Mapping):
                        raise ValueError("Replay journal record must be a mapping")
                    _require_side(self.control_side, raw.get("control_side"), "journal record")
                    _require_feature(self.visual_feature, raw.get("visual_feature"), "journal record")
                    _require_execute_steps(self.execute_steps, raw.get("execute_steps"), "journal record")
                    # Migrated historical rows may omit the mask; their verified
                    # sidecar owns identity. Never accept a contradictory row.
                    require_wire_action_mask(self.action_mask, raw.get("action_mask"), "journal record")
                    record = TemporalTransition.from_record(raw)
                    self._buffer.add(record)
                    self._adds_total += 1
                    self._max_episode_id = max(self._max_episode_id, int(record.episode_id))

    try:
        return SideReplayManager()
    except ReplayControlSideError:
        raise
    except Exception as exc:
        if (control_side is not None or visual_feature is not None or execute_steps is not None
                or action_mask is not None or require_action_mask):
            raise RuntimeError(f"Cannot restore {control_side} replay journal {journal}: {exc}") from exc
        # Preserve the legacy unset-side recovery behavior for unreadable data.
        if not journal.exists():
            raise
        backup = journal.with_suffix(journal.suffix + ".unreadable.bak")
        journal.rename(backup)
        print(f"[replay] journal restore failed ({type(exc).__name__}: {exc}); "
              f"moved to {backup}, starting with an EMPTY buffer", flush=True)
        return SideReplayManager()


def create_replay_server(manager, host="127.0.0.1", port=9102):
    """Return a bindable server so tests can exercise the real HTTP protocol."""
    from openpi_client import msgpack_numpy

    class Handler(BaseHTTPRequestHandler):
        def _write(self, data, *, status=200, msgpack=False):
            body = msgpack_numpy.Packer().pack(data) if msgpack else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream" if msgpack else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/healthz":
                self._write({"ok": True, "control_side": manager.control_side,
                             "action_mask": None if manager.action_mask is None else list(manager.action_mask),
                             "require_action_mask": manager.require_action_mask,
                             **({"visual_feature": manager.visual_feature}
                                if manager.visual_feature is not None else {}),
                             **({"execute_steps": manager.execute_steps}
                                if manager.execute_steps is not None else {})})
            elif self.path == "/stats":
                self._write(manager.stats())
            else:
                self.send_error(404)

        def do_POST(self):  # noqa: N802
            if self.path not in {"/add", "/extend", "/sample"}:
                self.send_error(404)
                return
            try:
                payload = msgpack_numpy.unpackb(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                if not isinstance(payload, Mapping):
                    raise ValueError("Request must be a mapping")
                _require_side(manager.control_side, payload.get("control_side"))
                _require_feature(manager.visual_feature, payload.get("visual_feature"))
                _require_execute_steps(manager.execute_steps, payload.get("execute_steps"))
                require_wire_action_mask(manager.action_mask, payload.get("action_mask"),
                                         required=manager.require_action_mask)
                if self.path == "/add":
                    manager.add_transition(payload)
                    response = {"ok": True}
                elif self.path == "/extend":
                    rows = list(payload["transitions"])
                    _validate_rows(rows, manager.control_side, manager.visual_feature, manager.execute_steps,
                                   allow_missing=True)
                    if not all(isinstance(row, Mapping) for row in rows):
                        raise ValueError("Batch transitions must be mappings")
                    # The checked envelope identifies rows from legacy producers
                    # that do not repeat the arm on every individual transition.
                    rows = [{**row, "control_side": manager.control_side,
                             "visual_feature": manager.visual_feature,
                             "execute_steps": manager.execute_steps} for row in rows]
                    manager.add_transitions(rows)
                    response = {"ok": True}
                else:
                    batch_size = int(payload["batch_size"])
                    if batch_size < 1:
                        raise ValueError("batch_size must be positive")
                    response = {**manager.sample_batch(batch_size), "control_side": manager.control_side,
                                "visual_feature": manager.visual_feature, "execute_steps": manager.execute_steps}
                self._write(response, msgpack=True)
            except ReplayControlSideError as exc:
                self._write({"error": str(exc)}, status=409)
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                self._write({"error": str(exc)}, status=400)

        def log_message(self, _format, *_args):
            return

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="PARTS replay service (openpi-RLT ReplayManager)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9102)
    ap.add_argument("--capacity", type=int, default=200_000)
    ap.add_argument("--journal", default="~/subrl_runs/replay_journal.pkl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rlt-src", default=RLT_SRC)
    ap.add_argument("--control-side", choices=("left", "right"), default=None)
    ap.add_argument("--visual-feature", type=parse_visual_feature, default=None)
    ap.add_argument("--execute-steps", type=int, default=None)
    ap.add_argument("--action-mask", default=None)
    ap.add_argument("--require-action-mask", action="store_true")
    args = ap.parse_args()

    manager = create_replay_manager(capacity=args.capacity, journal=args.journal,
                                    seed=args.seed, control_side=args.control_side,
                                    visual_feature=args.visual_feature, execute_steps=args.execute_steps,
                                    action_mask=args.action_mask, require_action_mask=args.require_action_mask,
                                    rlt_src=args.rlt_src)
    server = create_replay_server(manager, args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

"""CPU/local-loopback replay arm-identity regressions; no robot services used."""

import contextlib
import http.client
import json
import pathlib
import pickle
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

import serve_replay as service

sys.path.insert(0, service.RLT_SRC)
from openpi_client import msgpack_numpy


def transition(**metadata):
    return dict(z_rl=np.zeros(4), proprio=np.zeros(7), ref_chunk=np.zeros((3, 7)),
                action_chunk=np.zeros((3, 7)), rewards=np.array([0, 0, 1]), done=True,
                next_z_rl=np.zeros(4), next_proprio=np.zeros(7), next_ref_chunk=np.zeros((3, 7)),
                source=1, episode_id=7, **metadata)


def contract(journal, side):
    path = journal.with_name(journal.name + ".contract.json")
    path.write_text(json.dumps(dict(schema_version=1, control_side=side,
                                   z_dim=4, proprio_dim=7, chunk_len=3, action_dim=7,
                                   action_mask=[0, 0, 0, 0, 0, 0, 1])))
    return path


def manager(journal, side=None):
    return service.create_replay_manager(capacity=10, journal=journal, control_side=side)


@contextlib.contextmanager
def server_for(replay):
    server = service.create_replay_server(replay, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield server.server_address
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


def request(address, path, payload=None):
    connection = http.client.HTTPConnection(*address, timeout=2)
    try:
        body = None if payload is None else msgpack_numpy.Packer().pack(payload)
        connection.request("GET" if payload is None else "POST", path, body=body)
        response = connection.getresponse()
        raw = response.read()
        data = (msgpack_numpy.unpackb(raw) if response.getheader("Content-Type") == "application/octet-stream"
                else json.loads(raw))
        return response.status, data
    finally:
        connection.close()


class ReplaySideTests(unittest.TestCase):
    def test_explicit_empty_start_requires_existing_contract_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "missing" / "replay.pkl"
            with self.assertRaisesRegex(RuntimeError, "requires"):
                manager(journal, "left")
            self.assertFalse(journal.parent.exists())
            journal.parent.mkdir()
            journal.touch()
            with self.assertRaisesRegex(RuntimeError, "requires"):
                manager(journal, "left")
            self.assertEqual(journal.read_bytes(), b"")
            path = contract(journal, "left")
            before = path.read_bytes()
            self.assertEqual(manager(journal, "left").stats()["size"], 0)
            self.assertEqual(path.read_bytes(), before)

    def test_sidecar_opposite_missing_invalid_refuse_without_renaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            original = pickle.dumps(transition(control_side="left"))
            journal.write_bytes(original)
            path = contract(journal, "left")
            for saved, requested in [("right", "left"), (None, "left"), ("left", None)]:
                with self.subTest(saved=saved, requested=requested):
                    contract(journal, saved)
                    with self.assertRaisesRegex(RuntimeError, "side identity"):
                        manager(journal, requested)
                    self.assertEqual(journal.read_bytes(), original)
            path.write_text("invalid json")
            with self.assertRaisesRegex(RuntimeError, "side identity"):
                manager(journal, "left")
            self.assertEqual(journal.read_bytes(), original)
            self.assertFalse(journal.with_suffix(".pkl.unreadable.bak").exists())

    def test_raw_record_missing_or_opposite_side_refuses_even_with_matching_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            contract(journal, "left")
            for bad_row in [transition(), transition(control_side="right")]:
                original = pickle.dumps(transition(control_side="left")) + pickle.dumps(bad_row)
                journal.write_bytes(original)
                with self.assertRaisesRegex(service.ReplayControlSideError, "journal record"):
                    manager(journal, "left")
                self.assertEqual(journal.read_bytes(), original)
                self.assertFalse(journal.with_suffix(".pkl.unreadable.bak").exists())

    def test_explicit_corrupt_or_truncated_journal_is_never_parked(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            contract(journal, "right")
            for original in [b"corrupt", pickle.dumps(transition(control_side="right"))[:-5]]:
                journal.write_bytes(original)
                with self.assertRaisesRegex(RuntimeError, "Cannot restore right"):
                    manager(journal, "right")
                self.assertEqual(journal.read_bytes(), original)
                self.assertFalse(journal.with_suffix(".pkl.unreadable.bak").exists())

    def test_side_persists_in_journal_and_matching_resume_keeps_buffer_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            contract(journal, "left")
            replay = manager(journal, "left")
            replay.add_transition(transition(control_side="left"))
            replay.add_transitions([transition(control_side="left")])
            original = journal.read_bytes()
            with journal.open("rb") as stream:
                self.assertEqual(pickle.load(stream)["control_side"], "left")
                self.assertEqual(pickle.load(stream)["control_side"], "left")
            restored = manager(journal, "left")
            self.assertEqual(restored.stats()["control_side"], "left")
            self.assertEqual(restored.stats()["size"], 2)
            self.assertEqual(restored.stats()["adds_total"], 2)
            self.assertEqual(restored.stats()["max_episode_id"], 7)
            self.assertEqual(restored.sample_batch(1)["action_chunk"].shape, (1, 3, 7))
            self.assertEqual(journal.read_bytes(), original)

    def test_direct_batch_rejects_late_side_mismatch_before_any_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            contract(journal, "left")
            replay = manager(journal, "left")
            for side in [None, "right"]:
                with self.subTest(side=side), self.assertRaises(service.ReplayControlSideError):
                    replay.add_transitions([transition(control_side="left"), transition(control_side=side)])
                self.assertEqual(replay.stats()["adds_total"], 0)
                self.assertEqual(replay.stats()["size"], 0)
                self.assertEqual(replay.stats()["max_episode_id"], -1)
                self.assertFalse(journal.exists())

    def test_http_health_write_sample_side_contract_and_atomic_batch_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            contract(journal, "left")
            replay = manager(journal, "left")
            with server_for(replay) as address:
                self.assertEqual(request(address, "/healthz"), (200, {
                    "ok": True, "control_side": "left", "action_mask": [0] * 6 + [1],
                    "require_action_mask": False}))
                self.assertEqual(request(address, "/stats")[1]["control_side"], "left")
                for side in [None, "right"]:
                    envelope = {} if side is None else {"control_side": side}
                    for path, payload in [("/add", {**transition(), **envelope}),
                                          ("/extend", {"transitions": [transition()], **envelope}),
                                          ("/sample", {"batch_size": 1, **envelope})]:
                        with self.subTest(side=side, path=path), patch.object(replay, "sample_batch", wraps=replay.sample_batch) as sample:
                            self.assertEqual(request(address, path, payload)[0], 409)
                            sample.assert_not_called()
                    self.assertEqual(replay.stats()["adds_total"], 0)
                    self.assertFalse(journal.exists())
                for bad_side in ["right", None]:
                    payload = {"control_side": "left", "transitions": [transition(), transition(control_side=bad_side)]}
                    self.assertEqual(request(address, "/extend", payload)[0], 409)
                    self.assertEqual(replay.stats()["adds_total"], 0)
                    self.assertFalse(journal.exists())
                # A matching envelope can identify rows that omit metadata.
                self.assertEqual(request(address, "/extend", {"control_side": "left", "transitions": [transition()]})[0], 200)
                self.assertEqual(request(address, "/add", transition(control_side="left"))[0], 200)
                status, batch = request(address, "/sample", {"control_side": "left", "batch_size": 2})
                self.assertEqual(status, 200)
                self.assertEqual(batch["control_side"], "left")
                self.assertEqual(batch["action_chunk"].shape, (2, 3, 7))
                self.assertEqual(request(address, "/stats")[1]["adds_total"], 2)
            with journal.open("rb") as stream:
                self.assertEqual(pickle.load(stream)["control_side"], "left")
                self.assertEqual(pickle.load(stream)["control_side"], "left")

    def test_legacy_omitted_side_stays_compatible_but_rejects_explicit_clients(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            replay = manager(journal)
            with server_for(replay) as address:
                self.assertIsNone(request(address, "/healthz")[1]["control_side"])
                self.assertEqual(request(address, "/add", transition())[0], 200)
                self.assertEqual(request(address, "/extend", {"transitions": [transition()]})[0], 200)
                self.assertEqual(request(address, "/sample", {"batch_size": 1})[0], 200)
                before = journal.read_bytes()
                self.assertEqual(request(address, "/extend", {"control_side": "left", "transitions": [transition()]})[0], 409)
                self.assertEqual(journal.read_bytes(), before)
                self.assertEqual(replay.stats()["adds_total"], 2)
            with journal.open("rb") as stream:
                self.assertNotIn("control_side", pickle.load(stream))
            self.assertEqual(manager(journal).stats()["size"], 2)

    def test_legacy_corrupt_restore_retains_backup_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            journal.write_bytes(b"corrupt legacy pickle")
            replay = manager(journal)
            self.assertEqual(replay.stats()["size"], 0)
            self.assertFalse(journal.exists())
            self.assertEqual(journal.with_suffix(".pkl.unreadable.bak").read_bytes(), b"corrupt legacy pickle")


if __name__ == "__main__":
    unittest.main()

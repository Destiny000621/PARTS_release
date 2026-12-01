"""CPU-only physical-arm identity regressions; no robot or network service."""

import contextlib
import io
import json
import pathlib
import pickle
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import subrl_offline_buffer as offline
import subrl_rl_service as service
from subrl_side_contract import parse_control_side, validate_journal_control_side
from test_subrl_service import args


MASK = "0,0,0,0,0,0,1"
NETWORKS = ("actor", "actor_t", "q1", "q2", "q1_t", "q2_t")


def transition(side):
    return dict(z_rl=np.zeros(4), proprio=np.zeros(7), ref_chunk=np.zeros((3, 7)),
                action_chunk=np.zeros((3, 7)), rewards=np.array([0, 0, 1]), done=True,
                next_z_rl=np.zeros(4), next_proprio=np.zeros(7), next_ref_chunk=np.zeros((3, 7)),
                control_side=side)


def invoke(handler_class, path, body=b"", method="POST"):
    class MemoryHandler(handler_class):
        def __init__(self):
            self.path = path
            self.headers = {"Content-Length": str(len(body))}
            self.rfile = io.BytesIO(body)
            self.wfile = io.BytesIO()
            self.status = None

        def send_response(self, status):
            self.status = status

        def send_header(self, *args):
            pass

        def end_headers(self):
            pass

        def send_error(self, status, message=None):
            self.status = status

    handler = MemoryHandler()
    getattr(handler, "do_" + method)()
    return handler


class ControlSideTests(unittest.TestCase):
    def test_identity_values_are_explicit_and_validated(self):
        for value in (None, "left", "right"):
            self.assertEqual(parse_control_side(value), value)
        for value in ("", "both", "LEFT", 0, False, [], {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_control_side(value)

    def test_checkpoint_wrong_or_missing_side_never_mutates_networks_or_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "learner.pt"
            target = service.SubRLLearner(args(control_side="right", action_mask=MASK))
            target.updates, target.param_version = 2, 3
            before = {name: {key: value.clone() for key, value in getattr(target, name).state_dict().items()}
                      for name in NETWORKS}
            for source_side in (None, "left"):
                source = service.SubRLLearner(args(control_side=source_side, action_mask=MASK))
                source.updates, source.param_version = 11, 12
                source.save(path)
                original = path.read_bytes()
                with self.subTest(source_side=source_side):
                    self.assertFalse(target.load(path))
                    self.assertEqual((target.updates, target.param_version), (2, 3))
                    self.assertEqual(path.read_bytes(), original)
                    for name in NETWORKS:
                        for key, value in getattr(target, name).state_dict().items():
                            torch.testing.assert_close(value, before[name][key], rtol=0, atol=0)
            matching = service.SubRLLearner(args(control_side="right", action_mask=MASK))
            matching.updates = 7
            matching.save(path)
            self.assertEqual(torch.load(path)["control_side"], "right")
            self.assertTrue(target.load(path))
            self.assertEqual(target.updates, 7)

    def test_unset_checkpoint_compatibility_does_not_erase_explicit_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "learner.pt"
            legacy = service.SubRLLearner(args(action_mask=MASK))
            legacy.save(path)
            checkpoint = torch.load(path)
            del checkpoint["control_side"]
            torch.save(checkpoint, path)
            self.assertTrue(legacy.load(path))
            explicit = service.SubRLLearner(args(control_side="left", action_mask=MASK))
            self.assertFalse(explicit.load(path))
            explicit.save(path)
            self.assertFalse(legacy.load(path))

    def test_replay_same_shapes_missing_or_opposite_side_refused_without_relabeling(self):
        for initial in (None, "right"):
            with self.subTest(initial=initial), tempfile.TemporaryDirectory() as tmp:
                journal = pathlib.Path(tmp) / "replay.pkl"
                source_args = args(replay_journal=journal, action_mask=MASK, control_side=initial)
                path = service.ensure_replay_contract(source_args)
                journal.write_bytes(b"existing replay bytes")
                original_contract, original_journal = path.read_bytes(), journal.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "contract mismatch"):
                    service.ensure_replay_contract(args(replay_journal=journal, action_mask=MASK,
                                                        control_side="left"))
                self.assertEqual(path.read_bytes(), original_contract)
                self.assertEqual(journal.read_bytes(), original_journal)
                self.assertEqual(service.ensure_replay_contract(source_args), path)
                with self.assertRaisesRegex(RuntimeError, "side identity"):
                    validate_journal_control_side(journal, "left")

    def test_explicit_side_cannot_claim_nonempty_legacy_journal_with_full_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            journal.write_bytes(b"legacy unknown arm")
            with self.assertRaisesRegex(RuntimeError, "legacy data"):
                service.ensure_replay_contract(args(replay_journal=journal, control_side="left"))
            self.assertEqual(journal.read_bytes(), b"legacy unknown arm")
            self.assertFalse(service.replay_contract_path(journal).exists())
            self.assertIsNone(service.ensure_replay_contract(args(replay_journal=journal)))

    def test_actor_requests_validate_side_before_inference_and_episode_counters(self):
        for expected in (None, "left", "right"):
            learner = SimpleNamespace(control_side=expected, action_mask=[0] * 6 + [1],
                                      param_version=4, updates=3,
                                      infer=Mock(return_value=np.zeros((3, 7), np.float32)))
            a = args(control_side=expected)
            handler = service.make_actor_handler(learner, a)
            for received in (None, "left", "right"):
                payload = dict(z_rl=np.zeros(4), proprio=np.zeros(7), ref_chunk=np.zeros((3, 7)))
                if received is not None:
                    payload["control_side"] = received
                result = invoke(handler, "/infer", service.msgpack_numpy.Packer().pack(payload))
                if received == expected:
                    self.assertEqual(result.status, 200)
                    self.assertEqual(service.msgpack_numpy.unpackb(result.wfile.getvalue())["control_side"],
                                     expected)
                else:
                    self.assertEqual(result.status, 400)
            self.assertEqual(learner.infer.call_count, 1)
            for received in (None, "left", "right"):
                if received == expected:
                    continue
                result = invoke(handler, "/episode", json.dumps(dict(reward=1, control_side=received)).encode())
                self.assertEqual(result.status, 400)
                self.assertFalse(hasattr(learner, "episodes_posted"))
            result = invoke(handler, "/episode", json.dumps(dict(reward=1, control_side=expected)).encode())
            self.assertEqual(result.status, 200)
            self.assertEqual(learner.episodes_posted, 1)
            health = invoke(handler, "/healthz", method="GET")
            self.assertEqual(json.loads(health.wfile.getvalue())["control_side"], expected)

    def test_external_replay_requires_matching_live_side_even_with_full_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            a = args(replay_journal=journal, control_side="left", with_replay=False,
                     replay_url="http://unused")
            for side in (None, "left", "right"):
                response = SimpleNamespace(raise_for_status=lambda: None,
                                           json=lambda: dict(journal_path=str(journal), control_side=side))
                with self.subTest(side=side), patch("requests.get", return_value=response):
                    if side == "left":
                        service.check_external_masked_replay(a)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "control_side mismatch"):
                            service.check_external_masked_replay(a)
            self.assertFalse(journal.exists())

    def test_offline_copy_preserves_side_and_rejects_conflicting_rows_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "source.pkl"
            a = args(replay_journal=source, action_mask=MASK, control_side="left")
            source_contract = service.ensure_replay_contract(a)
            source.write_bytes(pickle.dumps(transition("left")))
            original = source.read_bytes()
            dst = pathlib.Path(tmp) / "offline" / "replay.pkl"
            build = SimpleNamespace(src=source, dst=dst, seed=0, min_failure_len=1, dup_success=1,
                                    n_failures=None, failure_frac=None, success_frac=.8,
                                    dry_run=False, tag=None)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                offline.cmd_build(build)
            self.assertEqual(output.getvalue().count("--control-side left"), 2)
            self.assertEqual(service.read_replay_contract(service.replay_contract_path(dst)),
                             service.read_replay_contract(source_contract))
            self.assertEqual(pickle.loads(dst.read_bytes())["control_side"], "left")
            self.assertEqual(source.read_bytes(), original)
            for side in (None, "right"):
                source.write_bytes(pickle.dumps(transition(side)))
                rejected = pathlib.Path(tmp) / (str(side) + "_rejected") / "replay.pkl"
                build.dst = rejected
                with self.assertRaisesRegex(SystemExit, "side contract"):
                    offline.cmd_build(build)
                self.assertFalse(rejected.parent.exists())

    def test_snapshot_preserves_checkpoint_and_replay_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "online" / "replay.pkl"
            a = args(replay_journal=journal, action_mask=MASK, control_side="left",
                     snapshot_dir=tmp, skill="lego_left", snapshot_replay=True)
            service.ensure_replay_contract(a)
            journal.write_bytes(pickle.dumps(transition("left")))
            learner = service.SubRLLearner(a)
            with contextlib.redirect_stdout(io.StringIO()):
                service.write_snapshot(learner, a, 1, 1, 1)
            snapshot = next((pathlib.Path(tmp) / "lego_left").glob("ep0001_*"))
            self.assertEqual(torch.load(snapshot / "learner.pt")["control_side"], "left")
            self.assertEqual(service.read_replay_contract(
                service.replay_contract_path(snapshot / "replay_journal.pkl"))["control_side"], "left")


if __name__ == "__main__":
    unittest.main()

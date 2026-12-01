"""CPU-only visual-feature lineage tests; HTTP handlers use in-memory streams."""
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

import serve_replay as replay
import subrl_offline_buffer as offline
import subrl_rl_service as service
from subrl_side_contract import parse_visual_feature, require_visual_feature
from test_subrl_control_side import invoke, NETWORKS
from test_subrl_service import args

FEATURE = "lego_left_wrist80_head20_v1"
OTHER = "lego_other_visual_v1"
MASK = "0,0,0,0,0,0,1"


def row(feature=FEATURE):
    result = dict(z_rl=np.zeros(4), proprio=np.zeros(7), ref_chunk=np.zeros((3, 7)),
                  action_chunk=np.zeros((3, 7)), rewards=np.array([0, 0, 1]), done=True,
                  next_z_rl=np.zeros(4), next_proprio=np.zeros(7), next_ref_chunk=np.zeros((3, 7)),
                  source=1, episode_id=7, step_id=0, control_side="left")
    if feature is not None:
        result["visual_feature"] = feature
    return result


def feature_args(**changes):
    return args(**dict(dict(control_side="left", action_mask=MASK, visual_feature=FEATURE), **changes))


def numeric_batch(feature=FEATURE):
    result = {key: np.stack([value, value]) for key, value in row().items()
              if key not in ("control_side", "visual_feature")}
    result["control_side"] = "left"
    if feature is not None:
        result["visual_feature"] = feature
    return result


class VisualFeatureTests(unittest.TestCase):
    def test_optional_identity_requires_exact_nonempty_string(self):
        for value in (None, FEATURE, OTHER):
            self.assertEqual(parse_visual_feature(value), value)
            require_visual_feature(value, value)
        for value in ("", "  ", False, 0, [], {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_visual_feature(value)
        for expected, actual in ((FEATURE, None), (None, FEATURE), (FEATURE, OTHER)):
            with self.assertRaisesRegex(ValueError, "visual_feature mismatch"):
                require_visual_feature(expected, actual)

    def test_checkpoint_feature_mismatch_never_changes_any_network_or_counter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "learner.pt"
            target = service.SubRLLearner(feature_args())
            target.updates, target.param_version = 2, 3
            before = {name: {key: value.clone() for key, value in getattr(target, name).state_dict().items()}
                      for name in NETWORKS}
            for incoming in (None, OTHER):
                source = service.SubRLLearner(feature_args(visual_feature=incoming))
                source.updates = 10
                source.save(path)
                self.assertFalse(target.load(path))
                self.assertEqual((target.updates, target.param_version), (2, 3))
                for name in NETWORKS:
                    for key, value in getattr(target, name).state_dict().items():
                        torch.testing.assert_close(value, before[name][key], rtol=0, atol=0)
            target.save(path)
            self.assertEqual(torch.load(path)["visual_feature"], FEATURE)
            self.assertTrue(target.load(path))
            legacy = service.SubRLLearner(feature_args(visual_feature=None))
            self.assertFalse(legacy.load(path))
            legacy.save(path)
            ck = torch.load(path)
            del ck["visual_feature"]
            torch.save(ck, path)
            self.assertTrue(legacy.load(path))

    def test_replay_contract_feature_is_preserved_and_mismatches_cannot_relabel(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            a = feature_args(replay_journal=journal)
            path = service.ensure_replay_contract(a)
            self.assertEqual(service.read_replay_contract(path)["visual_feature"], FEATURE)
            journal.write_bytes(pickle.dumps(row()))
            original = (journal.read_bytes(), path.read_bytes())
            for incoming in (None, OTHER):
                with self.assertRaisesRegex(RuntimeError, "contract mismatch"):
                    service.ensure_replay_contract(feature_args(replay_journal=journal, visual_feature=incoming))
                self.assertEqual((journal.read_bytes(), path.read_bytes()), original)
            self.assertEqual(service.ensure_replay_contract(a), path)
            path.unlink()
            with self.assertRaisesRegex(RuntimeError, "legacy data"):
                service.ensure_replay_contract(args(replay_journal=journal, visual_feature=FEATURE))
            self.assertFalse(path.exists())

    def test_feature_update_gate_precedes_model_optimizer_and_counters(self):
        learner = service.SubRLLearner(feature_args())
        before = {name: {key: value.clone() for key, value in getattr(learner, name).state_dict().items()}
                  for name in NETWORKS}
        for value in (None, OTHER):
            with self.assertRaisesRegex(ValueError, "learner batch visual_feature"):
                learner.update(numeric_batch(value))
            self.assertEqual(learner.updates, 0)
            self.assertFalse(learner.opt_a.state)
            self.assertFalse(learner.opt_c.state)
            for name in NETWORKS:
                for key, value in getattr(learner, name).state_dict().items():
                    torch.testing.assert_close(value, before[name][key], rtol=0, atol=0)
        learner.update(numeric_batch())
        self.assertEqual(learner.updates, 1)

    def test_actor_infer_episode_and_health_enforce_feature_before_mutation(self):
        for expected in (None, FEATURE):
            learner = SimpleNamespace(control_side="left", visual_feature=expected,
                                      action_mask=[0] * 6 + [1], param_version=4, updates=3,
                                      infer=Mock(return_value=np.zeros((3, 7), np.float32)))
            handler = service.make_actor_handler(learner, feature_args(visual_feature=expected))
            for incoming in (None, FEATURE, OTHER):
                payload = row(incoming)
                result = invoke(handler, "/infer", service.msgpack_numpy.Packer().pack(payload))
                self.assertEqual(result.status, 200 if incoming == expected else 400)
                if incoming == expected:
                    self.assertEqual(service.msgpack_numpy.unpackb(result.wfile.getvalue())["visual_feature"], expected)
                else:
                    episode = invoke(handler, "/episode", json.dumps(dict(control_side="left", visual_feature=incoming, reward=1)).encode())
                    self.assertEqual(episode.status, 400)
                    self.assertFalse(hasattr(learner, "episodes_posted"))
            self.assertEqual(learner.infer.call_count, 1)
            episode = invoke(handler, "/episode", json.dumps(dict(control_side="left", visual_feature=expected, reward=1)).encode())
            self.assertEqual(episode.status, 200)
            self.assertEqual(learner.episodes_posted, 1)
            self.assertEqual(json.loads(invoke(handler, "/healthz", method="GET").wfile.getvalue())["visual_feature"], expected)

    def test_replay_http_batch_checks_all_features_before_writes_and_stamps_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            service.ensure_replay_contract(feature_args(replay_journal=journal))
            manager = replay.create_replay_manager(capacity=10, journal=journal, control_side="left", visual_feature=FEATURE)
            with patch.object(replay, "ThreadingHTTPServer", side_effect=lambda address, handler: handler):
                handler = replay.create_replay_server(manager)
            for incoming in (None, OTHER):
                for path, payload in [("/add", row(incoming)),
                                      ("/extend", dict(control_side="left", visual_feature=incoming, transitions=[row()])),
                                      ("/sample", dict(control_side="left", visual_feature=incoming, batch_size=1)),
                                      ("/extend", dict(control_side="left", visual_feature=FEATURE,
                                                       transitions=[row(), {**row(), "visual_feature": incoming}]))]:
                    with patch.object(manager, "sample_batch", wraps=manager.sample_batch) as sample:
                        result = invoke(handler, path, service.msgpack_numpy.Packer().pack(payload))
                        self.assertEqual(result.status, 409)
                        sample.assert_not_called()
                    self.assertEqual(manager.stats()["adds_total"], 0)
                    self.assertEqual(manager.stats()["size"], 0)
                    self.assertFalse(journal.exists())
            payload = dict(control_side="left", visual_feature=FEATURE, transitions=[row(None), row()])
            self.assertEqual(invoke(handler, "/extend", service.msgpack_numpy.Packer().pack(payload)).status, 200)
            with journal.open("rb") as stream:
                self.assertEqual(pickle.load(stream)["visual_feature"], FEATURE)
                self.assertEqual(pickle.load(stream)["visual_feature"], FEATURE)
            response = invoke(handler, "/sample", service.msgpack_numpy.Packer().pack(
                dict(control_side="left", visual_feature=FEATURE, batch_size=1)))
            self.assertEqual(service.msgpack_numpy.unpackb(response.wfile.getvalue())["visual_feature"], FEATURE)
            for path in ("/healthz", "/stats"):
                self.assertEqual(json.loads(invoke(handler, path, method="GET").wfile.getvalue())["visual_feature"], FEATURE)
            restored = replay.create_replay_manager(capacity=10, journal=journal, control_side="left", visual_feature=FEATURE)
            self.assertEqual(restored.stats()["size"], 2)

    def test_replay_raw_feature_and_sidecar_mismatch_never_renames_existing_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            service.ensure_replay_contract(feature_args(replay_journal=journal))
            for data in (pickle.dumps(row(None)), pickle.dumps(row(OTHER)), b"corrupt pickle"):
                journal.write_bytes(data)
                with self.assertRaises((RuntimeError, replay.ReplayControlSideError)):
                    replay.create_replay_manager(capacity=10, journal=journal, control_side="left", visual_feature=FEATURE)
                self.assertEqual(journal.read_bytes(), data)
                self.assertFalse(journal.with_suffix(".pkl.unreadable.bak").exists())
            for requested in (None, OTHER):
                with self.assertRaisesRegex(RuntimeError, "visual_feature mismatch"):
                    replay.create_replay_manager(capacity=10, journal=journal, control_side="left", visual_feature=requested)

    def test_external_replay_feature_check_applies_even_without_side_or_action_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            a = args(replay_journal=journal, visual_feature=FEATURE, with_replay=False, replay_url="http://unused")
            for incoming in (None, FEATURE, OTHER):
                response = SimpleNamespace(raise_for_status=lambda: None,
                                           json=lambda: dict(journal_path=str(journal), visual_feature=incoming))
                with patch("requests.get", return_value=response):
                    if incoming == FEATURE:
                        service.check_external_masked_replay(a)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "visual_feature mismatch"):
                            service.check_external_masked_replay(a)

    def test_feature_only_replay_and_legacy_replay_cannot_exchange_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "feature.pkl"
            with self.assertRaisesRegex(RuntimeError, "requires"):
                replay.create_replay_manager(capacity=10, journal=journal, visual_feature=FEATURE)
            service.ensure_replay_contract(args(replay_journal=journal, visual_feature=FEATURE))
            manager = replay.create_replay_manager(capacity=10, journal=journal, visual_feature=FEATURE)
            record = row()
            del record["control_side"]
            manager.add_transition(record)
            self.assertEqual(pickle.loads(journal.read_bytes())["visual_feature"], FEATURE)
            journal.write_bytes(b"corrupt feature-only pickle")
            with self.assertRaises(RuntimeError):
                replay.create_replay_manager(capacity=10, journal=journal, visual_feature=FEATURE)
            self.assertEqual(journal.read_bytes(), b"corrupt feature-only pickle")
            self.assertFalse(journal.with_suffix(".pkl.unreadable.bak").exists())
            legacy = replay.create_replay_manager(capacity=10, journal=pathlib.Path(tmp) / "legacy.pkl")
            with self.assertRaisesRegex(replay.ReplayControlSideError, "visual_feature mismatch"):
                legacy.add_transition(record)
            self.assertEqual(legacy.stats()["adds_total"], 0)

    def test_learner_poll_rejects_foreign_stats_or_sample_before_update_or_reservoir(self):
        class Finished(BaseException):
            pass

        for stage in ("stats", "sample"):
            for incoming in (None, OTHER):
                with self.subTest(stage=stage, incoming=incoming):
                    a = feature_args(replay_url="http://unused", replay_journal=None, warmup_min=1,
                                     warmup_episodes=0, offline_updates=0, utd=1, batch_size=2,
                                     pos_frac=.5, update_interval_s=0, snapshot_every_episodes=0)
                    learner = service.SubRLLearner(a)
                    stats = SimpleNamespace(json=lambda: dict(size=2, max_episode_id=0, adds_total=2,
                                                             control_side="left", visual_feature=incoming if stage == "stats" else FEATURE))
                    response = SimpleNamespace(raise_for_status=lambda: None,
                                               content=service.msgpack_numpy.Packer().pack(numeric_batch(incoming)))
                    service.learner_loop.__dict__.clear()
                    try:
                        with patch("requests.get", return_value=stats), patch("requests.post", return_value=response) as post, \
                                patch.object(service.time, "sleep", side_effect=Finished):
                            with self.assertRaises(Finished):
                                service.learner_loop(learner, a, None)
                        self.assertEqual(learner.updates, 0)
                        self.assertFalse(hasattr(learner, "_pos_bank"))
                        self.assertEqual(post.call_count, 0 if stage == "stats" else 1)
                    finally:
                        service.learner_loop.__dict__.clear()

    def test_offline_and_snapshot_preserve_feature_and_reject_foreign_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "source.pkl"
            a = feature_args(replay_journal=source, snapshot_dir=tmp, skill="lego_left", snapshot_replay=True)
            service.ensure_replay_contract(a)
            source.write_bytes(pickle.dumps(row()))
            learner = service.SubRLLearner(a)
            with contextlib.redirect_stdout(io.StringIO()):
                service.write_snapshot(learner, a, 1, 1, 1)
            snap = next((pathlib.Path(tmp) / "lego_left").glob("ep0001_*"))
            self.assertEqual(torch.load(snap / "learner.pt")["visual_feature"], FEATURE)
            self.assertEqual(service.read_replay_contract(service.replay_contract_path(snap / "replay_journal.pkl"))["visual_feature"], FEATURE)
            source_contract = service.replay_contract_path(source)
            identity = json.loads(source_contract.read_text())
            source_contract.write_text(json.dumps({**identity, "visual_feature": OTHER}))
            with contextlib.redirect_stdout(io.StringIO()) as warning:
                service.write_snapshot(learner, a, 1, 1, 1, tag="_wrong_source")
            self.assertIn("visual_feature mismatch", warning.getvalue())
            rejected = next((pathlib.Path(tmp) / "lego_left").glob("*_wrong_source"))
            self.assertFalse((rejected / "replay_journal.pkl").exists())
            source_contract.write_text(json.dumps(identity))
            build = SimpleNamespace(src=source, dst=pathlib.Path(tmp) / "offline/replay.pkl", seed=0,
                                    min_failure_len=1, dup_success=1, n_failures=None, failure_frac=None,
                                    success_frac=.8, dry_run=False, tag=None)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                offline.cmd_build(build)
            self.assertEqual(output.getvalue().count("--visual-feature " + FEATURE), 2)
            self.assertEqual(service.read_replay_contract(service.replay_contract_path(build.dst))["visual_feature"], FEATURE)
            self.assertEqual(pickle.loads(build.dst.read_bytes())["visual_feature"], FEATURE)
            for incoming in (None, OTHER):
                source.write_bytes(pickle.dumps(row(incoming)))
                build.dst = pathlib.Path(tmp) / str(incoming) / "replay.pkl"
                with self.assertRaisesRegex(SystemExit, "visual feature"):
                    offline.cmd_build(build)
                self.assertFalse(build.dst.parent.exists())

    def test_reward_reservoir_keeps_identity_out_of_tensor_rows(self):
        class Finished(BaseException):
            pass

        a = feature_args(replay_url="http://unused", replay_journal=None, warmup_min=1,
                         warmup_episodes=0, offline_updates=0, utd=1, batch_size=2,
                         pos_frac=.5, update_interval_s=0, snapshot_every_episodes=0)
        learner = service.SubRLLearner(a)
        stats = SimpleNamespace(json=lambda: dict(size=2, max_episode_id=0, adds_total=2,
                                                 control_side="left", visual_feature=FEATURE))
        response = SimpleNamespace(raise_for_status=lambda: None,
                                   content=service.msgpack_numpy.Packer().pack(numeric_batch()))
        service.learner_loop.__dict__.clear()
        try:
            with patch("requests.get", return_value=stats), patch("requests.post", return_value=response) as post, \
                    patch.object(service.time, "sleep", side_effect=Finished):
                with self.assertRaises(Finished):
                    service.learner_loop(learner, a, None)
            self.assertEqual(learner.updates, 1)
            sent = service.msgpack_numpy.unpackb(post.call_args.kwargs["data"])
            self.assertEqual(sent["visual_feature"], FEATURE)
            self.assertNotIn("visual_feature", learner._pos_bank["rows"][0])
            self.assertNotIn("control_side", learner._pos_bank["rows"][0])
        finally:
            service.learner_loop.__dict__.clear()


if __name__ == "__main__":
    unittest.main()

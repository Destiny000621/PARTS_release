"""H50/E25 identity and executed-prefix regressions; CPU, no robot/network."""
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
import parts_rl_service as service
import parts_offline_buffer as offline
from parts_side_contract import parse_execute_steps, parse_valid_steps
from test_parts_service import args
from test_parts_control_side import invoke, NETWORKS
from test_parts_visual_feature import FEATURE, MASK


def hargs(**changes):
    return args(**dict(dict(chunk_len=50, execute_steps=25, control_side="left",
                           visual_feature=FEATURE, action_mask=MASK), **changes))


def row(valid_steps=50, done=True):
    return dict(z_rl=np.zeros(4), proprio=np.zeros(7), ref_chunk=np.zeros((50, 7)),
                action_chunk=np.full((50, 7), .2), rewards=np.zeros(50), done=done,
                next_z_rl=np.zeros(4), next_proprio=np.zeros(7), next_ref_chunk=np.zeros((50, 7)),
                source=1, episode_id=7, step_id=0, success=1, control_side="left",
                visual_feature=FEATURE, execute_steps=25, valid_steps=valid_steps)


def batch():
    result = {key: np.stack([value, value]) for key, value in row().items()
              if key not in ("control_side", "visual_feature", "execute_steps")}
    result.update(control_side="left", visual_feature=FEATURE, execute_steps=25,
                  valid_steps=np.array([3, 50]), done=np.array([True, False]), success=np.array([1, 0]))
    return result


def manager(journal):
    return replay.create_replay_manager(capacity=10, journal=journal, control_side="left",
                                        visual_feature=FEATURE, execute_steps=25)


class ExecutionHorizonTests(unittest.TestCase):
    def test_identity_and_valid_prefix_are_strict_integers(self):
        self.assertIsNone(parse_execute_steps(None, 50))
        self.assertEqual(parse_execute_steps(25, 50), 25)
        self.assertEqual(parse_valid_steps(None, 50), 50)
        self.assertEqual(parse_valid_steps(np.asarray(3, np.int32), 50, done=True), 3)
        for value in (0, 51, 2.5, True, "25"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_execute_steps(value, 50)
            with self.assertRaises(ValueError):
                parse_valid_steps(value, 50)
        with self.assertRaises(ValueError):
            parse_valid_steps(None, 50, required=True)
        with self.assertRaisesRegex(ValueError, "terminal"):
            parse_valid_steps(25, 50, done=False)

    def test_checkpoint_execution_identity_precedes_all_network_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "learner.pt"
            target = service.PARTSLearner(hargs())
            target.updates, target.param_version = 2, 3
            before = {name: {key: value.clone() for key, value in getattr(target, name).state_dict().items()}
                      for name in NETWORKS}
            for incoming in (None, 50):
                source = service.PARTSLearner(hargs(execute_steps=incoming))
                source.updates = 10
                source.save(path)
                self.assertFalse(target.load(path))
                self.assertEqual((target.updates, target.param_version), (2, 3))
                for name in NETWORKS:
                    for key, value in getattr(target, name).state_dict().items():
                        torch.testing.assert_close(value, before[name][key], rtol=0, atol=0)
            target.save(path)
            self.assertEqual(torch.load(path)["execute_steps"], 25)
            self.assertTrue(target.load(path))
            legacy = service.PARTSLearner(hargs(execute_steps=None))
            self.assertFalse(legacy.load(path))

    def test_replay_contract_execution_identity_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            path = service.ensure_replay_contract(hargs(replay_journal=journal))
            self.assertEqual(service.read_replay_contract(path)["execute_steps"], 25)
            journal.write_bytes(pickle.dumps(row()))
            original = (journal.read_bytes(), path.read_bytes())
            for incoming in (None, 50):
                with self.assertRaisesRegex(RuntimeError, "contract mismatch"):
                    service.ensure_replay_contract(hargs(replay_journal=journal, execute_steps=incoming))
                with self.assertRaisesRegex(RuntimeError, "execute_steps mismatch"):
                    replay.create_replay_manager(capacity=10, journal=journal, control_side="left",
                                                 visual_feature=FEATURE, execute_steps=incoming)
                self.assertEqual((journal.read_bytes(), path.read_bytes()), original)

    def test_actor_boundary_requires_execution_identity_before_inference_or_reward(self):
        learner = SimpleNamespace(control_side="left", visual_feature=FEATURE, execute_steps=25,
                                  action_mask=[0] * 6 + [1], updates=1, param_version=2,
                                  infer=Mock(return_value=np.zeros((50, 7), np.float32)))
        handler = service.make_actor_handler(learner, hargs())
        for incoming in (None, 50):
            payload = {**row(), "execute_steps": incoming}
            self.assertEqual(invoke(handler, "/infer", service.msgpack_numpy.Packer().pack(payload)).status, 400)
            ep = dict(control_side="left", visual_feature=FEATURE, execute_steps=incoming, reward=1)
            self.assertEqual(invoke(handler, "/episode", json.dumps(ep).encode()).status, 400)
            self.assertFalse(hasattr(learner, "episodes_posted"))
        learner.infer.assert_not_called()
        response = invoke(handler, "/infer", service.msgpack_numpy.Packer().pack(row()))
        self.assertEqual(service.msgpack_numpy.unpackb(response.wfile.getvalue())["execute_steps"], 25)
        self.assertEqual(json.loads(invoke(handler, "/healthz", method="GET").wfile.getvalue())["execute_steps"], 25)

    def test_replay_preserves_valid_steps_and_rejects_whole_bad_batch_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            service.ensure_replay_contract(hargs(replay_journal=journal))
            replay_manager = manager(journal)
            for value in (None, 0, 51, 2.5, True):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    replay_manager.add_transitions([row(), row(value)])
                self.assertEqual(replay_manager.stats()["size"], 0)
                self.assertEqual(replay_manager.stats()["adds_total"], 0)
                self.assertFalse(journal.exists())
            replay_manager.add_transitions([row(3), row(50, done=False)])
            with journal.open("rb") as stream:
                first, second = pickle.load(stream), pickle.load(stream)
            self.assertEqual(int(first["valid_steps"]), 3)
            self.assertEqual(int(second["valid_steps"]), 50)
            self.assertEqual(first["execute_steps"], 25)
            restored = manager(journal)
            self.assertEqual(restored.stats()["size"], 2)
            sampled = restored.sample_batch(10)
            self.assertEqual(sampled["valid_steps"].dtype, np.int32)
            self.assertTrue(set(sampled["valid_steps"]).issubset({3, 50}))
            journal.write_bytes(pickle.dumps(row(None)))
            with self.assertRaisesRegex(RuntimeError, "valid_steps"):
                manager(journal)
            self.assertFalse(journal.with_suffix(".pkl.unreadable.bak").exists())

    def test_legacy_replay_missing_valid_steps_defaults_to_full_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "legacy.pkl"
            record = row()
            for key in ("control_side", "visual_feature", "execute_steps", "valid_steps"):
                del record[key]
            journal.write_bytes(pickle.dumps(record))
            replay_manager = replay.create_replay_manager(capacity=10, journal=journal)
            np.testing.assert_array_equal(replay_manager.sample_batch(1)["valid_steps"], [50])

    def test_replay_http_execution_envelope_and_sample_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            service.ensure_replay_contract(hargs(replay_journal=journal))
            replay_manager = manager(journal)
            with patch.object(replay, "ThreadingHTTPServer", side_effect=lambda address, handler: handler):
                handler = replay.create_replay_server(replay_manager)
            identity = dict(control_side="left", visual_feature=FEATURE, execute_steps=25)
            for incoming in (None, 50):
                for path, payload in [("/add", {**row(), "execute_steps": incoming}),
                                      ("/extend", {**identity, "execute_steps": incoming, "transitions": [row()]}),
                                      ("/sample", {**identity, "execute_steps": incoming, "batch_size": 1}),
                                      ("/extend", {**identity, "transitions": [row(), {**row(), "execute_steps": incoming}]})]:
                    self.assertEqual(invoke(handler, path, service.msgpack_numpy.Packer().pack(payload)).status, 409)
                    self.assertEqual(replay_manager.stats()["adds_total"], 0)
                    self.assertFalse(journal.exists())
            payload = {**identity, "transitions": [row(3)]}
            self.assertEqual(invoke(handler, "/extend", service.msgpack_numpy.Packer().pack(payload)).status, 200)
            response = invoke(handler, "/sample", service.msgpack_numpy.Packer().pack({**identity, "batch_size": 1}))
            data = service.msgpack_numpy.unpackb(response.wfile.getvalue())
            self.assertEqual(data["execute_steps"], 25)
            np.testing.assert_array_equal(data["valid_steps"], [3])
            self.assertEqual(json.loads(invoke(handler, "/healthz", method="GET").wfile.getvalue())["execute_steps"], 25)

    def test_invalid_sample_count_is_rejected_before_reward_reservoir_changes(self):
        class Finished(BaseException):
            pass

        a = hargs(replay_url="http://unused", replay_journal=None, warmup_min=1,
                  warmup_episodes=0, offline_updates=0, utd=1, batch_size=2,
                  pos_frac=.5, update_interval_s=0, snapshot_every_episodes=0)
        learner = service.PARTSLearner(a)
        data = batch()
        data["valid_steps"] = np.array([0, 50])
        stats = SimpleNamespace(json=lambda: dict(size=2, max_episode_id=0, adds_total=2,
                                                 control_side="left", visual_feature=FEATURE, execute_steps=25))
        response = SimpleNamespace(raise_for_status=lambda: None,
                                   content=service.msgpack_numpy.Packer().pack(data))
        service.learner_loop.__dict__.clear()
        try:
            with patch("requests.get", return_value=stats), patch("requests.post", return_value=response) as post, \
                    patch.object(service.time, "sleep", side_effect=Finished):
                with self.assertRaises(Finished):
                    service.learner_loop(learner, a, None)
            self.assertEqual(learner.updates, 0)
            self.assertFalse(hasattr(learner, "_pos_bank"))
            self.assertEqual(service.msgpack_numpy.unpackb(post.call_args.kwargs["data"])["execute_steps"], 25)
        finally:
            service.learner_loop.__dict__.clear()

    def test_temporal_mask_preserves_prefix_and_full_window_but_stops_padding_gradients(self):
        for clone, q_weight in ((0, 0.0), (1, 0.0), (1, .15)):
            with self.subTest(clone=clone, q_weight=q_weight):
                learner = service.PARTSLearner(hargs(succ_bc_clone=clone, q_weight=q_weight))
                with torch.no_grad():
                    for parameter in learner.actor.parameters():
                        parameter.zero_()
                    learner.actor.trunk[-1].bias.fill_(float(np.arctanh(.4)))
                data = batch()
                data["action_chunk"][0, 3:] = 8.0  # contaminated padding must carry no training signal
                captured, predictions, q_outputs = [], [], []
                def capture_prediction(module, inputs, output):
                    output.retain_grad()
                    predictions.append(output)
                hooks = [learner.q1.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[2].detach().clone())),
                         learner.q1.register_forward_hook(lambda module, inputs, output: q_outputs.append(output.detach().clone())),
                         learner.actor.register_forward_hook(capture_prediction)]
                try:
                    metrics = learner.update(data)
                finally:
                    for hook in hooks:
                        hook.remove()
                for actions in captured:  # replay Q and actor Q
                    self.assertEqual(torch.count_nonzero(actions[0, 3:]).item(), 0)
                    self.assertGreater(actions[0, :3, 6].abs().sum().item(), 0)
                    self.assertGreater(actions[1, 25:, 6].abs().sum().item(), 0)
                torch.testing.assert_close(captured[0][0, :3, 6], torch.full((3,), .2))
                self.assertEqual(torch.count_nonzero(predictions[0].grad[0, 3:]).item(), 0)
                self.assertGreater(predictions[0].grad[0, :3, 6].abs().sum().item(), 0)
                self.assertGreater(predictions[0].grad[1, 25:, 6].abs().sum().item(), 0)
                expected_bc = .08 if clone == 0 else .10
                self.assertAlmostEqual(metrics["actor_loss"], expected_bc - q_weight * float(q_outputs[-1].mean()), places=5)
                np.testing.assert_array_equal(data["action_chunk"][0, 3:], np.full((47, 7), 8.0))

    def test_bootstrap_uses_gamma50_for_full_windows_and_zero_for_short_terminal(self):
        learner = service.PARTSLearner(hargs())
        data = batch()
        data["rewards"][0, 2] = 1
        data["rewards"][0, 3:] = 100  # must be masked out
        data["rewards"][1, 49] = 1
        targets = []
        original = service.F.mse_loss
        def loss(pred, target):
            targets.append(target.detach().clone())
            return original(pred, target)
        with patch.object(learner.q1_t, "forward", return_value=torch.full((2,), 2.0)), \
                patch.object(learner.q2_t, "forward", return_value=torch.full((2,), 2.0)), \
                patch.object(service.F, "mse_loss", side_effect=loss):
            learner.update(data)
        expected = torch.tensor([learner.a.gamma ** 2, learner.a.gamma ** 49 + 2 * learner.a.gamma ** 50])
        torch.testing.assert_close(targets[0], expected)
        torch.testing.assert_close(targets[1], expected)

    def test_invalid_or_missing_valid_steps_precedes_optimizer_updates(self):
        learner = service.PARTSLearner(hargs())
        for value in (None, np.array([0, 50]), np.array([51, 50]), np.array([2.5, 50]),
                      np.array([True, True]), np.array([[3], [50]]), np.array([3, 25])):
            data = batch()
            data["valid_steps"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                learner.update(data)
            self.assertEqual(learner.updates, 0)
            self.assertFalse(learner.opt_a.state)
            self.assertFalse(learner.opt_c.state)

    def test_offline_recipe_and_snapshot_preserve_execution_identity_and_valid_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "source.pkl"
            a = hargs(replay_journal=source, snapshot_dir=tmp, skill="lego_left", snapshot_replay=True)
            service.ensure_replay_contract(a)
            record = row(3)
            record["rewards"][2] = 1
            source.write_bytes(pickle.dumps(record))
            learner = service.PARTSLearner(a)
            with contextlib.redirect_stdout(io.StringIO()):
                service.write_snapshot(learner, a, 1, 1, 1)
            snap = next((pathlib.Path(tmp) / "lego_left").glob("ep0001_*"))
            self.assertEqual(torch.load(snap / "learner.pt")["execute_steps"], 25)
            self.assertEqual(pickle.loads((snap / "replay_journal.pkl").read_bytes())["valid_steps"], 3)
            build = SimpleNamespace(src=source, dst=pathlib.Path(tmp) / "offline/replay.pkl", seed=0,
                                    min_failure_len=1, dup_success=1, n_failures=None, failure_frac=None,
                                    success_frac=.8, dry_run=False, tag=None)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                offline.cmd_build(build)
            self.assertEqual(output.getvalue().count("--execute-steps 25"), 2)
            self.assertEqual(service.read_replay_contract(service.replay_contract_path(build.dst))["execute_steps"], 25)
            self.assertEqual(pickle.loads(build.dst.read_bytes())["valid_steps"], 3)
            for changes in (dict(valid_steps=0), dict(valid_steps=51), dict(valid_steps=2.5), dict(execute_steps=None)):
                source.write_bytes(pickle.dumps({**record, **changes}))
                build.dst = pathlib.Path(tmp) / "rejected/replay.pkl"
                with self.assertRaises(SystemExit):
                    offline.cmd_build(build)
                self.assertFalse(build.dst.parent.exists())


if __name__ == "__main__":
    unittest.main()

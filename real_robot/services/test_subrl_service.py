"""CPU-only service regressions. Run with ~/venvs/sam3/bin/python this_file.py."""
import contextlib
import io
import pathlib
import pickle
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import subrl_rl_service as service
import subrl_offline_buffer as offline


def args(**changes):
    values = dict(z_dim=4, proprio_dim=7, chunk_len=3, action_dim=7, hidden=8,
                  device="cpu", lr=3e-4, gamma=0.99, clip_grad=10, fixed_std=0.05,
                  ckpt="", no_learner=False, actor_update_period=1, ref_dropout=0.0,
                  bc_weight=0.5, bc_fail_weight=0.5, succ_bc_clone=1,
                  q_weight=0.15, td3bc_alpha=0.0, tau=0.005)
    values.update(changes)
    return SimpleNamespace(**values)


class ServiceTests(unittest.TestCase):
    def test_replay_contract_new_empty_and_matching_resume(self):
        for empty_file in (False, True):
            with self.subTest(empty_file=empty_file), tempfile.TemporaryDirectory() as tmp:
                journal = pathlib.Path(tmp) / "replay.pkl"
                if empty_file:
                    journal.touch()
                a = args(replay_journal=journal, action_mask="0,0,0,0,0,0,1")
                path = service.ensure_replay_contract(a)
                self.assertEqual(path, journal.with_name("replay.pkl.contract.json"))
                identity = service.read_replay_contract(path)
                self.assertEqual(identity, dict(schema_version=1, z_dim=4, proprio_dim=7,
                                               chunk_len=3, action_dim=7, action_mask=[0.0] * 6 + [1.0]))
                original = path.read_bytes()
                journal.write_bytes(b"data now exists")
                self.assertEqual(service.ensure_replay_contract(a), path)
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(journal.read_bytes(), b"data now exists")

    def test_replay_contract_rejects_legacy_masked_data_without_relabeling(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            journal.write_bytes(b"legacy data")
            a = args(replay_journal=journal, action_mask="0,0,0,0,0,0,1")
            with self.assertRaisesRegex(RuntimeError, "legacy data"):
                service.ensure_replay_contract(a)
            self.assertFalse(service.replay_contract_path(journal).exists())
            self.assertEqual(journal.read_bytes(), b"legacy data")
            self.assertIsNone(service.ensure_replay_contract(args(replay_journal=journal)))
            self.assertFalse(service.replay_contract_path(journal).exists())

    def test_replay_contract_rejects_mask_and_dimension_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            a = args(replay_journal=journal, action_mask="0,0,0,0,0,0,1")
            path = service.ensure_replay_contract(a)
            original = path.read_bytes()
            journal.write_bytes(b"unchanged")
            for change in (dict(action_mask=None), dict(chunk_len=4), dict(z_dim=5),
                           dict(proprio_dim=8), dict(action_dim=8, action_mask=[0] * 7 + [1])):
                with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "contract mismatch"):
                    service.ensure_replay_contract(SimpleNamespace(**{**vars(a), **change}))
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(journal.read_bytes(), b"unchanged")
            path.write_text('{"schema_version": 1}')
            with self.assertRaisesRegex(RuntimeError, "Invalid replay contract"):
                service.ensure_replay_contract(a)
            self.assertEqual(path.read_text(), '{"schema_version": 1}')

    def test_inference_does_not_create_or_inspect_replay_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "missing" / "replay.pkl"
            a = args(no_learner=True, with_replay=False, replay_journal=journal,
                     action_mask="0,0,0,0,0,0,1")
            self.assertIsNone(service.ensure_replay_contract(a))
            self.assertFalse(journal.parent.exists())
            journal.parent.mkdir()
            path = service.replay_contract_path(journal)
            path.write_text("unrelated invalid contract")
            self.assertIsNone(service.ensure_replay_contract(a))
            self.assertEqual(path.read_text(), "unrelated invalid contract")

    def test_external_masked_replay_requires_matching_live_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            a = args(replay_journal=journal, action_mask="0,0,0,0,0,0,1",
                     replay_url="http://unused", with_replay=False)
            for remote in (str(journal), str(journal.parent / "old_v2.pkl"), None):
                response = SimpleNamespace(raise_for_status=lambda: None,
                                           json=lambda: {"journal_path": remote})
                with self.subTest(remote=remote), patch("requests.get", return_value=response):
                    if remote == str(journal):
                        service.check_external_masked_replay(a)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "journal mismatch"):
                            service.check_external_masked_replay(a)
            import requests
            with patch("requests.get", side_effect=requests.ConnectionError("offline")):
                with self.assertRaisesRegex(RuntimeError, "Cannot verify external masked replay"):
                    service.check_external_masked_replay(a)
            for change in (dict(action_mask=None), dict(no_learner=True), dict(with_replay=True)):
                with self.subTest(skip=change), patch("requests.get") as get:
                    service.check_external_masked_replay(SimpleNamespace(**{**vars(a), **change}))
                    get.assert_not_called()

    def test_snapshot_preserves_replay_contract_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "online" / "replay.pkl"
            a = args(replay_journal=journal, action_mask="0,0,0,0,0,0,1",
                     snapshot_dir=tmp, skill="lego", snapshot_replay=True)
            source_contract = service.ensure_replay_contract(a)
            journal.write_bytes(b"source replay")
            learner = service.SubRLLearner(a)
            with contextlib.redirect_stdout(io.StringIO()):
                service.write_snapshot(learner, a, 1, 1, 1)
            snapshots = list((pathlib.Path(tmp) / "lego").glob("ep0001_*"))
            self.assertEqual(len(snapshots), 1)
            copied_journal = snapshots[0] / "replay_journal.pkl"
            copied_contract = service.replay_contract_path(copied_journal)
            self.assertEqual(copied_journal.read_bytes(), b"source replay")
            self.assertEqual(service.read_replay_contract(copied_contract),
                             service.read_replay_contract(source_contract))
            journal.write_bytes(b"new source contents")
            # Freeze the minute-derived path and exercise real filesystem refusal.
            import datetime
            frozen_now = datetime.datetime.strptime(
                snapshots[0].name.removeprefix("ep0001_"), "%Y%m%d_%H%M")
            with patch("datetime.datetime") as clock:
                clock.now.return_value = frozen_now
                with self.assertRaises(FileExistsError):
                    service.write_snapshot(learner, a, 1, 1, 1)
            self.assertEqual(copied_journal.read_bytes(), b"source replay")

    def test_offline_build_preserves_validated_source_replay_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "online" / "replay.pkl"
            a = args(replay_journal=src, action_mask="0,0,0,0,0,0,1")
            source_contract = service.ensure_replay_contract(a)
            transition = dict(z_rl=np.zeros(4), proprio=np.zeros(7),
                              ref_chunk=np.zeros((3, 7)), action_chunk=np.zeros((3, 7)),
                              rewards=np.array([0, 0, 1]), done=True, next_z_rl=np.zeros(4),
                              next_proprio=np.zeros(7), next_ref_chunk=np.zeros((3, 7)))
            src.write_bytes(pickle.dumps(transition))
            original = src.read_bytes()
            dst = pathlib.Path(tmp) / "offline" / "replay.pkl"
            build = SimpleNamespace(src=src, dst=dst, seed=0, min_failure_len=1,
                                    dup_success=1, n_failures=None, failure_frac=None,
                                    success_frac=0.8, dry_run=False, tag=None)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                offline.cmd_build(build)
            self.assertIn("--action-mask 0,0,0,0,0,0,1", output.getvalue())
            self.assertEqual(service.read_replay_contract(service.replay_contract_path(dst)),
                             service.read_replay_contract(source_contract))
            self.assertEqual(service.ensure_replay_contract(args(**{
                **vars(a), "replay_journal": dst})), service.replay_contract_path(dst))
            self.assertEqual(src.read_bytes(), original)
            collision = pathlib.Path(tmp) / "collision" / "replay.pkl"
            collision.parent.mkdir()
            existing = service.replay_contract_path(collision)
            existing.write_text("existing contract must remain unchanged")
            build.dst = collision
            with contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(SystemExit, "refusing to overwrite its lineage"):
                offline.cmd_build(build)
            self.assertFalse(collision.exists())
            self.assertEqual(existing.read_text(), "existing contract must remain unchanged")
            # A derived legacy journal cannot silently acquire a masked identity.
            source_contract.unlink()
            legacy_dst = pathlib.Path(tmp) / "legacy_offline" / "replay.pkl"
            build.dst = legacy_dst
            with contextlib.redirect_stdout(io.StringIO()):
                offline.cmd_build(build)
            self.assertFalse(service.replay_contract_path(legacy_dst).exists())
            with self.assertRaisesRegex(RuntimeError, "legacy data"):
                service.ensure_replay_contract(args(**{**vars(a), "replay_journal": legacy_dst}))

    def test_offline_build_refuses_source_contract_dimension_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "replay.pkl"
            service.ensure_replay_contract(args(replay_journal=src, action_mask="0,0,0,0,0,0,1"))
            src.write_bytes(pickle.dumps(dict(z_rl=np.zeros(9), rewards=np.array([0, 0, 1]), done=True)))
            dst = pathlib.Path(tmp) / "out" / "replay.pkl"
            with self.assertRaisesRegex(SystemExit, "z_rl shape"):
                offline.cmd_build(SimpleNamespace(src=src, dst=dst))
            self.assertFalse(dst.parent.exists())

    def test_action_mask_validation(self):
        self.assertEqual(service.parse_action_mask(None, 7), (1.0,) * 7)
        self.assertEqual(service.parse_action_mask("0,0,0,0,0,0,1.0", 7), (0.0,) * 6 + (1.0,))
        for invalid in ("0,0,1", "0,0,0,0,0,0,0", "0,0,0,0,0,0,nan",
                        "0,0,0,0,0,0,0.5", "0,0,0,0,0,0,2"):
            with self.subTest(mask=invalid), self.assertRaises(ValueError):
                service.parse_action_mask(invalid, 7)

    def test_inference_masks_disabled_coordinates_after_exploration(self):
        a = args(action_mask="0,0,0,0,0,0,1")
        learner = service.SubRLLearner(a)
        inputs = (np.zeros(a.z_dim), np.zeros(a.proprio_dim),
                  np.zeros((a.chunk_len, a.action_dim)))
        with patch.object(learner.actor, "forward", return_value=torch.full((1, 3, 7), 0.4)):
            np.testing.assert_array_equal(learner.infer(*inputs, False), np.zeros((3, 7)))
            learner.updates = 1
            for deterministic, expected in ((True, 0.4), (False, 1.0)):
                with self.subTest(deterministic=deterministic), \
                        patch.object(torch, "randn_like", side_effect=lambda x: torch.full_like(x, 20.0)):
                    actual = learner.infer(*inputs, deterministic)
                np.testing.assert_array_equal(actual[:, :6], np.zeros((3, 6)))
                np.testing.assert_allclose(actual[:, 6], expected)

    def test_training_masks_all_critic_actions_and_actor_gradients(self):
        for clone, q_weight in ((0, 0.0), (1, 0.0), (1, 0.15)):
            with self.subTest(succ_bc_clone=clone, q_weight=q_weight):
                a = args(action_mask="0,0,0,0,0,0,1", succ_bc_clone=clone, q_weight=q_weight)
                learner = service.SubRLLearner(a)
                # Known actor output makes the BC scale test independent of init.
                with torch.no_grad():
                    for parameter in learner.actor.parameters():
                        parameter.zero_()
                    learner.actor.trunk[-1].bias.fill_(float(np.arctanh(0.4)))
                batch = dict(z_rl=np.zeros((2, 4)), proprio=np.zeros((2, 7)),
                             ref_chunk=np.zeros((2, 3, 7)), action_chunk=np.ones((2, 3, 7)),
                             rewards=np.zeros((2, 3)), done=np.zeros(2),
                             next_z_rl=np.zeros((2, 4)), next_proprio=np.zeros((2, 7)),
                             next_ref_chunk=np.zeros((2, 3, 7)), success=np.array([1, 0]))
                batch["action_chunk"][:, :, 6] = 0.2
                captured = {}
                hooks = []
                for name in ("q1", "q2", "q1_t", "q2_t"):
                    def capture(module, inputs, name=name):
                        captured.setdefault(name, []).append(inputs[2].detach().clone())
                    hooks.append(getattr(learner, name).register_forward_pre_hook(capture))
                raw_predictions = []
                q_outputs = []
                hooks.append(learner.q1.register_forward_hook(
                    lambda module, inputs, output: q_outputs.append(output.detach().clone())))
                def capture_prediction(module, inputs, output):
                    output.retain_grad()
                    raw_predictions.append(output)
                hooks.append(learner.actor.register_forward_hook(capture_prediction))
                try:
                    with patch.object(torch, "randn_like", side_effect=lambda x: torch.full_like(x, 20.0)):
                        metrics = learner.update(batch)
                finally:
                    for hook in hooks:
                        hook.remove()
                self.assertEqual({key: len(value) for key, value in captured.items()},
                                 dict(q1=2, q2=1, q1_t=1, q2_t=1))
                for calls in captured.values():
                    for action in calls:
                        self.assertEqual(torch.count_nonzero(action[:, :, :6]).item(), 0)
                        self.assertGreater(torch.count_nonzero(action[:, :, 6]).item(), 0)
                torch.testing.assert_close(captured["q1"][0][:, :, 6], torch.full((2, 3), 0.2))
                self.assertEqual(torch.count_nonzero(raw_predictions[0].grad[:, :, :6]).item(), 0)
                self.assertGreater(raw_predictions[0].grad[:, :, 6].abs().sum().item(), 0)
                # Enabled-coordinate mean: .5 * .4**2 (zero anchor), or
                # .5 * (.4-.2)**2 + .5 * .4**2 (success/failure anchors).
                expected_bc = 0.08 if clone == 0 else 0.10
                self.assertAlmostEqual(metrics["actor_loss"],
                                       expected_bc - q_weight * float(q_outputs[-1].mean()), places=5)
                # Masking the tensor must not rewrite source replay arrays.
                np.testing.assert_array_equal(batch["action_chunk"][:, :, :6], np.ones((2, 3, 6)))

    def test_checkpoint_action_mask_is_required_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "learner.pt"
            full = service.SubRLLearner(args())
            full.updates = 7
            full.save(path)
            checkpoint = torch.load(path)
            del checkpoint["action_mask"]
            torch.save(checkpoint, path)  # historical checkpoints imply all ones
            masked = service.SubRLLearner(args(action_mask="0,0,0,0,0,0,1"))
            before = {k: v.clone() for k, v in masked.actor.state_dict().items()}
            self.assertFalse(masked.load(path))
            self.assertEqual(masked.updates, 0)
            for key, value in masked.actor.state_dict().items():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
            self.assertTrue(full.load(path))
            masked.updates = 3
            masked.save(path)
            self.assertEqual(torch.load(path)["action_mask"], [0.0] * 6 + [1.0])
            restored = service.SubRLLearner(args(action_mask=[0.0] * 6 + [1.0]))
            self.assertTrue(restored.load(path))
            self.assertEqual(restored.updates, 3)
            self.assertFalse(full.load(path))
            self.assertEqual(full.updates, 7)

    def test_eval_requires_trained_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = args(ckpt=str(pathlib.Path(tmp) / "missing.pt"), no_learner=True)
            learner = service.SubRLLearner(a)
            with self.assertRaises(RuntimeError):
                service.restore_checkpoint(learner, a)
            learner.save(a.ckpt)
            with self.assertRaises(RuntimeError):
                service.restore_checkpoint(learner, a)
            learner.updates = 2
            learner.save(a.ckpt)
            restored = service.SubRLLearner(a)
            self.assertTrue(service.restore_checkpoint(restored, a))
            self.assertEqual(restored.updates, 2)

    def test_invalid_resume_does_not_partially_load_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = args(ckpt=str(pathlib.Path(tmp) / "bad.pt"))
            source = service.SubRLLearner(a)
            source.save(a.ckpt)
            ck = torch.load(a.ckpt)
            ck["q2_t"]["trunk.0.weight"] = torch.zeros(1)
            torch.save(ck, a.ckpt)
            original_file = pathlib.Path(a.ckpt).read_bytes()
            learner = service.SubRLLearner(a)
            original_actor = {k: v.clone() for k, v in learner.actor.state_dict().items()}
            with self.assertRaises(RuntimeError):
                service.restore_checkpoint(learner, a)
            for key, value in learner.actor.state_dict().items():
                self.assertTrue(torch.equal(value, original_actor[key]))
            self.assertEqual(pathlib.Path(a.ckpt).read_bytes(), original_file)

    def test_wait_for_new_data_skips_old_replay_until_growth_without_changing_default_or_offline(self):
        class Finished(BaseException):
            pass

        class Learner:
            def __init__(self):
                self.updates, self.param_version = 3000, 1500

            def update(self, batch):
                self.updates += 1
                return {}

            def save(self, path):
                pathlib.Path(path).write_text(str(self.updates))

        cases = (("waiting", True, 0, [480, 480, 481, 481]),
                 ("legacy_default", False, 0, [480, 480]),
                 ("offline_ignores_flag", True, 2, [480]))
        for name, wait, budget, adds_sequence in cases:
            with self.subTest(mode=name), tempfile.TemporaryDirectory() as tmp:
                service.learner_loop.__dict__.clear()
                a = args(replay_url="http://unused", replay_journal=None, warmup_min=100,
                         warmup_episodes=25, offline_updates=budget, utd=2,
                         offline_ckpt_every=2, snapshot_dir=tmp, skill="lego",
                         run_name="wait_test", batch_size=2, pos_frac=0, log_every=10,
                         snapshot_every_episodes=0, update_interval_s=0)
                if wait:  # absent field tests compatibility with old callers
                    a.wait_for_new_data = True
                learner = Learner()
                remaining = iter(adds_sequence)
                before_polls = []

                def stats(*_args, **_kwargs):
                    try:
                        adds = next(remaining)
                    except StopIteration:
                        raise Finished()
                    before_polls.append((post.call_count, learner.updates))
                    return SimpleNamespace(json=lambda: dict(size=480, max_episode_id=63, adds_total=adds))

                response = SimpleNamespace(raise_for_status=lambda: None,
                                           content=service.msgpack_numpy.Packer().pack({}))
                output = io.StringIO()
                with patch("requests.get", side_effect=stats), \
                        patch("requests.post", return_value=response) as post, \
                        patch("time.sleep"), patch("os._exit", side_effect=Finished), \
                        patch.object(service, "_kill_replay_child"), contextlib.redirect_stdout(output):
                    with self.assertRaises(Finished):
                        service.learner_loop(learner, a, None)
                self.assertEqual(learner.updates, 3002)
                self.assertEqual(post.call_count, 2)
                if name == "waiting":
                    self.assertEqual(before_polls, [(0, 3000), (0, 3000), (0, 3000), (2, 3002)])
                    self.assertIn("loaded actor ready; waiting for new replay data", output.getvalue())
                    self.assertIn("adds_total 480 -> 481", output.getvalue())
                elif name == "legacy_default":
                    self.assertEqual(before_polls, [(0, 3000), (2, 3002)])
                    self.assertNotIn("waiting for new replay data", output.getvalue())
                else:
                    self.assertEqual(before_polls, [(0, 3000)])
                    self.assertNotIn("waiting for new replay data", output.getvalue())
                    final = pathlib.Path(tmp) / "lego/offline/wait_test_off_upd003002/learner.pt"
                    self.assertEqual(final.read_text(), "3002")
        service.learner_loop.__dict__.clear()

    def test_offline_budget_counts_executed_updates(self):
        class Finished(BaseException):
            pass

        class Learner:
            updates = 0
            param_version = 0

            def update(self, batch):
                self.updates += 1
                return {}

            def save(self, path):
                pathlib.Path(path).write_text(str(self.updates))

        for budget in (3, 5, 12):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as tmp:
                service.learner_loop.__dict__.clear()
                a = args(replay_url="http://unused", replay_journal=None, warmup_min=1,
                         warmup_episodes=0, offline_updates=budget, utd=5,
                         offline_ckpt_every=5, snapshot_dir=tmp, skill="lego",
                         run_name="test", batch_size=2, pos_frac=0, log_every=10)
                learner = Learner()
                stats = SimpleNamespace(json=lambda: dict(size=2, max_episode_id=0, adds_total=2))
                batch = SimpleNamespace(raise_for_status=lambda: None,
                                        content=service.msgpack_numpy.Packer().pack({}))
                with patch("requests.get", return_value=stats), patch("requests.post", return_value=batch), \
                        patch("os._exit", side_effect=Finished), patch.object(service, "_kill_replay_child"):
                    with self.assertRaises(Finished):
                        service.learner_loop(learner, a, None)
                self.assertEqual(learner.updates, budget)
                final = pathlib.Path(tmp) / "lego/offline" / f"test_off_upd{budget:06d}" / "learner.pt"
                self.assertEqual(final.read_text(), str(budget))
        service.learner_loop.__dict__.clear()


if __name__ == "__main__":
    unittest.main()

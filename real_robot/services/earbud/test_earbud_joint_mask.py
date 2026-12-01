"""CPU insertion regressions: six joint residuals, no gripper correction.

Run with ~/venvs/sam3/bin/python -m unittest test_earbud_joint_mask from this
directory. These tests use synthetic replay and never open a robot service.
"""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pathlib as _pathlib
import sys as _sys
_SERVICES_DIR = _pathlib.Path(__file__).resolve().parents[1]  # shared PARTS services
if str(_SERVICES_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SERVICES_DIR))

import parts_rl_service as service


MASK = "1,1,1,1,1,1,0"
NETWORKS = ("actor", "actor_t", "q1", "q2", "q1_t", "q2_t")


def insertion_args(**changes):
    # Keep real insertion action/proprio/chunk shapes; smaller features/hidden
    # layers make the learner's full forward/backward pass cheap on CPU.
    values = dict(z_dim=4, proprio_dim=14, chunk_len=25, action_dim=7,
                  hidden=8, device="cpu", lr=3e-4, gamma=.99, clip_grad=0,
                  fixed_std=.05, actor_update_period=1, ref_dropout=0.,
                  bc_weight=.5, bc_fail_weight=.25, succ_bc_clone=1,
                  q_weight=.15, td3bc_alpha=0., tau=.005, action_mask=MASK)
    values.update(changes)
    return SimpleNamespace(**values)


def insertion_batch():
    rng = np.random.default_rng(77)
    data = dict(z_rl=rng.normal(size=(2, 4)).astype(np.float32),
                proprio=rng.normal(size=(2, 14)).astype(np.float32),
                ref_chunk=rng.normal(size=(2, 25, 7)).astype(np.float32),
                action_chunk=np.full((2, 25, 7), .2, np.float32),
                rewards=np.zeros((2, 25), np.float32),
                done=np.array([True, False]), success=np.array([1., 0.]),
                valid_steps=np.array([11, 25], np.int32),
                next_z_rl=rng.normal(size=(2, 4)).astype(np.float32),
                next_proprio=rng.normal(size=(2, 14)).astype(np.float32),
                next_ref_chunk=rng.normal(size=(2, 25, 7)).astype(np.float32))
    data["action_chunk"][1, :, :6] = .8
    data["action_chunk"][0, :, 6] = 99.
    data["action_chunk"][1, :, 6] = -88.
    data["rewards"][0, 10] = 1.
    data["proprio"][:, [6, 13]] = [.65, .75]
    data["next_proprio"][:, [6, 13]] = [.7, .8]
    data["ref_chunk"][:, :, 6] = .85
    data["next_ref_chunk"][:, :, 6] = .95
    return data


def constant_actor(actor, residual=.4):
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.trunk[-1].bias.fill_(float(np.arctanh(residual)))


class EarbudJointMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(12)

    def test_inference_masks_gripper_after_exploration_and_keeps_sft_grip_context(self):
        learner = service.PARTSLearner(insertion_args())
        constant_actor(learner.actor)
        data = insertion_batch()
        inputs = tuple(data[name][0] for name in ("z_rl", "proprio", "ref_chunk"))
        np.testing.assert_array_equal(learner.infer(*inputs, False), np.zeros((25, 7)))
        captured = []
        hook = learner.actor.register_forward_pre_hook(
            lambda module, args: captured.append(tuple(value.detach().clone() for value in args)))
        learner.updates = 1
        try:
            for deterministic, expected in ((True, .4), (False, 1.)):
                with self.subTest(deterministic=deterministic), patch.object(
                        torch, "randn_like", side_effect=lambda value: torch.full_like(value, 20.)):
                    actual = learner.infer(*inputs, deterministic)
                np.testing.assert_array_equal(actual[:, 6], np.zeros(25))
                np.testing.assert_allclose(actual[:, :6], expected)
        finally:
            hook.remove()
        self.assertEqual(len(captured), 2)
        for _, proprio, reference in captured:
            torch.testing.assert_close(proprio[0], torch.from_numpy(inputs[1]), rtol=0, atol=0)
            torch.testing.assert_close(reference[0], torch.from_numpy(inputs[2]), rtol=0, atol=0)
        self.assertGreater(float(captured[0][2][:, :, 6].abs().sum()), 0)

    def test_training_masks_all_critic_paths_and_normalizes_bc_over_six_joints(self):
        for clone, q_weight in ((0, 0.), (1, 0.), (1, .15)):
            with self.subTest(success_clone=clone, q_weight=q_weight):
                learner = service.PARTSLearner(insertion_args(succ_bc_clone=clone, q_weight=q_weight))
                constant_actor(learner.actor)
                constant_actor(learner.actor_t)
                data = insertion_batch()
                original = copy.deepcopy(data)
                calls = {name: [] for name in NETWORKS}
                raw_predictions, actor_q = [], []

                def record_input(name):
                    def record(module, args):
                        calls[name].append(tuple(value.detach().clone() for value in args))
                    return record

                def record_prediction(module, args, output):
                    output.retain_grad()
                    raw_predictions.append(output)

                hooks = [getattr(learner, name).register_forward_pre_hook(record_input(name))
                         for name in NETWORKS]
                hooks.append(learner.actor.register_forward_hook(record_prediction))
                hooks.append(learner.q1.register_forward_hook(
                    lambda module, args, output: actor_q.append(output.detach().clone())))
                bias_before = learner.actor.trunk[-1].bias.detach().clone().reshape(25, 7)
                critic_grip_before = {
                    name: getattr(learner, name).a_proj.weight[:, 6::7].detach().clone()
                    for name in ("q1", "q2")}
                try:
                    # The bootstrap action must be masked even when noise would
                    # otherwise saturate its gripper coordinate at +1.
                    with patch.object(torch, "randn_like",
                                      side_effect=lambda value: torch.full_like(value, 20.)):
                        metrics = learner.update(data)
                finally:
                    for hook in hooks:
                        hook.remove()

                self.assertEqual(len(calls["q1"]), 2)  # replay Q and actor Q
                for name in ("q1", "q2", "q1_t", "q2_t"):
                    self.assertTrue(calls[name], name)
                    for _, _, action in calls[name]:
                        self.assertEqual(torch.count_nonzero(action[:, :, 6]).item(), 0, name)
                        self.assertGreater(float(action[:, :, :6].abs().sum()), 0, name)
                expected_replay = torch.from_numpy(original["action_chunk"].copy())
                expected_replay[:, :, 6] = 0
                expected_replay[0, 11:] = 0
                for name in ("q1", "q2"):
                    torch.testing.assert_close(calls[name][0][2], expected_replay, rtol=0, atol=0)
                    # A masked critic input must not train the corresponding
                    # input weights, even when replay stored large residuals.
                    torch.testing.assert_close(getattr(learner, name).a_proj.weight[:, 6::7],
                                               critic_grip_before[name], rtol=0, atol=0)
                for name in ("q1_t", "q2_t"):
                    torch.testing.assert_close(calls[name][0][2][:, :, :6], torch.ones((2, 25, 6)))
                predicted = calls["q1"][1][2]
                self.assertEqual(torch.count_nonzero(predicted[0, 11:]).item(), 0)
                torch.testing.assert_close(predicted[0, :11, :6], torch.full((11, 6), .4))

                # Absolute SFT gripper positions remain meaningful observations;
                # the residual mask must never erase them (or robot proprio).
                for name in NETWORKS:
                    for _, proprio, last_input in calls[name]:
                        next_state = name.endswith("_t")
                        source = "next_proprio" if next_state else "proprio"
                        torch.testing.assert_close(proprio, torch.from_numpy(original[source]), rtol=0, atol=0)
                        if name.startswith("actor"):
                            source = "next_ref_chunk" if next_state else "ref_chunk"
                            torch.testing.assert_close(last_input, torch.from_numpy(original[source]), rtol=0, atol=0)

                gradient = raw_predictions[0].grad
                self.assertEqual(torch.count_nonzero(gradient[:, :, 6]).item(), 0)
                self.assertEqual(torch.count_nonzero(gradient[0, 11:]).item(), 0)
                self.assertGreater(float(gradient[:, :, :6].abs().sum()), 0)
                bias_after = learner.actor.trunk[-1].bias.detach().reshape(25, 7)
                torch.testing.assert_close(bias_after[:, 6], bias_before[:, 6], rtol=0, atol=0)
                self.assertGreater(float((bias_after[:, :6] - bias_before[:, :6]).abs().sum()), 0)
                # Zero-anchor BC: .5 * .4**2. Success cloning: .5 * (.4-.2)**2
                # plus failure anchor .25 * .4**2. Neither is diluted by a
                # seventh, disabled coordinate or terminal window padding.
                expected_bc = .08 if clone == 0 else .06
                self.assertAlmostEqual(metrics["actor_loss"],
                                       expected_bc - q_weight * float(actor_q[-1].mean()), places=6)
                self.assertEqual((learner.updates, learner.param_version), (1, 1))
                for name in original:
                    np.testing.assert_array_equal(data[name], original[name])

    def test_unexecuted_gripper_replay_values_cannot_change_learning(self):
        settings = insertion_args(ref_dropout=.5, fixed_std=.2, actor_update_period=2)
        clean = service.PARTSLearner(settings)
        polluted = service.PARTSLearner(settings)
        for name in NETWORKS:
            getattr(polluted, name).load_state_dict(getattr(clean, name).state_dict())
        clean_batch = insertion_batch()
        clean_batch["action_chunk"][:, :, 6] = 0
        polluted_batch = copy.deepcopy(clean_batch)
        polluted_batch["action_chunk"][0, :, 6] = 10000.
        polluted_batch["action_chunk"][1, :, 6] = -20000.
        original = copy.deepcopy(polluted_batch)

        # Includes both actor-update and critic-only iterations with smoothing
        # noise/reference dropout. Identical seeds isolate replay contamination.
        for iteration in range(3):
            torch.manual_seed(101 + iteration)
            clean_metrics = clean.update(clean_batch)
            torch.manual_seed(101 + iteration)
            polluted_metrics = polluted.update(polluted_batch)
            self.assertEqual(clean_metrics, polluted_metrics)
            for name in NETWORKS:
                for key, value in getattr(clean, name).state_dict().items():
                    torch.testing.assert_close(value, getattr(polluted, name).state_dict()[key],
                                               rtol=0, atol=0, msg=f"{iteration}: {name}.{key}")
        self.assertEqual((clean.updates, clean.param_version), (3, 2))
        self.assertEqual((polluted.updates, polluted.param_version), (3, 2))
        for name in original:
            np.testing.assert_array_equal(polluted_batch[name], original[name])


if __name__ == "__main__":
    unittest.main()

"""Insertion mask and terminal padding survive a replay restart on CPU."""

import json
import pathlib
import pickle
import tempfile
import unittest

import numpy as np

import pathlib as _pathlib
import sys as _sys
_SERVICES_DIR = _pathlib.Path(__file__).resolve().parents[1]  # shared PARTS services
if str(_SERVICES_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SERVICES_DIR))

import serve_replay


MASK = [1, 1, 1, 1, 1, 1, 0]


def row():
    return dict(z_rl=np.zeros(4), proprio=np.zeros(14),
                ref_chunk=np.full((25, 7), .3), action_chunk=np.zeros((25, 7)),
                rewards=np.zeros(25), done=True, next_z_rl=np.zeros(4),
                next_proprio=np.zeros(14), next_ref_chunk=np.full((25, 7), .4),
                source=1, episode_id=7, action_mask=MASK, valid_steps=3)


def prepare(journal):
    journal.with_name(journal.name + ".contract.json").write_text(json.dumps(
        dict(schema_version=1, z_dim=4, proprio_dim=14, chunk_len=25,
             action_dim=7, action_mask=MASK)))


def manager(journal):
    return serve_replay.create_replay_manager(
        capacity=10, journal=journal, action_mask=MASK, require_action_mask=True)


class InsertionReplayTests(unittest.TestCase):
    def test_mask_only_contract_preserves_padding_and_absolute_gripper_on_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            prepare(journal)
            replay = manager(journal)
            replay.add_transition(row())
            with journal.open("rb") as stream:
                saved = pickle.load(stream)
            self.assertEqual(saved["action_mask"], MASK)
            self.assertEqual(saved["valid_steps"], 3)
            self.assertIsNone(saved.get("control_side"))
            self.assertIsNone(saved.get("visual_feature"))
            self.assertIsNone(saved.get("execute_steps"))
            original = journal.read_bytes()
            restored = manager(journal)
            self.assertEqual(restored.stats()["size"], 1)
            self.assertEqual(restored.stats()["action_mask"], MASK)
            self.assertTrue(restored.stats()["require_action_mask"])
            sample = restored.sample_batch(1)
            self.assertEqual(int(sample["valid_steps"][0]), 3)
            np.testing.assert_allclose(sample["ref_chunk"][0, :, 6], .3, atol=1e-3)
            np.testing.assert_allclose(sample["next_ref_chunk"][0, :, 6], .4, atol=1e-3)
            np.testing.assert_array_equal(sample["action_chunk"][0, :, 6], 0)
            self.assertEqual(journal.read_bytes(), original)

    def test_corrupt_mask_only_replay_refuses_without_renaming_or_empty_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            prepare(journal)
            for content in (b"corrupt", pickle.dumps(row())[:-5],
                            pickle.dumps({**row(), "action_mask": [1] * 7})):
                with self.subTest(content_length=len(content)):
                    journal.write_bytes(content)
                    with self.assertRaises(RuntimeError):
                        manager(journal)
                    self.assertEqual(journal.read_bytes(), content)
                    self.assertFalse(journal.with_suffix(".pkl.unreadable.bak").exists())

    def test_wrong_mask_batch_is_rejected_before_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = pathlib.Path(tmp) / "replay.pkl"
            prepare(journal)
            replay = manager(journal)
            with self.assertRaises(ValueError):
                replay.add_transitions([row(), {**row(), "action_mask": [1] * 7}])
            self.assertEqual(replay.stats()["size"], 0)
            self.assertFalse(journal.exists())


if __name__ == "__main__":
    unittest.main()

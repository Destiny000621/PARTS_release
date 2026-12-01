"""Offline migration contract regression; no services or robot dependencies."""
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import torch

from migrate_lego_arm7 import (ChunkActor, QNet, GRIPPER_MASK, LEFT_FEATURE,
                               _identity, migrate_arm7)


class Arm7MigrationTests(unittest.TestCase):
    def test_preserves_policy_and_replay_and_refuses_invalid_or_divergent_files(self):
        torch.set_num_threads(1)
        for side in ("right", "left"):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                journal, ckpt = p / "source.pkl", p / "source.pt"
                row = dict(z_rl=np.ones(2048, np.float32), next_z_rl=np.zeros(2048, np.float32),
                           proprio=np.zeros(7, np.float32), next_proprio=np.ones(7, np.float32),
                           ref_chunk=np.ones((50, 7), np.float32),
                           next_ref_chunk=np.zeros((50, 7), np.float32),
                           action_chunk=np.zeros((50, 7), np.float32),
                           rewards=np.zeros(50, np.float32), done=True, success=1,
                           valid_steps=50, control_side=side, execute_steps=25,
                           reward_source="human", episode_id=17)
                row["action_chunk"][:, 6] = -.2
                row["rewards"][-1] = 1
                if side == "left":
                    row["visual_feature"] = LEFT_FEATURE
                    row["action_mask"] = GRIPPER_MASK
                source_data = pickle.dumps(row)
                journal.write_bytes(source_data)
                journal.with_name(journal.name + ".contract.json").write_text(
                    json.dumps(_identity(side, GRIPPER_MASK)))
                state = {name: cls(2048, 7, 50, 7, hidden=8).state_dict()
                         for cls, names in [(ChunkActor, ("actor", "actor_t")),
                                            (QNet, ("q1", "q2", "q1_t", "q2_t"))]
                         for name in names}
                state.update(action_mask=GRIPPER_MASK, control_side=side,
                             visual_feature=LEFT_FEATURE if side == "left" else None,
                             execute_steps=25, updates=4770, param_version=2385)
                torch.save(state, ckpt)
                source_ckpt = ckpt.read_bytes()
                output = p / "new"
                args = (journal, ckpt, output / "journal.pkl", output / "learner.pt", output / "manifest.json")
                report = migrate_arm7(*args, control_side=side)
                if side == "right":
                    self.assertEqual((output / "journal.pkl").read_bytes(), source_data)
                    self.assertTrue(report["assertions"]["journal_byte_identical"])
                else:
                    migrated_row = pickle.loads((output / "journal.pkl").read_bytes())
                    self.assertEqual(migrated_row["action_mask"], [1.] * 7)
                    self.assertEqual(migrated_row["behavior_action_mask"], GRIPPER_MASK)
                    for key in row:
                        if key != "action_mask":
                            np.testing.assert_array_equal(migrated_row[key], row[key])
                    self.assertFalse(report["assertions"]["journal_byte_identical"])
                self.assertEqual(json.loads((output / "journal.pkl.contract.json").read_text()),
                                 _identity(side, [1.] * 7))
                result = torch.load(output / "learner.pt", map_location="cpu", weights_only=False)
                self.assertEqual(result["updates"], 4770)
                self.assertEqual(report["replay"]["complete_episodes"], 1)
                for name in ("actor", "actor_t"):
                    for key in state[name]:
                        if key in ("trunk.4.weight", "trunk.4.bias"):
                            self.assertTrue(torch.equal(state[name][key][6::7], result[name][key][6::7]))
                            self.assertEqual(torch.count_nonzero(result[name][key][torch.arange(350) % 7 < 6]), 0)
                        else:
                            self.assertTrue(torch.equal(state[name][key], result[name][key]))
                # Identical reruns are safe; any conflicting file must block all writes.
                migrate_arm7(*args, control_side=side)
                blocked = p / "blocked"
                blocked.mkdir()
                (blocked / "learner.pt").write_bytes(b"foreign checkpoint")
                with self.assertRaises(FileExistsError):
                    migrate_arm7(journal, ckpt, blocked / "journal.pkl", blocked / "learner.pt",
                                 blocked / "manifest.json", control_side=side)
                self.assertFalse((blocked / "journal.pkl").exists())
                self.assertEqual(journal.read_bytes(), source_data)
                self.assertEqual(ckpt.read_bytes(), source_ckpt)
                # A true joint-action source is incompatible, even with a false mask sidecar.
                row["action_chunk"][0, 0] = .001
                journal.write_bytes(pickle.dumps(row))
                with self.assertRaisesRegex(ValueError, "nonzero joint"):
                    migrate_arm7(journal, ckpt, p / "invalid" / "journal.pkl", p / "invalid" / "learner.pt",
                                 p / "invalid" / "manifest.json", control_side=side)
                self.assertFalse((p / "invalid").exists())


if __name__ == "__main__":
    unittest.main()

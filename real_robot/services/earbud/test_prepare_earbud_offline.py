"""Regression checks for safe snapshots and episode-level failure selection."""
from contextlib import redirect_stdout
import io
import pickle
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import pathlib as _pathlib
import sys as _sys
_SERVICES_DIR = _pathlib.Path(__file__).resolve().parents[1]  # shared PARTS services
if str(_SERVICES_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SERVICES_DIR))

from prepare_earbud_offline import (read_journal_prefix, validate_prefix,
                                    verify_selection)
from parts_offline_buffer import cmd_build


def transition(*, success=0, done=True, stage="rl0", step_id=0):
    action_dim = 14 if stage == "rl0" else 7
    row = dict(z_rl=np.zeros(2048, np.float32), next_z_rl=np.zeros(2048, np.float32),
               proprio=np.zeros(14, np.float32), next_proprio=np.zeros(14, np.float32),
               ref_chunk=np.full((25, action_dim), .2, np.float32),
               next_ref_chunk=np.full((25, action_dim), .3, np.float32),
               action_chunk=np.zeros((25, action_dim), np.float32),
               rewards=np.zeros(25, np.float32), done=np.asarray(done),
               success=np.asarray(success), episode_id=np.asarray(9),
               step_id=np.asarray(step_id), valid_steps=25,
               collection_phase="online_rl", source=np.asarray(1))
    if done:
        row["rewards"][-1] = success
    if stage != "rl0":
        row["action_mask"] = [1.] * 6 + [0.]
    return row


def pack(*rows):
    return b"".join(pickle.dumps(row) for row in rows)


class SnapshotValidationTests(unittest.TestCase):
    def test_complete_prefix_keeps_repeated_episode_ids_and_excludes_unfinished(self):
        complete = pack(transition(success=1), transition(success=0))
        pending = pack(transition(done=False))
        prefix, episodes, report = validate_prefix(complete + pending, "rl0")
        self.assertEqual(prefix, complete)
        self.assertEqual(len(episodes), 2)
        self.assertEqual(report["trailing_nonterminal_rows"], 1)
        self.assertEqual(report["trailing_bytes_excluded"], len(pending))
        self.assertEqual([int(ep[0]["episode_id"]) for ep in episodes], [9, 9])

    def test_truncated_pickle_is_rejected_not_treated_as_unfinished_episode(self):
        data = pack(transition(), transition(done=False))
        with self.assertRaisesRegex(ValueError, "truncated or invalid pickle"):
            validate_prefix(data[:-7], "rl0")

    def test_invalid_unfinished_row_is_also_rejected(self):
        bad = transition(done=False)
        bad["proprio"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid proprio"):
            validate_prefix(pack(transition(), bad), "rl0")

    def test_joint_mask_rejects_nonzero_gripper_but_preserves_sft_reference(self):
        row = transition(stage="rl1", success=1)
        _, episodes, _ = validate_prefix(pack(row), "rl1")
        np.testing.assert_array_equal(episodes[0][0]["ref_chunk"][:, 6], .2)
        row["action_chunk"][0, 6] = .1
        with self.assertRaisesRegex(ValueError, "inactive actions"):
            validate_prefix(pack(row), "rl1")

    def test_rl0_keeps_both_gripper_residuals(self):
        row = transition()
        row["action_chunk"][:, [6, 13]] = .5
        _, episodes, _ = validate_prefix(pack(row), "rl0")
        np.testing.assert_array_equal(episodes[0][0]["action_chunk"][:, [6, 13]], .5)

    def test_prefix_read_is_byte_exact_and_does_not_change_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.pkl"
            data = pack(transition(), transition(done=False))
            path.write_bytes(data)
            captured, report = read_journal_prefix(path)
            self.assertEqual(captured, data)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(report["captured_bytes"], len(data))

    def test_episode_reweight_keeps_single_window_failures_and_all_successes_once(self):
        # All original episode IDs intentionally collide; terminal boundaries are
        # the true identities. A two-row success also checks per-episode sampling.
        rows = [transition(success=1, done=False), transition(success=1, step_id=1),
                transition(success=1)] + [transition() for _ in range(10)]
        data = pack(*rows)
        _, episodes, _ = validate_prefix(data, "rl0")
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "source.pkl", Path(tmp) / "out" / "replay.pkl"
            source.write_bytes(data)
            args = SimpleNamespace(src=source, dst=output, seed=0, min_failure_len=1,
                                   dup_success=1, n_failures=None, failure_frac=.2,
                                   success_frac=.8, dry_run=False, tag=None)
            with redirect_stdout(io.StringIO()):
                cmd_build(args)
            report = verify_selection(episodes, output, 0)
            self.assertEqual(report["success_episodes"], 2)
            self.assertEqual(report["failure_episodes"], 2)
            self.assertEqual(report["output_rows"], 5)
            self.assertEqual(source.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()

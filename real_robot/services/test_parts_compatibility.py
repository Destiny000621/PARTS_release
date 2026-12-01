"""PARTS naming must preserve legacy imports, module state, and CLI identities."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


class PARTSCompatibilityTests(unittest.TestCase):
    def test_aliases_share_globals_and_keep_artifact_defaults(self):
        for suffix in ("side_contract", "offline_buffer", "rl_service"):
            with self.subTest(module=suffix):
                old = importlib.import_module(f"subrl_{suffix}")
                new = importlib.import_module(f"parts_{suffix}")
                self.assertIs(old, new)

        legacy = importlib.import_module("subrl_rl_service")
        canonical = importlib.import_module("parts_rl_service")
        self.assertIs(legacy.SubRLLearner, canonical.PARTSLearner)
        child = Mock()
        child.poll.return_value = None
        with patch.object(legacy, "_REPLAY_PROC", child):
            canonical._kill_replay_child()
        child.terminate.assert_called_once_with()

        # The old import's patched global must intercept the canonical entry
        # point before any learner, network service, or disk write is started.
        with (
            patch.object(legacy, "_run_service") as run,
            patch.object(legacy, "ThreadingHTTPServer"),
            patch.object(sys, "argv", ["parts_rl_service.py", "--device", "cpu"]),
        ):
            canonical.main()
        args = run.call_args.args[0]
        self.assertEqual(args.snapshot_dir,
                         str(Path(canonical.__file__).resolve().parents[2] / "checkpoints"))
        self.assertEqual(args.replay_journal,
                         str(Path.home() / "subrl_runs" / "replay_journal.pkl"))
        self.assertEqual(args.wandb_project, "subrl-yam-grasp")


if __name__ == "__main__":
    unittest.main()

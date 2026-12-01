"""The PARTS service keeps its documented CLI defaults and cleans up its replay child."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


class PARTSServiceDefaultsTests(unittest.TestCase):
    def test_cli_defaults_and_replay_child_cleanup(self):
        service = importlib.import_module("parts_rl_service")
        child = Mock()
        child.poll.return_value = None
        with patch.object(service, "_REPLAY_PROC", child):
            service._kill_replay_child()
        child.terminate.assert_called_once_with()

        # The entry point is intercepted before any learner, network service,
        # or disk write is started.
        with (
            patch.object(service, "_run_service") as run,
            patch.object(service, "ThreadingHTTPServer"),
            patch.object(sys, "argv", ["parts_rl_service.py", "--device", "cpu"]),
        ):
            service.main()
        args = run.call_args.args[0]
        self.assertEqual(args.snapshot_dir,
                         str(Path(service.__file__).resolve().parents[2] / "checkpoints"))
        self.assertEqual(args.replay_journal,
                         str(Path.home() / "subrl_runs" / "replay_journal.pkl"))
        self.assertEqual(args.wandb_project, "subrl-yam-grasp")


if __name__ == "__main__":
    unittest.main()

"""Duplicate launches must fail before creating training or tracking state."""
import contextlib
import errno
import io
import sys
import types
import unittest
from unittest.mock import Mock, patch

import parts_rl_service as service


class ActorPortStartupTests(unittest.TestCase):
    def test_occupied_actor_port_aborts_before_initialization(self):
        wandb = types.SimpleNamespace(init=Mock())
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["parts_rl_service.py", "--device", "cpu",
                                      "--port", "43210", "--run-name", "duplicate"]),
            patch.dict(sys.modules, {"wandb": wandb}),
            patch.object(service, "ThreadingHTTPServer",
                         side_effect=OSError(errno.EADDRINUSE, "Address already in use")) as bind,
            patch.object(service, "PARTSLearner") as learner,
            patch.object(service, "ensure_replay_contract") as contract,
            patch.object(service.pathlib.Path, "mkdir") as mkdir,
            patch.object(service.threading, "Thread") as thread,
            patch("subprocess.Popen") as spawn,
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit) as raised:
                service.main()
            self.assertEqual(raised.exception.code, 2)
            bind.assert_called_once_with(("127.0.0.1", 43210), service.BaseHTTPRequestHandler)
            for operation in (learner, contract, mkdir, thread, spawn, wandb.init):
                operation.assert_not_called()
        self.assertIn("Cannot reserve actor endpoint 127.0.0.1:43210", stderr.getvalue())
        self.assertIn("before learner, W&B, or replay initialization", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

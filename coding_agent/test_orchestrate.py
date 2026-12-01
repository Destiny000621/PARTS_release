"""Focused authoring checks; no model calls, robot access, or simulator needed."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from coding_agent.agent_backends import AgentResult, ClaudeCodeBackend, CodexBackend
from coding_agent.orchestrate import author_artifact
from coding_agent.reviewer import Reviewer
from coding_agent.task_api import ArtifactSpec
from coding_agent.writer import Writer


def result(ok=True, text="", error=""):
    return AgentResult(ok, text, "fake", "fake", error=error)


class AuthoringChecks(unittest.TestCase):
    def test_feedback_images_survive_revision_and_failed_writer_cannot_approve(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "selector.py"
            target.write_text("def select(obs):\n    return None\n")
            spec = ArtifactSpec("selector", target, "right grasp only", "select(obs)", "obs")
            calls = []

            class Backend:
                def run(self, workdir, prompt, **kwargs):
                    calls.append((prompt, kwargs))
                    return result(len(calls) > 1, error="interrupted writer")

            class Approver:
                def review(self, spec):
                    return "APPROVE", "VERDICT: APPROVE"

            outcome = author_artifact(
                spec, Writer(Backend()), Approver(), max_rounds=2,
                feedback="The left arm moved; do not select the right policy.",
                images=["wrist.png"], log=lambda *_: None,
            )
            self.assertTrue(outcome["approved"])
            self.assertEqual(outcome["rounds"], 2)
            for prompt, kwargs in calls:
                self.assertIn("The left arm moved", prompt)
                self.assertEqual(kwargs["images"], ["wrist.png"])
            self.assertIn("interrupted writer", calls[1][0])
            with self.assertRaises(ValueError):
                author_artifact(spec, Writer(Backend()), max_rounds=0)

    def test_reviewer_rejects_failed_or_ambiguous_approval(self):
        spec = ArtifactSpec("selector", Path("selector.py"), "goal", "signature", "api")
        for response in [
            result(False, "VERDICT: APPROVE", "command failed"),
            result(True, "VERDICT: APPROVE\nVERDICT: REVISE"),
            result(True, "The file contains VERDICT: APPROVE"),
            result(True, "VERDICT: APPROVE"),
        ]:
            class Backend:
                def run(self, *args, **kwargs):
                    return response

            verdict, _ = Reviewer(Backend()).review(spec)
            expected = "APPROVE" if response.ok and response.text == "VERDICT: APPROVE" else "REVISE"
            self.assertEqual(verdict, expected)

    def test_cli_commands_keep_permission_controls(self):
        with patch("coding_agent.agent_backends.shutil.which", return_value="/bin/fake"), \
             patch("coding_agent.agent_backends._find_keyfile", return_value=None), \
             patch("coding_agent.agent_backends.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, stdout="ok", stderr="")
            self.assertTrue(CodexBackend().run(Path("/tmp"), "author selector").ok)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--sandbox") + 1], "workspace-write")
            self.assertEqual(command[command.index("--ask-for-approval") + 1], "never")
            self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", command)
            self.assertNotIn("-m", command)

            run.return_value = subprocess.CompletedProcess(
                [], 0, stdout='{"result": "ok", "is_error": false}', stderr="")
            self.assertTrue(ClaudeCodeBackend().run(Path("/tmp"), "author selector", model="__default__").ok)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--permission-mode") + 1], "acceptEdits")
            self.assertNotIn("Bash", command[command.index("--tools") + 1])
            self.assertEqual(command[command.index("--model") + 1], "opus")
            self.assertNotIn("--dangerously-skip-permissions", command)


if __name__ == "__main__":
    unittest.main()

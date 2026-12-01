"""Reviewer agent (OPTIONAL) — vets an authored artifact before execution.

Off by default (writer-only). Enable when a lone writer underperforms.
"""

from __future__ import annotations

from .agent_backends import AgentBackend
from .task_api import ArtifactSpec

REVIEW_PROMPT = """You are the PARTS REVIEWER coding agent. Review the file `{file}` against the real-world subtask contract.
An APPROVE verdict covers this source review only; it does not validate robot behavior.

GOAL:
{goal}

REQUIRED CONTRACT:
{signature}

ALLOWED API (the code must use ONLY these):
{api_doc}

SAFETY (must not be violated):
{safety}

Read `{file}` and check: correctness vs the contract; uses ONLY the allowed API; no safety
violations; handles edge cases (object not found, timeouts, unbounded loops); signature matches.
Do NOT edit the file — only review.

End your reply with EXACTLY one of:
VERDICT: APPROVE
VERDICT: REVISE
If REVISE, follow it with a short numbered list of concrete required changes.
"""


class Reviewer:
    def __init__(self, backend: AgentBackend, model: str = "__default__"):
        self.backend = backend
        self.model = model

    def review(self, spec: ArtifactSpec, timeout_s: int = 600) -> tuple[str, str]:
        prompt = REVIEW_PROMPT.format(
            file=spec.target_file.name, goal=spec.goal, signature=spec.signature,
            api_doc=spec.api_doc, safety=spec.safety_rules,
        )
        res = self.backend.run(spec.target_file.parent, prompt, model=self.model, timeout_s=timeout_s)
        text = res.text or res.error
        # A failed command or ambiguous verdict cannot approve an artifact.
        verdicts = [line.strip().upper() for line in text.splitlines()
                    if line.strip().upper().startswith("VERDICT:")]
        verdict = "APPROVE" if res.ok and verdicts == ["VERDICT: APPROVE"] else "REVISE"
        return verdict, text

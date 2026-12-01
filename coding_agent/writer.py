"""Writer agent — authors a code-as-policy artifact file via a coding-agent CLI."""

from __future__ import annotations

from .agent_backends import AgentBackend, AgentResult
from .task_api import ArtifactSpec

WRITER_PROMPT = """You are the PARTS WRITER coding agent. Author the file `{file}` for a real-world robot manipulation subtask.

GOAL:
{goal}

REQUIRED SIGNATURE / CONTRACT:
{signature}

AVAILABLE API — you may ONLY call these functions (already injected at runtime; `numpy` as `np` is available). Do NOT import or call anything outside this list:
{api_doc}

SAFETY (must hold):
{safety}
{refs}{feedback}

Write ONLY the file `{file}` (create or overwrite it) implementing the contract using the API.
Keep it focused, correct, and self-contained. Always bound any loop with a max-steps guard.
Do not create other files, do not run the robot, do not add prose outside the file.
"""


class Writer:
    def __init__(self, backend: AgentBackend, model: str = "__default__"):
        self.backend = backend
        self.model = model

    def author(self, spec: ArtifactSpec, feedback: str = "", timeout_s: int = 900,
               images: list[str] | None = None) -> AgentResult:
        refs = f"\nREFERENCE NOTES (boundary signatures / failure modes):\n{spec.reference_notes}\n" if spec.reference_notes else ""
        fb = f"\nHUMAN / REVIEWER FEEDBACK — address the supplied observations and corrections:\n{feedback}\n" if feedback else ""
        prompt = WRITER_PROMPT.format(
            file=spec.target_file.name, goal=spec.goal, signature=spec.signature,
            api_doc=spec.api_doc, safety=spec.safety_rules, refs=refs, feedback=fb,
        )
        spec.target_file.parent.mkdir(parents=True, exist_ok=True)
        return self.backend.run(spec.target_file.parent, prompt, model=self.model,
                                timeout_s=timeout_s, images=images)

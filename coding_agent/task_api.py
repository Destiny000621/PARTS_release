"""PARTS TaskAPI + ArtifactSpec — the real-world task authoring interface.

A task provides an API surface (primitives + docstrings) and verifiers; the
harness authors artifacts (reset/selector/verifiers) against it. The orchestration
layer only needs `combined_doc()` (for prompts) and the ArtifactSpecs; execution/
evaluation of authored artifacts is handled by the task's sandbox (separate layer).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Protocol


@dataclasses.dataclass
class ArtifactSpec:
    """One code-as-policy artifact the agents must author."""
    name: str                       # e.g. "reset_policy" | "selector" | "grasp_success_verifier"
    target_file: Path               # the file the writer edits (in a git-versioned artifacts dir)
    goal: str                       # NL description of what the artifact must do
    signature: str                  # required function signature + contract (text)
    api_doc: str                    # combined_doc() of the TaskAPI (primitives the code may call)
    safety_rules: str = (
        "Implement the task's agreed reward definition and authorized human corrections; "
        "do not silently redefine success. Preserve joint/collision/force limits, e-stop "
        "and raw robot interfaces. Use the provided API and bound control loops by the "
        "task's step/time budget. Missing evidence is unknown, not success."
    )
    reference_notes: str = ""       # optional: boundary signatures / failure modes from datasets


class TaskAPI(Protocol):
    def functions(self) -> dict[str, Callable]: ...   # name -> primitive injected into exec globals
    def combined_doc(self) -> str: ...                # docstrings = the ONLY API docs the agent sees
    def verifiers(self) -> "Verifiers": ...
    def tier(self) -> str: ...                        # task-defined observation/API access
    def artifact_specs(self) -> list[ArtifactSpec]: ...


@dataclasses.dataclass
class Verifiers:
    """Read-only task predicates over real robot observations.

    These predicates provide automatic evidence. The collection runtime owns
    human reward labels and their provenance; a predicate is not a human label.
    Callables take an observation and return bool.
    """
    start_ok: Callable | None = None
    success: Callable | None = None
    unrecoverable: Callable | None = None


def docs_from_functions(funcs: dict[str, Callable]) -> str:
    """Build the API documentation string from primitive docstrings (CaP-X style:
    docstrings ARE the only docs the agent sees)."""
    import inspect
    lines = []
    for name, fn in funcs.items():
        try:
            sig = str(inspect.signature(fn))
        except (ValueError, TypeError):
            sig = "(...)"
        doc = (inspect.getdoc(fn) or "").strip()
        lines.append(f"- {name}{sig}\n    {doc}")
    return "\n".join(lines)

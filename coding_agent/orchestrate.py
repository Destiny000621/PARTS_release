"""PARTS authoring orchestration — human evidence, writer, optional reviewer.

Default: single writer, no reviewer. Pass a reviewer
to enable the generator-critic loop only when a lone writer underperforms.
"""

from __future__ import annotations

import py_compile
from pathlib import Path

from .reviewer import Reviewer
from .task_api import ArtifactSpec
from .writer import Writer


def _py_syntax_ok(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "file not created"
    try:
        py_compile.compile(str(path), doraise=True)
        return True, ""
    except py_compile.PyCompileError as e:
        return False, str(e)[:300]


def author_artifact(spec: ArtifactSpec, writer: Writer, reviewer: Reviewer | None = None,
                    max_rounds: int = 3, log=print, *, feedback: str = "",
                    images: list[str] | None = None) -> dict:
    """Author `spec.target_file`. Returns a result dict with approval + transcript.

    writer-only mode (reviewer=None): one writer pass, gated by a syntax check.
    writer+reviewer mode: loop writer->reviewer until APPROVE+syntax-ok or max_rounds.

    ``feedback`` contains human observations/corrections from prior attempts;
    ``images`` points to recorded camera evidence. Both remain available on each
    revision. ``approved`` describes authoring checks only, never permission or
    validation to execute code on hardware.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    transcript: list[dict] = []
    human_feedback = feedback
    for rnd in range(1, max_rounds + 1):
        wres = writer.author(spec, feedback=feedback, images=images)
        syn_ok, syn_err = _py_syntax_ok(spec.target_file)
        transcript.append({"round": rnd, "role": "writer", "ok": wres.ok,
                           "syntax_ok": syn_ok, "syntax_err": syn_err,
                           "cost_usd": wres.cost_usd, "backend": wres.backend})
        log(f"[author:{spec.name}] round {rnd} writer={wres.backend} ok={wres.ok} syntax_ok={syn_ok}"
            + (f" syntax_err={syn_err}" if not syn_ok else ""))

        if reviewer is None:                       # writer-only
            return {"name": spec.name, "approved": bool(syn_ok and wres.ok), "reviewed": False,
                    "rounds": rnd, "path": str(spec.target_file), "transcript": transcript}

        verdict, comments = reviewer.review(spec)
        transcript.append({"round": rnd, "role": "reviewer", "verdict": verdict, "comments": comments[:500]})
        log(f"[author:{spec.name}] round {rnd} reviewer verdict={verdict}")
        if verdict == "APPROVE" and syn_ok and wres.ok:
            return {"name": spec.name, "approved": True, "reviewed": True,
                    "rounds": rnd, "path": str(spec.target_file), "transcript": transcript}
        feedback = (human_feedback + "\n\n" if human_feedback else "") + comments
        if not wres.ok:
            feedback += f"\nThe writer backend failed: {wres.error}"
        if not syn_ok:
            feedback += f"\nAlso fix this syntax error: {syn_err}"

    return {"name": spec.name, "approved": False, "reviewed": reviewer is not None,
            "rounds": max_rounds, "path": str(spec.target_file), "transcript": transcript}

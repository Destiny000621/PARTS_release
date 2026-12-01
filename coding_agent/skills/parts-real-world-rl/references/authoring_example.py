"""Prepare factory-compatible PARTS authoring inputs for a new real robot task.

This is an authoring scaffold, not a working visual detector or robot controller.
Run with a task brief and a NEW output directory. Without --author it writes only
primitives.py and artifact_specs.json; no model/API/hardware calls occur.

Example from the repository root:
    python coding_agent/skills/parts-real-world-rl/references/authoring_example.py \
      --brief /tmp/bottle_insert_brief.md --output /tmp/parts_bottle_insert \
      --side right --camera right_wrist_camera

Add --author only when agent CLI authoring is wanted. The generated classes are
loaded by make_selector(class_name="TaskSelector", ...) and
make_verifiers(class_name="TaskVerifiers", ...) after authoring. The task runtime
must supply the documented _parts_evidence cache before robot integration.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from coding_agent.task_api import ArtifactSpec


PRIMITIVE_SOURCE = '''"""Task-owned cached evidence adapter; replace its producer for the new task.

The runtime/detector adapter supplies:
  obs["_parts_attempt_id"]: current proposed/active attempt epoch;
  obs["_parts_now_mono"]: monotonic observation time in seconds;
  obs["_parts_evidence"][side]: dict with
    epoch, source_time (same clock), camera, owner, target_id,
    entry_ok (True/False/None), outcome_success (True/False/None),
    reason and any physical/timing evidence required by the task brief.
Images and causal predicates are supplied by a task-specific reviewed producer.
Unknown input stays None. This adapter performs no detector or robot calls.
"""
import math
import numpy as np


def primitives_dict(table_z=0.0, vial_visible_fn=None, detect_vial_fn=None,
                    release_check_fn=None, held_check_fn=None,
                    confirm_detect_fn=None, insert_check_fn=None,
                    stand_check_fn=None, side="right"):
    if side not in ("left", "right"):
        raise ValueError("expected a physical arm")

    def task_evidence(obs):
        """Return current-attempt cached evidence or None; no sensor inference.

        Epoch/physical-owner mismatch and future/nonfinite frame time are unknown.
        The caller applies its task-calibrated maximum source-frame age, camera,
        object identity, causal event order, and any temporal success condition.
        Duplicate source times are the same evidence, not independent votes.
        """
        try:
            result = dict(obs["_parts_evidence"][side])
            now = float(obs["_parts_now_mono"])
            source = float(result["source_time"])
            if not math.isfinite(now) or not math.isfinite(source) or source > now:
                return None
            if result["epoch"] != obs["_parts_attempt_id"] or result["owner"] != side:
                return None
            for key in ("entry_ok", "outcome_success"):
                if result.get(key) is not None and type(result[key]) is not bool:
                    return None
            result["age_s"] = now - source
            return result
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    return {"np": np, "SIDE": side, "task_evidence": task_evidence}
'''

API_DOC = """Injected primitives:
- task_evidence(obs): return cached current-attempt evidence or None. No I/O.
  Source time and _parts_now_mono use the same monotonic clock. Result keys:
  epoch, source_time, age_s, camera, owner, target_id, entry_ok, outcome_success,
  reason, plus task-specific physical/temporal fields documented in the brief.
  entry_ok/outcome_success are True, False or None. An absent result means unknown.
  The adapter rejects wrong owner/epoch and nonfinite/future times. You must
  check camera/target, maximum age and physical/temporal conditions from the brief.
  Repeated source_time values are a single observation.
- np: NumPy for bounded numerical operations.
- SIDE: configured physical side, matching the class constructor's side.
There are no injected motion primitives; selector/verifier cannot command motion.
"""


def build_specs(output: Path, brief: str, *, side: str, camera: str) -> list[ArtifactSpec]:
    """Concrete reusable specs; the task brief supplies physical criteria/limits."""
    if side not in ("left", "right") or not camera:
        raise ValueError("side and primary camera must be explicit")
    shared = dict(
        api_doc=API_DOC,
        safety_rules=(
            "Use only injected task_evidence and np; do not import I/O or robot APIs. "
            "Do not execute motion, edit unrelated files, invent missing observations, "
            "or replace the task's agreed success definition. Loops must be bounded. "
            "Missing/invalid/stale evidence produces unknown, never automatic success."
        ),
        reference_notes=(f"Physical owner: {side}; primary camera: {camera}.\n"
                         f"Task brief and human evidence:\n{brief}"),
    )
    return [
        ArtifactSpec(
            name="task_selector", target_file=output / "selector.py",
            goal=("Author TaskSelector for the task brief's physical bottleneck. "
                  "Propose entry only in mode 'vla', with fresh matching-camera/object "
                  "evidence entry_ok=True, correct owner and all brief preconditions. "
                  "Keep bounded temporal state and clear it in reset_entry(). "
                  "Do not use cached repetition as evidence or transfer ownership. "
                  "Do not implement an exit unless the task brief explicitly assigns it."),
            signature=(
                "class TaskSelector:\n"
                "    def __init__(self, side='right', max_age_s=None, "
                "primary_camera=None): ...\n"
                "    def select(self, obs: dict, mode: str) -> str | None: ...\n"
                "    def reset_entry(self) -> None: ...\n"
                "Reject absent/invalid max_age_s or primary_camera at construction. "
                "Return 'rl' for admission; otherwise None, except an explicitly "
                "assigned exit may return 'vla'. Expose a readable reason."
            ), **shared,
        ),
        ArtifactSpec(
            name="task_verifiers", target_file=output / "verifiers.py",
            goal=("Author TaskVerifiers for the agreed physical success condition. "
                  "Use current-attempt, correct-owner/camera/object evidence and causal "
                  "event order. Any required persistence uses distinct source-frame "
                  "times, with unknown/negative interruption as specified in the brief. "
                  "Report candidate evidence separately in human_reward_only mode, "
                  "leaving success=False so only the runtime's human label sets reward. "
                  "Do not map a timeout, handoff or missing object to success. "
                  "Reserve unrecoverable=True for the brief's explicit physical cases."),
            signature=(
                "class TaskVerifiers:\n"
                "    def __init__(self, side='right', max_age_s=None, "
                "primary_camera=None, human_reward_only=True): ...\n"
                "    def evaluate(self, obs: dict) -> dict: ...\n"
                "    def _reset(self) -> None: ...\n"
                "Reject absent/invalid max_age_s or primary_camera at construction. "
                "Return start_ok, success, unrecoverable booleans and reason string; "
                "include candidate_success as True/False/None for shadow diagnostics. "
                "Clear attempt history in _reset() and when evidence epoch changes."
            ), **shared,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--feedback", default="")
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--author", action="store_true")
    parser.add_argument("--backend", choices=("codex", "claude_code"), default="codex")
    args = parser.parse_args()
    brief = args.brief.read_text().strip()
    if not brief:
        parser.error("the task brief must not be empty")
    for path in args.image:
        if not Path(path).is_file():
            parser.error(f"missing evidence image: {path}")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite an existing task.
    (output / "primitives.py").write_text(PRIMITIVE_SOURCE)
    specs = build_specs(output, brief, side=args.side, camera=args.camera)
    (output / "artifact_specs.json").write_text(json.dumps(
        [dataclasses.asdict(spec) for spec in specs], default=str, indent=2) + "\n")
    if args.author:
        from coding_agent.agent_backends import get_backend
        from coding_agent.orchestrate import author_artifact
        from coding_agent.writer import Writer
        writer = Writer(get_backend(args.backend))
        results = [author_artifact(spec, writer, feedback=args.feedback,
                                   images=args.image or None) for spec in specs]
        (output / "authoring_results.json").write_text(json.dumps(results, indent=2) + "\n")
        if not all(result["approved"] for result in results):
            raise SystemExit("Authoring checks did not pass; inspect authoring_results.json")
    print(f"Prepared {output}; no robot calls made. Detector/runtime integration remains task-specific.")


if __name__ == "__main__":
    main()

# PARTS coding agents

The authoring harness generates task-specific policy selectors, success
verifiers, and reset routines for **PARTS — Policy Adaptation with RL on
Targeted Subtasks**. Agents work from documented robot primitives and recorded
human feedback. Real robot execution belongs to the task runtime.

Start with the repository [agent skill](skills/parts-real-world-rl/SKILL.md) and
the complete [real-world RL runbook](../docs/parts_agent_runbook.md). They cover
new bottleneck tasks, camera/arm ownership, fresh success evidence, human reward
labels, replay contracts, training resets, and repeated full-task evaluation.

## Author an artifact

`task_api.py` defines `ArtifactSpec` and the optional `TaskAPI` protocol.
`writer.py`, `reviewer.py`, and `orchestrate.py` implement writer-first authoring
with optional review. `agent_backends.py` supports installed `codex` and
`claude_code` CLIs; authenticate using the chosen CLI's normal local setup.
Use the backend/model configured for the current environment rather than a
historical experiment's model name.

The [executable authoring example](skills/parts-real-world-rl/references/authoring_example.py)
prepares concrete selector/verifier specs and a factory-compatible primitive
adapter in a new directory. From the repository root:

```bash
python coding_agent/skills/parts-real-world-rl/references/authoring_example.py \
  --brief /absolute/path/to/task_brief.md \
  --output /absolute/path/to/new_task_artifacts \
  --side right --camera right_wrist_camera
```

Add `--author`, `--feedback 'observed problem'`, and repeatable
`--image /absolute/path/to/evidence.jpg` arguments when you want the coding CLI
to generate the classes. The preparation command alone performs no model or
robot calls. The new task still needs its actual detector/cache producer and
runtime/configuration integration described in the runbook.

For an existing `ArtifactSpec`:

```python
from coding_agent.agent_backends import get_backend
from coding_agent.orchestrate import author_artifact
from coding_agent.writer import Writer

result = author_artifact(
    spec, Writer(get_backend("codex")),
    feedback="Episode 12 was empty: close and lift occurred without an object.",
    images=["/absolute/path/to/episode12_before.jpg",
            "/absolute/path/to/episode12_after.jpg"],
)
```

The `feedback` and `images` arguments carry human corrections into the writer;
an optional `Reviewer` can inspect the generated artifact. The authoring loop
is bounded and preserves its transcript. `approved` means syntax and authoring
checks passed, including reviewer approval if enabled; it does not establish
perception accuracy, hardware readiness, or permission to execute a reset.

Historical examples in [`real_robot/tasks`](../real_robot/tasks) show task
specification structure. Current merged configurations, runtime behavior,
and user instructions take precedence over dated calibration notes.

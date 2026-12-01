# PARTS: agent runbook for real-world subtask adaptation

**Policy Adaptation with RL on Targeted Subtasks (PARTS)** keeps a frozen
vision-language-action policy responsible for the complete task and learns
bounded residual corrections at identified bottlenecks. Agents use recorded
robot evidence and human feedback to produce selectors, verifiers, reset
behavior, and training/evaluation configurations for new tasks.

The companion [agent skill](../coding_agent/skills/parts-real-world-rl/SKILL.md)
is the concise entry point. These examples use YAM through a sibling `limb`
checkout. The [Franka single-arm guide](franka_single_arm_pipeline.md) provides
the implemented avantbot counterpart, with 10-D EE actions, wrist-weighted
features, cable selector/verifier lifecycle and training/evaluation commands.
Another robot needs equivalent adapters and its own calibration. Existing
commands and artifacts are real-world integrations.
The [integration bundle](../integrations/README.md) describes the companion
checkouts; `limb/...` paths below refer to that checkout rather than this repo.

## 1. Map the system

| Component | Source | Responsibility |
|---|---|---|
| Task authoring | [`coding_agent`](../coding_agent/README.md), [`ArtifactSpec`](../coding_agent/task_api.py) | Give agents the primitive API, requested behavior, and feedback |
| Task artifacts | [`real_robot/artifacts`](../real_robot/artifacts) | Perception primitives, selector, verifier, optional reset |
| Runtime interface/loading | `limb/limb/agents/policy_learning/subtask/interfaces.py` and `vials_artifacts.py` | Actual signatures, injected primitives, constructor forwarding |
| Robot control | `limb/limb/agents/policy_learning/subtask`, merged `limb/configs` recipe | VLA/RL transitions, human events, actions, episode ownership |
| Actor/learner | [`parts_rl_service.py`](../real_robot/services/parts_rl_service.py) | Residual inference, TD3/BC updates, checkpoints |
| Replay | [`serve_replay.py`](../real_robot/services/serve_replay.py), `limb/limb/agents/policy_learning/subtask/rollout_collector.py` | Executed RL windows, terminal rewards, identity contracts |
| Evidence | Recording, episode metadata, service health, manifest | Link observed behavior to exact models/configuration |

Old `SubRL` run directories, `subrl_*` compatibility modules, and environment
variables can remain necessary to resume an experiment. Renaming the method
does not alter stored identities or make incompatible data interchangeable.

Current examples: [LEGO grasp](lego_grasp_pipeline.md),
[LEGO full-arm training](lego_arm7_pipeline.md), and
[earbud chain](earbud_chain_pipeline.md), plus
[Franka cable unplug→insert](franka_single_arm_pipeline.md). Read effective configs and current
code before reusing a dated command; their calibration is task-specific.

## 2. Fill the task brief

Save this brief with the task artifacts or experiment manifest. Use the user's
instructions and representative successes/failures. Record missing evidence;
a guessed threshold is not a calibration result.

```yaml
method: PARTS
task: <full task and frozen policy prompt>
bottleneck: <observable failure the residual should correct>
skill_id: <stable task/subtask identity>
ownership: <left, right, bimanual, or ordered stage and its physical arm>
entry: <physical state immediately before correction is useful>
success: <physical outcome and required persistence>
failure: <task-specific miss, release, wrong object, timeout, or other outcome>
reward_authority: <human first, automatic, or reviewed offline labels>
training_success_next: <reset to start or advance stage>
training_failure_next: <retry, reopen/reapproach, or explicit restaging>
evaluation_next: <VLA continuation, retry, or next eligible stage>
observations: <camera names, timestamps, state layout, frames, units>
camera_priority: <primary view and corroboration>
reference_policy: <checkpoint, prompt, preprocessing, embedding/token identity>
residual_contract: <action meaning, layout, mask, bounds, clipping, noise>
timing: <VLA/RL prediction sizes, execution horizons, motion/verdict budgets>
data: <replay/checkpoint/run/port identities and parent data>
operator_controls: <label, pause, stop, restage, restart behavior>
acceptance_evidence: <cases that must enter, reject, succeed, or fail>
```

Choose the smallest subtask addressing the weakness. Insufficient LEGO closure
motivated a gripper residual; transport was outside that grasp objective.
Insertion may require joint corrections and stage ordering. Neither choice is
universal. An RL2 label can mean left-arm grasping in LEGO or right-arm second
insertion in earbuds. Derive ownership from the brief, not the stage number.

Establish object-relative workspace, event timing, arm ownership, gripper units,
and camera visibility from recordings. Do not add rectangular pickup limits
merely because a different task had them.

## 3. Generate artifacts using the actual API

Create `real_robot/artifacts/<task>/primitives.py`, `selector.py`,
`verifiers.py`, and, when needed, `reset_policy.py`. Put observation parsing,
calibration, detector adapters, and timestamps in primitives. Document units,
missing-data behavior, source time, and whether calls block. Use asynchronous
detector/cache calls with freshness checks in the control loop.

The current protocols are:

```python
class TaskSelector:
    def __init__(self, side="right", **task_parameters): ...
    def select(self, obs: dict, mode: str) -> str | None: ...
    # Generic artifacts propose "rl", "vla", or None.
    # The runtime maps a proposal to its arm/stage skill.

class TaskVerifiers:
    def __init__(self, side="right", **task_parameters): ...
    def evaluate(self, obs: dict) -> dict:
        return {"start_ok": False, "success": False,
                "unrecoverable": False, "reason": "evidence_pending"}

class TaskReset:
    def __init__(self, seed=None, side="right", **task_parameters): ...
    def act(self, obs: dict) -> dict: ...  # One nonblocking control tick.
    def done(self, obs: dict) -> bool: ...
    def reset(self) -> None: ...
```

These signatures illustrate the protocol, not a complete task. Inspect the
caller for optional hooks such as `last_grasp_z`, `_reset()`, `reset_entry()`,
reset `failed`, and legacy `vial_*` result keys. Keep an adapter where a runtime
needs old names. Prefer explicit accepted constructor parameters in actual code.

The factory injects `np` and task primitives into class globals. A new
`primitives_dict` accepts the current keyword interface: `table_z`,
`vial_visible_fn`, `detect_vial_fn`, `release_check_fn`, `held_check_fn`,
`confirm_detect_fn`, `insert_check_fn`, `stand_check_fn`, and `side`. Optional
`initial_check_fn` and `heldfast_check_fn` are forwarded only when declared.
Inspect `_primitives()` before adding another detector adapter. Historical
method names do not restrict the target object to vials.

Instantiate through the real factories; a YAML syntax check misses constructor
constraints and keyword forwarding errors:

```python
from limb.agents.policy_learning.subtask.vials_artifacts import (
    make_selector, make_verifiers,
)

# Values and detector come from this task's brief and configuration.
selector = make_selector(
    artifacts_dir=str(ARTIFACT_DIR), class_name="TaskSelector",
    side="right", table_z=TABLE_Z, detector=detector,
    max_age_s=TASK_MAX_AGE_S, primary_camera=TASK_CAMERA,
)
verifiers = make_verifiers(
    artifacts_dir=str(ARTIFACT_DIR), class_name="TaskVerifiers",
    side="right", table_z=TABLE_Z, detector=detector,
    max_age_s=TASK_MAX_AGE_S, primary_camera=TASK_CAMERA,
    human_reward_only=True,
)
```

In YAML, use `_target_` with the same factory's qualified path and supply
`artifacts_dir`, `class_name`, `side`, and accepted parameters. The existing
LEGO dual runtime enforces LEGO-specific invariants; a new task may need a
small runtime adapter rather than pretending to be a LEGO skill.

The executable [authoring example](../coding_agent/skills/parts-real-world-rl/references/authoring_example.py)
builds concrete selector/verifier `ArtifactSpec` objects and includes a minimal
factory-compatible primitive adapter. It writes only to a new artifact
directory when explicitly invoked. Replace its cached-evidence input with a
documented task detector before robot integration. It deliberately has no
calibration constants, reset motion, training launch, or implicit reward fallback.

Use `author_artifact(spec, writer, feedback=..., images=[...])` to submit an
observed failure and its frames. Its `approved` result means syntax/authoring
checks and optional reviewer approval, not physical success or authorization
to run the robot. Preserve the transcript and validate through the runtime.

## 4. Separate entry from success evidence

**Entry:** require the physical start state and the correct controller owner.
For alternating arms, combine semantic eligibility with recent measured and
commanded motion. The current
`ArmMotionSelector` (`limb/limb/agents/policy_learning/subtask/arm_motion_selector.py`)
uses six-joint displacement and a short reference window at the current VLA
cursor. A full predicted chunk can contain both arms' future turns; persistent
tracking error is not motion. For ordered tasks, enable only the current
stage. Lock ownership through labeling and replay submission.

Distinguish the candidate from background objects. For table grasping, test
the object at the active gripper, not simply whether any container appears
in the image. Include low approaches and partial openings observed under the
base policy. Log rejected candidates with reasons: wrong phase, ambiguous
owner, stale frame, missing target, or failed physical precondition.

**Success:** define a causal sequence separating the outcome from a convincing
failure. Grasping may need a fresh close, object lifting with the selected
fingers, and retention. Insertion may need occupancy of the intended slot
after release/withdrawal and a before-state excluding an already occupied slot.
Invisibility alone proves neither insertion nor loss; represent occlusion as
unknown when the outcome cannot be seen.

Associate every cached result with camera, source frame, request/attempt epoch,
and timestamp. Arrival time does not prove the image was captured after the
event. Reject prior-attempt positives, duplicated timestamps, and old samples;
clear history at attempt boundaries. A one-second hold needs distinct supporting
frames spanning at least one second and continuity checks for drops or missing
evidence, not 30 reads of a cached result.

For visual-model prompts, state the observable question, camera viewpoint,
temporal order, and counterexamples. Request a compact structured result such
as `held: true|false|null`, `object`, and `reason`. The caller attaches frame
time and attempt identity; the model must not invent them. Review empty closes,
background objects, brief contact, wrong objects, and preoccupied slots.
Measure end-to-end latency on actual frames, including encoding and queueing,
against the physical entry window and verification deadline.

## 5. Incorporate human feedback and preserve rewards

Use human labels first for new/unreliable verifiers when requested. Record
automatic scores as separate shadow diagnostics. A timeout bounds motion as
specified; it is not automatically a negative human label. Unknown, unlabeled,
and invalid-observation attempts require explicit disposition.

Process each label once for its active attempt. Save source, index, skill/arm,
timestamps, terminal boundary, and later corrections. Current collection has
`stamp_terminal()` for the final executed RL action and `discard_episode()`
for an audit-only exclusion. A verdict detected one tick after the achieving
action must still label its terminal transition. Episode success flags may
mark all windows for BC while sparse reward remains at the terminal boundary;
these fields serve different purposes.

Use this feedback record:

```text
Recording / attempt / skill / arm:
Human observation and label:
Expected entry, exit, or reward:
Actual phase/reason and timestamps:
Source frames, state, reference and executed action evidence:
Fault location: perception / ownership / state machine / collector / learner
Correction and smallest regression case:
Result on the original case and an opposite-label case:
Remaining real-robot validation:
```

Review true successes, true failures, false positives, false negatives, and
missed entries, including another recording when available. Report the counts
and limits of this sample. Preserve original labels and an edit manifest for
corrections; explicitly reload/rebuild the affected replay copy if a live
server has old data. Deleting an episode does not undo its prior learner updates.

Show active skill, physical owner, per-skill attempt index, reward authority,
and last outcome in the terminal. Keep labeling distinct from pause/restage.
Repeated attempts should finish their prescribed transitions without an
unexplained blocking phase.

## 6. Define training and evaluation transitions

Write the loop before editing it. LEGO grasp is one example:

```text
Training: VLA approach → eligible arm's RL → human success → lower/release
          to table → reopen → fresh VLA approach
          RL → human failure → reopen → fresh VLA approach
Evaluation: VLA approach → eligible arm's RL → grasp-control end → VLA transport
            → later eligible approach → RL again
```

A physical reset needs a target frame, release criterion, incremental motion
bounds, completion condition, and finite failure behavior. Use the observed
pickup context for an in-place return. Verify that reset starts before queued
VLA transport can execute. A missed grasp usually needs no carry/place reset;
another task may require restaging after a failure.

Earbud stages have different dependencies and restaging rules. A handoff or
operator-supervised stage advance can occur without a success reward; report
it as such. Preserve explicit stop controls and follow the agreed recovery
path for unrecoverable physical states. A missing detector result does not
automatically mean the physical scene is unrecoverable.

## 7. Maintain replay and action contracts

| Contract | Reason |
|---|---|
| Skill and physical side/stage | Correct ownership, labeling and routing |
| Frozen checkpoint, preprocessing, token/visual feature | Equal embedding dimensions do not mean equivalent observations |
| Proprio/action layout and units | Seven coordinates can mean six joint angles plus openness, not Cartesian pose |
| Prediction length and execution horizon | Model tensor shape differs from replanning cadence |
| Mask, physical bounds, smoothing/clipping and noise location | Stored residual reconstructs the command actually executed |
| Reward source, terminal boundary and valid steps | No padded action or unobserved outcome becomes training evidence |
| Replay, checkpoint, parent snapshot, run and ports | Reproducible continuation and evaluation |

The collector stores `z_rl`, `proprio`, `ref_chunk`, `action_chunk`, `rewards`,
`done`, next features/reference, episode/step IDs, and applicable feature,
mask, and execution metadata. Follow its actual schema and replay
`.contract.json`. Store the executed normalized residual after runtime
transformations, not a new actor prediction reconstructed later. Keep physical
commands as audit evidence when possible.

Maintain independent replay/checkpoints for distinct ownership or features.
Reuse rollouts only when observations, reference policy, action meaning,
normalization, and rewards match. Copy and validate before migration; retain
actions and label provenance. Gripper-only data has zero joint residuals and
can seed full-arm learning, but contains no evidence of nonzero joint effects.
The [LEGO arm7 migration](lego_arm7_pipeline.md) is a specific
validated example, not a generic permission to change masks or features.

For reweighting, select whole failed episodes and retain whole successes.
Save source fingerprint, seed, IDs, and rounding rule. “Keep 20% of failures”
differs from “make failures 20% of output.” Preserve source buffers. Distinguish
rewarded-window sampling (`--pos-frac`) from episode reweighting and BC flags.
Inspect normalization across active channels when changing the action mask.

## 8. Launch, evaluate, and iterate

Use the general [training commands](training.md) and
[evaluation commands](evaluation.md) as launch templates for the task contract.

Prepare exact task scripts from the brief and final merged configs. Use
`real_robot/services/parts_rl_service.py --help` for accepted arguments. Online
scripts specify run, skill, replay, checkpoint, architecture, and applicable
side/feature/mask/execution identity. `--wait-for-new-data` can defer updates
on seed data until new rollouts arrive. Both episode and transition warmup
conditions must pass; repeated `24/25 episodes` is not a crash.

Read actor health and replay statistics before recording. Verify actual process
identity and port ownership; an occupied port does not authorize killing its
process. Allocate GPU memory for the concurrent VLA, perception, and learners.
Configuration/service checks issue no motion and cannot prove reset behavior.

Offline training uses a frozen replay copy, isolated ports/run/checkpoints,
and finite `--offline-updates`. Save intermediate candidates and compare them
on held-out physical trials. Loss or the highest update count alone does not
identify the best policy.

For evaluation, snapshot the intended saved checkpoint and record hash, update
count, architecture, and lineage. In-memory weights may be newer than the file;
save gracefully first if the authorized workflow needs the latest online
weights. Launch the same identity/architecture with
`--no-learner --no-with-replay --no-wandb`. Disable the recorder's collectors
and exploration too; service flags alone do not disable client-side noise.

Compare merged train/eval learned correction scale, entry width/height, camera
processing, prompt, reference cursor, and execution horizons. Count physical
grasp success using the training label criterion and full-task completion
separately. A rolling `success_rate_20` spans potentially changing policies;
it is not a frozen-checkpoint trial over the whole task.

Keep checks focused: actual constructors, the recorded failure and an opposite
case, and service identity when wiring changed. Then use the authorized short
supervised robot trial for entry, success, failure, reset/handoff and repeated
attempts as applicable. Respect the user's preference for minimal offline tests;
state what remains physically unobserved.

Deliver artifacts/configs, an evidence-linked change note, exact train/eval
commands, and migration/snapshot manifests. Reuse authorization for requested
service changes, trials, or publication; do not silently restart unrelated
experiments or publish unrelated local files. This runbook adds no authority
to operate hardware or message other people.

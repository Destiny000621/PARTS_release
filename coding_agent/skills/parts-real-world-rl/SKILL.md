---
name: parts-real-world-rl
description: Build and improve PARTS real-world residual RL pipelines for targeted robot subtasks, including policy selectors, success verifiers, human reward feedback, isolated replay, training resets, and full-task evaluation.
---

# PARTS real-world RL

PARTS means **Policy Adaptation with RL on Targeted Subtasks**. Use this skill
when adding a real robot task, diagnosing missed or incorrect subtask entries,
correcting rewards, or preparing training/evaluation for an existing task.

Read the relevant sections of the [agent runbook](../../../docs/parts_agent_runbook.md),
the canonical procedure for task briefs, artifact APIs, human feedback, replay
contracts, and launch workflows. For generating a new artifact, use the
[authoring example](references/authoring_example.py). This repository skill is
readable directly; a personal installation must retain access to these links.

## Establish the actual task

Use the current user request, merged runtime configurations, and recorded robot
evidence to define the bottleneck. Older task specifications contain historical
calibration and behavior; do not transfer their constants to a new task. Write
the runbook's task brief before implementing a new task. Resolve only missing
facts that materially affect behavior; continue independent work.

Identify the controlled arm or stage, physical start state, completion condition,
failure/retry behavior, observation frames and units, camera priority, residual
action channels, reference-policy identity, and reward authority. An RL stage
number does not identify an arm across different tasks.

## Generate task artifacts

Read the target robot's selector/verifier protocols and factory before writing
`real_robot/artifacts/<task>/primitives.py`, `selector.py`, `verifiers.py`, and a
reset policy when needed. Keep calibration and model queries inside the task's
documented primitive boundary. On YAM, the factory is named `vials_artifacts`
for compatibility and also loads LEGO and earbud code. Franka uses an avantbot
adapter with additional verifier lifecycle hooks; see the
[Franka guide](../../../docs/franka_single_arm_pipeline.md).

Specify semantic entry and physical ownership separately. A background object
must not veto a valid target merely because it shares the camera image. Use
timestamped evidence, current-cursor reference motion, and explicit ambiguity
handling; freeze ownership for the active attempt and reward/replay routing.

For success, require evidence of the requested physical outcome linked to this
attempt. A close command, lift command, handoff, missing detection, timeout, or
cached positive is not by itself proof. Enforce source-frame freshness and
causal event order. For a stable hold, measure elapsed source-frame time using
distinct observations; repeated reads of one result cannot accumulate hold
time. Treat unknown separately from a negative verdict.

The `coding_agent` harness generates and revises `ArtifactSpec` code using
explicit human feedback and image references. Its `approved` field means the
authoring checks passed; it is not approval to operate a robot.

## Incorporate human feedback

Start unreliable reward models with human labels when this matches the task
request. Log automatic verdicts separately until validated. Bind each label
press to one active attempt and finish it once. Show attempt index, skill,
arm/stage, camera, outcome, and reward source in the terminal.

For a disagreement, extract the attempt's images, robot state, reference and
executed actions, selector/verifier timing, and human label. Check false positives,
false negatives, missed entries, and wrong ownership independently. Make the
smallest supported correction and retain the evidence as a regression example.
Never silently relabel replay to improve an aggregate success rate.

## Preserve learning and execution contracts

Keep distinct skills, arms, visual features, and action spaces in corresponding
replay/checkpoint identities. Verify the full contract before copying replay or
loading an actor; matching tensor shapes are insufficient. Preserve source data,
labels, executed residuals, terminal boundaries, and lineage in a documented
migration. Old zero-residual channels provide no evidence of the effects of
new nonzero corrections.

Record prediction length separately from execution horizon. Match frozen-policy
inputs, selector gates, action scaling/clipping/smoothing, and acquisition
behavior when comparing training with evaluation. Use task-specific values;
LEGO's H50/E25 is not a universal configuration.

Training resets and full-task continuation are different transitions. Follow
the task brief: LEGO grasp training returns a held object to the table;
sorting evaluation gives transport back to the VLA. Keep rewards distinct
from a control handoff or stage progression.

## Verify and deliver

Use the smallest checks covering the change: actual merged constructors, a
representative trace including the observed failure, and service identity when
wiring changes. Physical reset behavior still needs the authorized supervised
robot run; report this limit accurately. Avoid broad offline reruns once the
relevant checks pass.

Reuse existing authorization and operator preferences. Preparing artifacts,
scripts, and read-only checks does not require a new approval. Starting a robot
trial, changing a running service, or publishing follows the user's authorized
scope; a generic task brief does not grant it. Do not send messages to others
without explicit authorization.

Deliver changed artifacts, evidence and checks, exact train/eval commands,
checkpoint/replay identities, and remaining physical validation. Use PARTS in
new prose and public entry points. Preserve supported legacy imports and
on-disk experiment names when needed to resume previous experiments.

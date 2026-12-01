# PARTS — Policy Adaptation with RL on Targeted Subtasks

PARTS targets the failure-prone segments of a real robot task while retaining a
frozen base VLA for the surrounding behavior. Coding agents turn a human-specified
bottleneck and recorded feedback into task-specific selectors, success verifiers
and recovery programs. Residual RL then learns bounded corrections in the chosen
action coordinates.

## Define the targeted subtask

A subtask contract specifies its physical arm or stage, entry conditions,
observable success, failure and unknown outcomes, motion budget, action units,
allowed residual coordinates, visual inputs, and training/evaluation end behavior.
“Grasp a LEGO” may mean lift and hold that object; it does not mean transporting
it into a bin. “Insert an earbud” needs evidence of seating in the correct slot;
proximity to the case does not suffice.

Only the policy selector chooses entry. A separate success verifier judges the
outcome. A control-stage ending can return to VLA without a success reward.
Human feedback defines and revises these semantics explicitly.

## Bounded residual control

Let the frozen VLA predict reference chunk \(\bar A\), and let the selected
residual actor produce \(U_\theta(z,p,\bar A)\in[-1,1]^{C\times d}\). The robot
loop composes the selected arm/stage's command:

\[
 a_t = \mathcal C\left(\bar a_t + B\odot M\odot u_t\right).
\]

\(M\) is the action mask, \(B\) contains physical per-coordinate bounds, and
\(\mathcal C\) denotes the configured command transformations, such as gripper
clipping and smoothing. The actor already returns normalized bounded outputs;
do not apply another tanh in the client. Gripper openness and joint radians have
different units. Seven actor channels do not imply seven active residual channels.

The selected arm can learn gripper-only, joint-only or all-seven corrections under
separate identities; other arms follow the configured base-policy behavior. The
visual feature definition belongs to the checkpoint. Same-sized pooled, weighted
wrist and learned RL-token features are not interchangeable.

Predicting C actions and executing E actions are distinct contracts. Preserve the
actual reference cursor at entry and record the executed residual after masking,
smoothing and command clipping. Training and evaluation must explicitly state any
execution-timing difference; changing it can alter which descent/closure actions
are reached even with identical VLA weights.

## Selectors generated from evidence

Use positive entry examples plus relevant counterexamples: wrong arm moving,
held object in transit, a background container, empty workspace and a target
already seated. Combine current executable base-policy motion with fresh visual
and task-state evidence. Spatial bounds require task/station justification;
geometry copied from another task is not a substitute for calibration.

Selectors should run as inexpensive predicates in the control loop. Asynchronous
perception results retain capture/arrival times and arm/camera identity. The agent
reviews missed entries and false entries against complete timelines, including
how long inference and selector hysteresis took relative to the entry opportunity.

## Verifiers and human feedback

Begin with the operator's labels when requested. An automated verifier can provide
a candidate endpoint and shadow verdict while the human remains reward authority.
Unknown observations, stale images and network failures do not become success.
Stable-hold evidence must cover elapsed time with fresh frames from the current
attempt; cached repeats cannot establish a hold.

The feedback record identifies episode/stage/arm, intended label, observation
interval and observed failure. Improve prompts or code against both corrected
examples and contrasting negatives. Measure false-positive and false-negative
rates, abstentions and request-to-verdict latency on distinct labeled attempts.
Promoting a verifier to reward authority is a deliberate task-policy change,
not an automatic consequence of code passing a syntax check.

## RL learning and replay

The reference learner is [parts_rl_service.py](../real_robot/services/parts_rl_service.py):
a reference-conditioned chunk actor, twin critics, target networks and TD3-style
updates with BC regularization. The inherited recipe supports cloning successful
executed residuals and pulling failed residuals toward zero, with separate weights.
BC normalization uses the active dimensions, so expanding an action mask changes
its effective per-coordinate scale unless weights are adjusted.

Each policy receives its own replay identity: physical side, feature semantics,
mask, dimensions and execution prefix. Terminal rewards and valid executed steps
are preserved when building overlapping windows. Do not count overlap as new
robot experience. Unlabeled, discarded or wrong-contract attempts must not be
quietly converted into training episodes.

Old gripper-only episodes contain real base-arm movement and zero joint residuals.
They can seed a new all-seven-action lineage, but do not teach the consequences
of nonzero joint corrections. The LEGO migration preserves gripper predictions,
zeros new joint outputs and irrelevant critic input weights, copies the source
replay and records hashes. New online exploration supplies the missing coverage.

## Training recovery and full-task evaluation

Training finalizes labels and may restage the targeted subtask. Recovery is
explicitly task-specific: current LEGO success lowers/releases the held LEGO back
to the table; failure reopens and retries. Earbud chains use their stage-specific
human recovery behavior. A generic “reset after every episode” would be incorrect.

Full-task evaluation uses fixed checkpoints, deterministic clients, disabled
learners and disabled replay/episode-label writes. Selectors can reenter repeated
skills or advance ordered stages according to the task contract. Ended motion,
automatic verified success and operator-observed full-task success are reported
separately. The physical operator retains stop/pause controls.

## Report evidence and limitations

Report real grasp/insertion success on fixed policies and stated scene conditions,
not a peak rolling training rate from changing policies. Track selected attempts,
missed selections, discarded/unknown outcomes, and task completion separately.
Show human labeling/restaging cost alongside active rollout time; do not describe
human-labeled experiments as zero-human training.

The repository contains implementation, reusable guides and reported results; it does not
establish a universal improvement over a base VLA or a validated result on a new
robot without task-specific evidence. Reported Franka FR3 cable results and
their evidence scope are documented on the [project website](https://destiny000621.github.io/PARTS/), with an
[implementation guide](franka_single_arm_pipeline.md).
[Runbook](parts_agent_runbook.md), [LEGO guide](lego_grasp_pipeline.md),
[earbud guide](earbud_chain_pipeline.md) and [migration notes](parts_migration.md).

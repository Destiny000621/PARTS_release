# PARTS real-robot services

PARTS is **Policy Adaptation with RL on Targeted Subtasks**. Its canonical actor
and learner entry point is `parts_rl_service.py`. This guide describes service
roles; task guides own the concrete camera, stage, feature and action contracts.

## Layout

| Folder | Contents |
|---|---|
| `real_robot/services/` | Shared by every task: actor/learner (`parts_rl_service.py`), replay (`serve_replay.py`), offline curation (`parts_offline_buffer.py`), the side/mask contract (`parts_side_contract.py`) and their tests |
| [`earbud/`](earbud) | Earbud stage launcher, offline preparation, insertion-joint migration, DINOv2 seating verifier, config checks and tests |
| [`lego/`](lego) | LEGO config checks (gripper-only, dual-arm, seven-action), seven-action migration, depth service for resets, tests |
| [`franka/`](franka) | SAM3 perception server and the CPU learner-wire smoke test for the Franka cable task |

Scripts in the task folders add the shared folder to `sys.path`, so run them by
path from the repository root, for example
`python real_robot/services/earbud/serve_earbud_stage.py --help`.

For reusable launch templates, start with [training commands](../../docs/training.md)
or [evaluation commands](../../docs/evaluation.md). They use explicit policy,
checkpoint and replay parameters rather than per-experiment shell scripts.

| Component | Purpose | Reference entry point |
|---|---|---|
| Frozen VLA | Base actions and RL visual features | companion `limb/openpi/scripts/serve_policy.py` |
| Perception | Asynchronous selector/verifier observations | companion `cap-x/capx/serving/launch_sam3_server.py` |
| PARTS actor + learner | Residual inference, TD3+BC updates, checkpoints | [`parts_rl_service.py`](parts_rl_service.py) |
| Replay | Persistent per-subtask transitions | [`serve_replay.py`](serve_replay.py), normally owned by the learner process |
| Robot loop | Motion selection, masked composition, labels, recovery | companion `limb` configs and agents |
| Offline curation | Select complete episodes into a new replay | [`parts_offline_buffer.py`](parts_offline_buffer.py) |

## Current task recipes

- [LEGO training/evaluation](../../docs/lego_grasp_pipeline.md): separate right/left actors and replay, human-label grasp training, repeated full-task inference.
- [LEGO seven-action training and evaluation](../../docs/lego_arm7_pipeline.md).
- [Earbud three-stage chain](../../docs/earbud_chain_pipeline.md): stage ownership, human training labels and operator-supervised full-task evaluation.
- [Replay curation and offline retraining](../../docs/offline_training.md).
- [Franka FR3 cable unplug→insert](../../docs/franka_single_arm_pipeline.md): single-arm avantbot adapter, 10-D EE reference, XYZ residual, training re-home and fixed-checkpoint evaluation.
- [New-task agent runbook](../../docs/parts_agent_runbook.md).

Run recipes from the repository version that produced the checkpoint. Check the
exact runtime identity before collection: task/side, action mask, units/bounds,
visual feature, observation dimensions, predicted chunk and executed prefix.
A listening port alone does not identify the intended policy or replay.

## Configure the station

The existing station keeps its checkout name for compatibility:

```bash
export PARTS_ROOT=/absolute/path/to/PARTS
export PARTS_PYTHON=/absolute/path/to/service-environment/bin/python
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" --help
```

On another station, change these two paths and install the companion dependencies
in [integrations](../../integrations/README.md). `PARTS_RLT_SRC` can override the
sibling `openpi-RLT/rlt_online_rl/src` storage implementation.

The VLA serving flags `SUBRL_RETURN_EMBED`, `SUBRL_LEGO_LEFT_EMBED` and
`SUBRL_RLTOKEN` remain exact companion interfaces. The correct feature depends on
the task: LEGO left-wrist80/head20 features and the earbud RL-token readout are
not interchangeable even when their tensor dimensions match. Use the task's
SFT model and feature flags; keep the VLA weights frozen while training residuals.

## Online actor and replay

For example, a **new gripper-only right-arm LEGO** learner uses the following
contract. This starts services only; the matching robot client/config is a separate
launch. Pick a distinct run name and available actor/replay pair for a new lineage.

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device cuda --port 9101 \
  --replay-url http://127.0.0.1:9102 \
  --control-side right --skill rl1_grasp_right --run-name parts_lego_right_v1 \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512 \
  --chunk-len 50 --execute-steps 25 --action-mask 0,0,0,0,0,0,1 \
  --utd 15 --batch-size 256 --fixed-std 0.05 \
  --bc-weight 0.5 --bc-fail-weight 0.5 --q-weight 0.15 --pos-frac 0.25 \
  --warmup-episodes 25 --warmup-min 100 --wandb-project parts-yam-lego-grasp
```

The service creates or checks the replay contract before serving. It reuses only
a replay with the expected journal/side/feature/execution identity, otherwise
starts an owned replay child. Ctrl-C saves a trained working checkpoint and stops
that owned child. A process using the actor port causes startup to abort; identify
its purpose before stopping or replacing it.

`--run-name` retains the historical `~/subrl_runs/<run-name>/replay_journal.pkl`
layout. Checkpoints default to `<repository>/checkpoints/<skill>/<run-name>_learner.pt`.
Explicit `--replay-journal` and `--ckpt` select an existing lineage. Use
`--wait-for-new-data` when resuming online from a seeded buffer to avoid a startup
update burst. Never change an action mask or feature identity in place to force
an incompatible checkpoint/replay to load.

New seven-action LEGO clients/collectors also send an explicit mask and use
`--require-action-mask` on their services. Legacy gripper-only clients omit that
field; turning on strict mask enforcement requires updating the client and
collector together. This is why the provided arm7 recipe is a separate overlay.

## Frozen evaluation

Use an explicit fixed checkpoint and its training architecture/identity:

```bash
export PARTS_EVAL_CKPT=/absolute/path/to/the/selected/learner.pt
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device cuda --port 9101 \
  --no-learner --no-with-replay --no-wandb \
  --control-side right --skill rl1_grasp_right --ckpt "$PARTS_EVAL_CKPT" \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512 \
  --chunk-len 50 --execute-steps 25 --action-mask 0,0,0,0,0,0,1
```

This example serves a gripper-only LEGO actor. For arm7 or earbuds, use their
recipes with the correct masks, readouts and dimensions. The robot evaluation
client must request deterministic inference and disable both collector destinations
and episode-label posts. The full-task handoff must not execute a training reset.
A handoff or timeout does not itself label success.

## Read-only checks

Use the checker corresponding to the config actually launched. For arm7:

```bash
$LIMB_ROOT/.venv/bin/python \
  "$PARTS_ROOT/real_robot/services/lego/check_lego_arm7_pipeline.py" \
  --mode evaluation --services \
  --right-ckpt /absolute/path/to/right/learner.pt \
  --left-ckpt /absolute/path/to/left/learner.pt
```

`check_lego_pipeline.py`, `check_lego_dual_pipeline.py` and
`check_earbud_pipeline.py` cover the other task recipes. Inspect `--help`; their
service-mode options differ. These checks do not command motion. Report actual
config/identity checks separately from physical reset and grasp/insertion results.

## Human feedback and data

Initially use human labels where requested. Keep `unknown`, failed grasp/insertion,
stage completion and confirmed success distinct. Record which source produced the
reward. Inspect false positives/negatives from the correct wrist/scene timeline
before changing a verifier. Perception runs asynchronously and must bind fresh
captures to the current attempt; repeated polling of one cached positive is not a
stable hold.

For offline training, copy the replay and select complete episodes. If retaining
all successes and 20% of failures, state that the 20% is sampled from the failure
population, record the random seed and preserve every selected episode's windows.
Do not infer independent samples or wall-clock rollout time from overlapping
window counts. The [runbook](../../docs/parts_agent_runbook.md) describes migration,
BC/action-mask scaling and subsequent online continuation.

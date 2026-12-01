# Training commands

These templates start a new PARTS learner or resume an existing one. They use
explicit paths and policy parameters, with no dependency on a dated run script.
For checkpoint-only inference, use [evaluation commands](evaluation.md).

Commands use Bash. Start the frozen VLA and the task's perception services using
the appropriate platform guide, then start one actor/learner per skill, check
their identities, and finally start the robot collector.

| Platform/task | Dependencies, frozen VLA and perception setup |
|---|---|
| YAM LEGO | [Integration installation](../integrations/README.md) and [LEGO pipeline](lego_grasp_pipeline.md) |
| YAM earbuds | [Earbud pipeline](earbud_chain_pipeline.md), including the matching RL-token readout |
| Franka cable | [Franka workstation guide](franka_single_arm_pipeline.md), including its external avantbot runtime |

## 1. Configure the environment and policy

Set these paths in every service terminal. Use an environment with the service
dependencies installed; the robot collector may use a separate environment.

```bash
export PARTS_ROOT=/absolute/path/to/PARTS
export PARTS_PYTHON=/absolute/path/to/service-environment/bin/python
export PARTS_RLT_SRC=/absolute/path/to/openpi-RLT/rlt_online_rl/src
export PARTS_DEVICE=cuda  # cpu is also supported
```

Choose the policy's actual contract. The following executable example is the
**right-arm, gripper-only LEGO policy**; adapt it using the table below for
another skill. A new task needs the contract defined in the
[agent runbook](parts_agent_runbook.md), not guessed dimensions or masks.

```bash
export PARTS_SKILL=rl1_grasp_right
export PARTS_RUN=parts_lego_right_v1
export PARTS_ACTOR_PORT=9101
export PARTS_REPLAY_PORT=9102

MODEL_ARGS=(
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512
  --chunk-len 50 --execute-steps 25
  --control-side right --action-mask 0,0,0,0,0,0,1
)

export PARTS_REPLAY="$HOME/subrl_runs/$PARTS_RUN/replay_journal.pkl"
export PARTS_CKPT="$PARTS_ROOT/checkpoints/$PARTS_SKILL/${PARTS_RUN}_learner.pt"
export PARTS_SNAPSHOTS="$PARTS_ROOT/checkpoints"
```

`MODEL_ARGS` is a Bash array; define it again in each terminal. All reference
profiles below use `--z-dim 2048 --hidden 512`. Blank identities mean the CLI
flag must be omitted for those legacy checkpoints, not filled with a new label.

## Policy contracts

| Policy / `--skill` | Actor / replay ports | Proprio / action / chunk dimensions | Additional model arguments |
|---|---|---|---|
| LEGO right: `rl1_grasp_right` | 9101 / 9102 | 7 / 7 / 50 | `--control-side right --execute-steps 25 --action-mask 0,0,0,0,0,0,1` |
| LEGO left: `rl2_grasp_left` | 9111 / 9112 | 7 / 7 / 50 | `--control-side left --execute-steps 25 --action-mask 0,0,0,0,0,0,1 --visual-feature lego_left_wrist80_head20_v1` |
| LEGO right, seven actions: `rl1_7_grasp_right` | 9211 / 9212 | 7 / 7 / 50 | `--control-side right --execute-steps 25 --action-mask 1,1,1,1,1,1,1 --require-action-mask` |
| LEGO left, seven actions: `rl2_7_grasp_left` | 9221 / 9222 | 7 / 7 / 50 | `--control-side left --execute-steps 25 --action-mask 1,1,1,1,1,1,1 --require-action-mask --visual-feature lego_left_wrist80_head20_v1` |
| Earbud case: `earbud_case_bimanual` | 9121 / 9122 | 14 / 14 / 25 | Omit side, feature, execution and mask flags; legacy all-channel actor |
| Earbud first insertion: `earbud_insert_right` | 9123 / 9124 | 14 / 7 / 25 | `--action-mask 1,1,1,1,1,1,0 --require-action-mask`; omit side, feature and execution flags |
| Earbud second insertion: `earbud_insert2_right` | 9125 / 9126 | 14 / 7 / 25 | Same insertion arguments; separate run, checkpoint and replay |
| Franka cable: `cable_insert_franka` | 9101 / 9102 | 10 / 10 / 50 | For the validated legacy lineage, omit side, feature, execution and mask flags |

These ports match the supplied task configs. LEGO and Franka reuse a port pair;
run them separately or change both service and robot-config endpoints. Preserve
the checkpoint's frozen VLA, camera preprocessing and feature readout as well
as these numerical dimensions. Never combine left/right or stage replay.

Physical residual bounds are applied by the robot loop. The Franka legacy actor
has ten output channels but its controller applies only ±1 cm XYZ corrections.
Earbud insertion keeps the VLA gripper commands. Earbud execution refreshes after
at most ten residual actions while retaining a C25 prediction and an unset
legacy `execute_steps` identity. See each task guide for the controller contract.

## 2. Start a new learner or resume a working run

For **new training**, choose an unused run name and unused checkpoint/replay
paths. The service initializes a fresh learner if that checkpoint does not
exist. For **resume**, first verify both existing files so a path typo cannot
silently start a fresh learner:

```bash
test -s "$PARTS_CKPT" && test -s "$PARTS_REPLAY" || {
  echo "Resume requires an existing checkpoint and replay journal" >&2
  exit 1
}
```

Keep the replay's `.contract.json` sidecar with its journal when present; masked
replay requires a compatible contract. To continue from an immutable snapshot
or an offline candidate, copy the selected checkpoint and corresponding replay
into new writable working paths first. Preserve source files and lineage.

Start this service in its own terminal. The example learner settings are the
gripper-only LEGO recipe; use the appropriate task settings for other policies.

```bash
mkdir -p "$(dirname "$PARTS_CKPT")" "$(dirname "$PARTS_REPLAY")"
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device "$PARTS_DEVICE" --port "$PARTS_ACTOR_PORT" \
  --replay-url "http://127.0.0.1:$PARTS_REPLAY_PORT" \
  --skill "$PARTS_SKILL" --run-name "$PARTS_RUN" \
  --ckpt "$PARTS_CKPT" --replay-journal "$PARTS_REPLAY" \
  --snapshot-dir "$PARTS_SNAPSHOTS" \
  "${MODEL_ARGS[@]}" \
  --utd 15 --batch-size 256 --fixed-std 0.05 \
  --bc-weight 0.5 --bc-fail-weight 0.5 --q-weight 0.15 --pos-frac 0.25 \
  --warmup-episodes 25 --warmup-min 100 --wait-for-new-data \
  --wandb-project parts-real-world
```

The service starts or verifies its replay child. `--wait-for-new-data` defers
updates on an existing replay until new transitions arrive. Both episode and
transition warmup thresholds must pass. `--ckpt` is the writable working path;
`--ckpt none` disables working-checkpoint saves and is not the online recipe.
Use `--no-wandb` instead of the project option if tracking is not required.

For LEGO seven-action training, use BC weights **3.5 / 3.5** as documented in
the [arm7 guide](lego_arm7_pipeline.md). The earbud case recipe uses a
**10-episode** warmup; its insertion stages use 25. Actor exploration and
collector-side exploration are separate; use the matching training overlay.

For compatible existing earbud stages, the stage launcher additionally manages
owned checkpoint/replay copies and stage metadata. Run once per stage in
separate terminals, with explicit compatible seeds for a new run:

```bash
export PARTS_STAGE=rl1  # rl0, rl1 or rl2
export PARTS_RUN="parts_earbud_${PARTS_STAGE}_v1"
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py" \
  --stage "$PARTS_STAGE" --mode train --device "$PARTS_DEVICE" \
  --run-name "${PARTS_RUN:?Set a distinct stage run name}" \
  --seed-checkpoint "${PARTS_SEED_CKPT:?Set the compatible stage checkpoint}" \
  --seed-replay "${PARTS_SEED_REPLAY:?Set its compatible replay}"
```

Choose either the generic service or the stage launcher for a given port.
Insertion seeds must already have the six-joint mask and compatible replay;
the [earbud guide](earbud_chain_pipeline.md) covers migration. After a run exists,
resume it with the same stage/run name, omitting seed arguments.

## 3. Check services, then collect robot rollouts

Read-only service checks from another terminal:

```bash
curl --fail "http://127.0.0.1:$PARTS_ACTOR_PORT/healthz"
curl --fail "http://127.0.0.1:$PARTS_REPLAY_PORT/stats"
```

Confirm loaded policy identity, architecture, update counter, replay path and
action/feature contract. Repeat for every active skill. Task checkers in the
[service guide](../real_robot/services/SERVICES.md) also inspect merged configs;
their station paths and expected run identities must match your installation.

The following commands start physical robot execution. For YAM, set
`LIMB_ROOT=/absolute/path/to/limb`, then choose **one** config stack:

```bash
# Dual-arm LEGO, gripper-only
TRAIN_CONFIGS=(
  configs/yam_subtask_rl_lego_grasp_auto.yaml
  configs/rl_collection_lego.yaml
  configs/yam_subtask_rl_lego_dual.yaml
  configs/lego_grasp_dual_train.yaml
)
# For seven-action LEGO, append this after the four entries above:
# TRAIN_CONFIGS+=(configs/lego_grasp_dual_arm7_train.yaml)

cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path "${TRAIN_CONFIGS[@]}"
```

For the earbud chain, use this stack instead, after all three stage backends are
running:

```bash
cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path \
  configs/yam_subtask_rl_earbud_chain3.yaml \
  configs/rl_collection_earbuds.yaml \
  configs/earbud_chain_train.yaml
```

For Franka, use its calibrated controller and installed avantbot environment:

```bash
cd "${FRANKA_AVANTBOT:?Set the validated avantbot checkout}"
pixi shell -e droid-openpi
python -m avantbot.collect --config policy/franka_subtask_rl_cable_insert
```

Follow the [Franka guide](franka_single_arm_pipeline.md) for controller startup
and external session files. Adapt artifact paths, cameras, calibration and
endpoints in all platform configs; shell variables do not rewrite their YAMLs.

Training collectors must route each attempt to its own replay and actor episode
endpoint. The reward source and recovery rule belong to the task: LEGO success
returns the object to the table; a miss reopens for another approach. Earbud and
cable tasks need their documented restaging. Human-label development profiles
are distinct from automatic reward profiles.

Stop the robot collector first, then Ctrl-C each learner to save its working
checkpoint and stop its owned replay child. Current checkpoints restore networks
and counters, but do not serialize optimizer state. Checkpoint files, replay,
recordings and metrics remain local.

## 4. Optional offline retraining

Use [replay curation and offline training](offline_training.md) to select all
success episodes plus a random fraction of failures into a new journal. Train
on isolated ports with finite `--offline-updates` and save intermediate
candidates. Evaluate fixed candidates using [evaluation commands](evaluation.md)
before choosing one for the next online run. Do not replace a live replay with
an offline sample in place.

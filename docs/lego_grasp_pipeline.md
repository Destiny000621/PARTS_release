# LEGO grasp training and full-task evaluation

PARTS uses `rl1_grasp_right` for right-arm grasps and `rl2_grasp_left` for
left-arm grasps. The selector combines the base policy's approaching/closing
motion with the appropriate wrist-camera evidence. Each arm has its own actor,
replay and reward identity. One recording can contain many attempts by both arms.

This guide describes the supplied **human-label development recipe**. Automatic
reward verification is a separate supported mode; validate it against operator
feedback before changing the reward authority for a new setup. The reported
LEGO experiment's automatic mode is described on the [project website](https://destiny000621.github.io/PARTS/).

## Contracts

| Field | Right / RL1 | Left / RL2 |
|---|---|---|
| Skill | `rl1_grasp_right` | `rl2_grasp_left` |
| Actor / replay ports | 9101 / 9102 | 9111 / 9112 |
| Primary camera | Right wrist | Left wrist |
| Visual state | Shared pi0.5 image embedding | `lego_left_wrist80_head20_v1` |
| Proprio / action dimensions | 7 / 7 | 7 / 7 |
| Gripper-only action mask | `0,0,0,0,0,0,1` | `0,0,0,0,0,0,1` |
| Predicted / executed RL actions | 50 / at most 25 | 50 / at most 25 |

Both use Z=2048 and hidden width 512. The selected gripper correction has bound
±0.50, with final openness clipped to [0,1]. Joint commands follow the frozen
VLA. Collection requests deterministic actor outputs and adds local normalized
gripper exploration with standard deviation 0.01. The learner's `--fixed-std`
is a separate setting. The [seven-action variant](lego_arm7_pipeline.md) enables
joint residuals in a separate lineage.

Training predicts 50 and executes 25 base-policy actions before refreshing.
The supplied full-task evaluation overlay executes all 50 base-policy actions,
matching the standalone SFT baseline, while RL still refreshes after at most 25.
Keep this timing distinction explicit when comparing runs.

## Station setup

Apply the [integration patches](../integrations/README.md), install companion
dependencies, and configure robot calibration and camera IDs. Set these paths
in each terminal to your installed checkouts and Python environments:

```bash
export PARTS_ROOT=/absolute/path/to/PARTS
export LIMB_ROOT=/absolute/path/to/limb
export CAPX_ROOT=/absolute/path/to/cap-x
export PARTS_PYTHON=/absolute/path/to/service-environment/bin/python
export LEGO_SFT=/absolute/path/to/pi05_yam_abc_sort_legos_18k
export LEGO_RIGHT_RUN=parts_lego_right_v1
export LEGO_LEFT_RUN=parts_lego_left_v1
```

The original checkout directory `SubRL-VLA` remains a valid `PARTS_ROOT`.
Adapt artifact, recording and checkpoint paths in the companion YAMLs too;
setting these shell variables alone does not rewrite their station defaults.

## Start the services

Run each service in a separate terminal. Start the frozen VLA:

```bash
cd "$LIMB_ROOT/openpi"
env -u SUBRL_RLTOKEN XLA_PYTHON_CLIENT_MEM_FRACTION=0.60 \
  SUBRL_RETURN_EMBED=1 SUBRL_LEGO_LEFT_EMBED=1 \
  uv run --no-sync python scripts/serve_policy.py --port=8111 policy:checkpoint \
  --policy.config=pi05_yam_abc_sort_legos --policy.dir="$LEGO_SFT"
```

The left-weighted feature must be advertised by the server; it does not replace
the shared feature used by RL1. Start perception:

```bash
cd "$CAPX_ROOT"
HF_HUB_DISABLE_XET=1 "$PARTS_PYTHON" capx/serving/launch_sam3_server.py --port 8114
```

Use the companion SAM3 server with `min_score` support. SAM3 supplies object/bin
geometry for selection; the human-label profile disables automatic held-object
reward labeling. Allocate GPU memory for the VLA, perception and both learners.

Start RIGHT:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device cuda --port 9101 --replay-url http://127.0.0.1:9102 \
  --control-side right --skill rl1_grasp_right --run-name "$LEGO_RIGHT_RUN" \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512 \
  --chunk-len 50 --execute-steps 25 --action-mask 0,0,0,0,0,0,1 \
  --utd 15 --batch-size 256 --fixed-std 0.05 \
  --bc-weight 0.5 --bc-fail-weight 0.5 --q-weight 0.15 --pos-frac 0.25 \
  --warmup-episodes 25 --warmup-min 100 --wandb-project parts-yam-lego-grasp
```

Start LEFT in another terminal:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device cuda --port 9111 --replay-url http://127.0.0.1:9112 \
  --control-side left --skill rl2_grasp_left --run-name "$LEGO_LEFT_RUN" \
  --visual-feature lego_left_wrist80_head20_v1 \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512 \
  --chunk-len 50 --execute-steps 25 --action-mask 0,0,0,0,0,0,1 \
  --utd 15 --batch-size 256 --fixed-std 0.05 \
  --bc-weight 0.5 --bc-fail-weight 0.5 --q-weight 0.15 --pos-frac 0.25 \
  --warmup-episodes 25 --warmup-min 100 --wandb-project parts-yam-lego-grasp
```

Each service owns or verifies its replay. Reusing a run name resumes its working
checkpoint and journal. For a copied compatible seed, pass explicit `--ckpt`
and `--replay-journal` paths, and add `--wait-for-new-data` to avoid updates until
new collection arrives. Keep the replay `.contract.json` with its journal.
Do not change masks, feature identities or physical sides to force a load.

## Collect online attempts

The checker is read-only; the subsequent `limb record` command operates hardware:

```bash
"$LIMB_ROOT/.venv/bin/python" "$PARTS_ROOT/real_robot/services/lego/check_lego_dual_pipeline.py" \
  --services training --right-run-name "$LEGO_RIGHT_RUN" --left-run-name "$LEGO_LEFT_RUN"
cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path \
  configs/yam_subtask_rl_lego_grasp_auto.yaml \
  configs/rl_collection_lego.yaml \
  configs/yam_subtask_rl_lego_dual.yaml \
  configs/lego_grasp_dual_train.yaml
```

During an active RL attempt, **L pedal = success; R pedal = failure**. Success
means the selected arm lifts and holds a LEGO clear of the table for at least
one second. Candidate completion or the 20-second motion limit stops motion
for the human label; waiting itself does not imply success.

```text
VLA approach → selected arm's RL grasp → label
  success → lower/release back to table → gripper fully open → fresh approach
  failure → gripper fully open → fresh approach
```

The failure path has no lowering/placement reset. The success reset must occur
before VLA transport to a container. Ownership remains fixed through labeling
and release. Both grippers use normalized openness 1 for fully open. Explicit
park/restart and physical-fault holds remain available. Inspect their reasons
rather than labeling an unresolved attempt as successful.

Each arm warms up independently at 25 episodes and 100 transitions. Before its
first learner update it serves zero residual. Read `/healthz` on the actor and
`/stats` on its replay to monitor growth; a rolling training success rate is not
fixed-checkpoint evaluation performance. Stop the recorder before stopping the
learners with Ctrl-C so they save their working checkpoints.

For a separate reset/routing smoke run, replace the final training overlay with
`configs/lego_grasp_dual_smoke.yaml`. It uses dummy actors and disables replay
writes but still moves the robot. It does not train or evaluate learned grasping.

## Evaluate the full sorting task

Choose compatible saved checkpoints and stop the training actors before reusing
their ports. Set `LEGO_RIGHT_CKPT` and `LEGO_LEFT_CKPT` to immutable snapshots.
In separate terminals:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device cuda --port 9101 --no-learner --no-with-replay --no-wandb \
  --control-side right --skill rl1_grasp_right --ckpt "${LEGO_RIGHT_CKPT:?Set a trained right checkpoint}" \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512 \
  --chunk-len 50 --execute-steps 25 --action-mask 0,0,0,0,0,0,1
```

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device cuda --port 9111 --no-learner --no-with-replay --no-wandb \
  --control-side left --skill rl2_grasp_left --ckpt "${LEGO_LEFT_CKPT:?Set a trained left checkpoint}" \
  --visual-feature lego_left_wrist80_head20_v1 \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512 \
  --chunk-len 50 --execute-steps 25 --action-mask 0,0,0,0,0,0,1
```

Then check and launch the full-task recorder:

```bash
"$LIMB_ROOT/.venv/bin/python" "$PARTS_ROOT/real_robot/services/lego/check_lego_dual_pipeline.py" --services evaluation
cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path \
  configs/yam_subtask_rl_lego_eval.yaml \
  configs/yam_subtask_rl_lego_dual.yaml \
  configs/lego_grasp_dual_eval.yaml
```

The evaluation client is deterministic and its collectors are disabled. VLA
approaches a LEGO; the appropriate residual assists its grasp; ending that
segment returns to VLA transport/sorting. RL1 and RL2 may reenter for later
pieces. No training reset or human reward wait interrupts the ten-piece task.
A geometric handoff or timeout is not a verified grasp success. Report per-arm
grasp success and complete sorting success separately.

For the standalone frozen SFT baseline:

```bash
cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path configs/collection_eval_SFT.yaml configs/lego_eval_sft.yaml
```

Keep checkpoints, replay, recordings and diagnostic output local. For curation
and fresh offline training, use the [offline guide](offline_training.md).

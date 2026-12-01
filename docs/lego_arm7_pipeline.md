# LEGO seven-action residuals

Use the [LEGO pipeline](lego_grasp_pipeline.md) for the frozen VLA, perception,
human labels, success reset and full-task continuation. This variant enables
all seven selected-arm channels: six joint-angle corrections and gripper
openness. It uses separate actors and replay from the gripper-only policies.

| Field | Right | Left |
|---|---|---|
| Skill | `rl1_7_grasp_right` | `rl2_7_grasp_left` |
| Actor / replay | 9211 / 9212 | 9221 / 9222 |
| Feature | Shared embedding | `lego_left_wrist80_head20_v1` |
| Action mask | `1,1,1,1,1,1,1` | `1,1,1,1,1,1,1` |

Each joint residual is bounded to ±0.02 radians relative to the base command;
the gripper retains ±0.50 and final openness [0,1]. These are joint corrections,
not Cartesian displacements. Training predicts 50 actions and executes 25.
Collection adds normalized noise 0.05 to joints and 0.01 to the gripper.

## Seed from gripper-only data

With source writers stopped, migrate a compatible checkpoint and replay into
new destinations. Run independently for each arm with the appropriate paths:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/lego/migrate_lego_arm7.py" \
  --control-side "${LEGO_SIDE:?right or left}" \
  --source-journal "${SOURCE_JOURNAL:?Set source replay}" \
  --source-checkpoint "${SOURCE_CKPT:?Set source checkpoint}" \
  --destination-journal "${DEST_JOURNAL:?Set a new replay path}" \
  --destination-checkpoint "${DEST_CKPT:?Set a new checkpoint path}" \
  --manifest-path "${MIGRATION_MANIFEST:?Set a new manifest path}"
```

Migration preserves historical labels and gripper corrections while initializing
new actor/critic joint channels to zero. Historical replay contains zero joint
residuals; it cannot teach the effects of nonzero joint corrections. Collect new
online experience, and keep each arm's feature identity and replay separate.
Do not rerun migration over an accumulated online run.

## Online services and recording

Run this example for RIGHT. For LEFT, use port 9221, replay port 9222,
`--control-side left --skill rl2_7_grasp_left`, a distinct run name and paths,
and add `--visual-feature lego_left_wrist80_head20_v1`:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --port 9211 --replay-url http://127.0.0.1:9212 --device cuda \
  --control-side right --skill rl1_7_grasp_right --run-name parts_lego_right_arm7_v1 \
  --ckpt "${DEST_CKPT:?Set the migrated right checkpoint}" \
  --replay-journal "${DEST_JOURNAL:?Set the migrated right replay}" \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --chunk-len 50 --execute-steps 25 --hidden 512 \
  --action-mask 1,1,1,1,1,1,1 --require-action-mask \
  --utd 15 --batch-size 256 --fixed-std 0.05 \
  --bc-weight 3.5 --bc-fail-weight 3.5 --q-weight 0.15 --pos-frac 0.25 \
  --warmup-episodes 25 --warmup-min 100 --wait-for-new-data
```

BC averages over seven active channels; weight 3.5 preserves the former
per-channel anchor of 0.5 over one channel. The strict action mask must also
be sent by the robot client and collector. The final arm7 overlay supplies it:

```bash
cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path \
  configs/yam_subtask_rl_lego_grasp_auto.yaml \
  configs/rl_collection_lego.yaml \
  configs/yam_subtask_rl_lego_dual.yaml \
  configs/lego_grasp_dual_train.yaml \
  configs/lego_grasp_dual_arm7_train.yaml
```

The matching read-only preflight is `check_lego_arm7_pipeline.py --services`.
Pass `--right-run-name` and `--left-run-name` for your actual runs; if you use
custom checkpoint/journal paths, adapt its expected identity accordingly.
Human reward controls and the return-to-table reset follow the gripper guide.

## Full-task evaluation

Launch fixed snapshots with the gripper guide's evaluation service commands,
changing skills, ports and masks to the arm7 contract above and adding
`--require-action-mask`. Keep the left visual feature flag. Retain
`--no-learner --no-with-replay --no-wandb`, C50/E25 and the same architecture.
Then use the evaluation-specific overlay:

```bash
cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path \
  configs/yam_subtask_rl_lego_eval.yaml \
  configs/yam_subtask_rl_lego_dual.yaml \
  configs/lego_grasp_dual_eval.yaml \
  configs/lego_grasp_dual_arm7_eval.yaml
```

Use `check_lego_arm7_pipeline.py --mode evaluation --services` with
`--right-ckpt` and `--left-ckpt` pointing to those snapshots. The VLA executes
50 actions; each residual refreshes after at most 25. Evaluation has repeated
VLA/RL1/RL2 routing, deterministic inference and no training reset or replay
writes. Save the chosen checkpoint identities locally with the evaluation.

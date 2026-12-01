# Evaluation commands

Serve an explicitly selected trained checkpoint with learning disabled, then
run the full-task evaluation config. These commands do not depend on a dated
`evaluation_runs/` script or a particular experiment's checkpoint. For learning
or collecting replay, use [training commands](training.md).

## 1. Select the checkpoint and matching policy contract

Stop the robot collector before switching modes. If evaluating the latest
online policy, stop its learner gracefully so its current weights are saved,
then choose a fixed snapshot or copy the saved file to a separate evaluation
location. Avoid evaluating a working file while another process overwrites it.
Record its hash and model identity with your local trial results.

Start the same frozen VLA, visual-feature readout and perception services used
for that policy. Setup is task-specific:
[LEGO](lego_grasp_pipeline.md), [earbuds](earbud_chain_pipeline.md), or
[Franka](franka_single_arm_pipeline.md).

Set these paths in each actor terminal:

```bash
export PARTS_ROOT=/absolute/path/to/PARTS
export PARTS_PYTHON=/absolute/path/to/service-environment/bin/python
export PARTS_DEVICE=cuda  # cpu is also supported
export PARTS_EVAL_CKPT=/absolute/path/to/selected/learner.pt

test -s "$PARTS_EVAL_CKPT" || {
  echo "Select an existing trained checkpoint" >&2
  exit 1
}
sha256sum "$PARTS_EVAL_CKPT"
```

The actor arguments must match the checkpoint. The following example is
**right-arm, gripper-only LEGO**:

```bash
export PARTS_SKILL=rl1_grasp_right
export PARTS_ACTOR_PORT=9101
MODEL_ARGS=(
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --hidden 512
  --chunk-len 50 --execute-steps 25
  --control-side right --action-mask 0,0,0,0,0,0,1
)
```

Use the [policy contract table](training.md#policy-contracts) for other profiles.
For dual LEGO, start both actors in **separate terminals**, each with its own
checkpoint and these changes to the example:

| Profile | `PARTS_SKILL` | Port | Mask and identity changes |
|---|---|---:|---|
| Right gripper | `rl1_grasp_right` | 9101 | Example above |
| Left gripper | `rl2_grasp_left` | 9111 | `--control-side left`; add `--visual-feature lego_left_wrist80_head20_v1` |
| Right seven-action | `rl1_7_grasp_right` | 9211 | Mask `1,1,1,1,1,1,1`; add `--require-action-mask` |
| Left seven-action | `rl2_7_grasp_left` | 9221 | Seven-action mask and strict mask; left side and left visual feature |

All four LEGO actors use Z2048/P7/A7/C50/hidden512 and E25. The two left policies
require the weighted-left feature exported by the frozen VLA. A matching shape
alone does not make a gripper-only checkpoint compatible with an arm7 actor.

## 2. Serve the frozen residual actor

Use this same service command after selecting any compatible profile above:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --device "$PARTS_DEVICE" --port "$PARTS_ACTOR_PORT" \
  --skill "$PARTS_SKILL" --ckpt "$PARTS_EVAL_CKPT" \
  "${MODEL_ARGS[@]}" \
  --no-learner --no-with-replay --no-wandb
```

This disables learning, replay-child startup and checkpoint writes. A missing,
untrained or incompatible checkpoint is rejected. Do not start a second actor
on an occupied training port; stop its owner first or configure a different port
in both the service and the robot client.

For **earbuds**, the stage launcher supplies the appropriate dimensions and
legacy identities. Run once per stage, with a distinct checkpoint for each:

```bash
export PARTS_STAGE=rl1  # rl0, rl1 or rl2; start all three in separate terminals
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py" \
  --stage "$PARTS_STAGE" --mode eval --device "$PARTS_DEVICE" \
  --checkpoint "$PARTS_EVAL_CKPT"
```

It selects actor ports 9121/9123/9125 for RL0/RL1/RL2. RL0 uses 14 action channels;
RL1/RL2 use seven with mask `1,1,1,1,1,1,0`. All three use P14/C25 and the matching
earbud RL-token readout. Do not add LEGO side/feature/E25 flags to these legacy
models. Choose either this launcher or the generic actor for each endpoint.

For the validated **Franka cable** lineage, set
`PARTS_SKILL=cable_insert_franka`, port 9101, and use this array with the generic
service command:

```bash
MODEL_ARGS=(--z-dim 2048 --proprio-dim 10 --action-dim 10 --chunk-len 50 --hidden 512)
```

The legacy Franka actor omits side, feature, execution and mask identities.
Its robot controller enforces the XYZ-only physical residual bounds. Use the
[Franka guide](franka_single_arm_pipeline.md) for its action units, camera
transforms and workstation adapter.

## 3. Verify evaluation mode

Read actor metadata without requesting a robot action:

```bash
curl --fail "http://127.0.0.1:$PARTS_ACTOR_PORT/healthz"
```

Check the loaded checkpoint, architecture, side/feature/mask where applicable,
trained update counter and disabled learner. For the earbud launcher, use the
stage's port. Task checkers also inspect the robot-side configuration:

```bash
export LIMB_ROOT=/absolute/path/to/limb

# Choose the checker matching the config you will launch.
"$LIMB_ROOT/.venv/bin/python" "$PARTS_ROOT/real_robot/services/lego/check_lego_dual_pipeline.py" \
  --services evaluation
```

For arm7, use `check_lego_arm7_pipeline.py --mode evaluation --services` with
explicit `--right-ckpt` and `--left-ckpt` paths. For earbuds, use
`check_earbud_pipeline.py --services evaluation` with explicit `--rl0-checkpoint`,
`--rl1-checkpoint` and `--rl2-checkpoint` paths. These checkers retain reference
station paths; adapt their expected environment when installing on another
workstation. A successful configuration check does not measure robot success.

**The robot evaluation config must request deterministic inference, disable
collector-side exploration, disable replay and episode-label posts, and return
completed residual segments to the full-task VLA.** `--no-learner` alone does
not force deterministic requests or stop a collector from writing to a replay.

## 4. Run full-task evaluation

These commands start physical robot execution. Choose the matching stack after
the frozen VLA, perception and every required residual actor are ready.

### YAM LEGO, gripper-only or seven-action

```bash
EVAL_CONFIGS=(
  configs/yam_subtask_rl_lego_eval.yaml
  configs/yam_subtask_rl_lego_dual.yaml
  configs/lego_grasp_dual_eval.yaml
)
# For seven-action actors, append the matching overlay:
# EVAL_CONFIGS+=(configs/lego_grasp_dual_arm7_eval.yaml)

cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path "${EVAL_CONFIGS[@]}"
```

One trial sorts ten LEGOs. Normal execution repeats
**VLA approach → RL1/right or RL2/left grasp → VLA transport/sorting** for later
pieces. There is no training return-to-table reset or per-grasp human reward
wait. Explicit pause and physical-fault stops remain available. The supplied
evaluation config executes VLA50/RL25, while training uses VLA25/RL25; all predict
50 actions. Keep this distinction when comparing to the standalone SFT baseline.

The agent may move before recording starts. In the supplied LEGO recorder, use
the left pedal to pause while staging; Space starts a recording or saves failure,
S saves success, D discards, and Q quits. Pause motion before saving/restaging;
saving a recording does not itself pause the agent. These recording labels are
separate from per-grasp training rewards. Record observed grasp success separately
from full ten-piece sorting completion.

### YAM earbud chain

```bash
cd "$LIMB_ROOT"
uv run --no-sync limb record --config-path \
  configs/yam_subtask_rl_earbud_chain3.yaml \
  configs/rl_collection_earbuds.yaml \
  configs/earbud_chain_eval.yaml
```

The final evaluation overlay disables the training collectors despite the shared
collection config in the stack. The chain executes RL0 → RL1 → RL2 with VLA
between stages. In the supplied operator-supervised evaluation, ending an
attempt advances the stage even if unverified; stop a physically failed trial.
Stage progression alone is not success. See the [earbud guide](earbud_chain_pipeline.md)
for outcome recording and alternate verification behavior.

### Franka cable

With the station's calibrated controller running and external session files
installed:

```bash
cd "${FRANKA_AVANTBOT:?Set the validated avantbot checkout}"
pixi shell -e droid-openpi
python -m avantbot.collect --config policy/franka_subtask_rl_cable_insert_eval
```

Use deterministic HTTP residual inference and disabled collectors in the session.
The [Franka guide](franka_single_arm_pipeline.md) specifies its operator controls
and VLA continuation. Trial labels and RL-stage handoffs are separate.

## 5. Frozen-VLA baselines and results

For standalone YAM SFT evaluation, choose the matching task overlay:

```bash
cd "$LIMB_ROOT"
# LEGO
uv run --no-sync limb record --config-path \
  configs/collection_eval_SFT.yaml configs/lego_eval_sft.yaml
```

For earbuds, replace `configs/lego_eval_sft.yaml` with
`configs/earbud_eval_sft.yaml`. These standalone baselines do not need residual
actors. The Franka guide describes its zero-residual comparison through the
matched loop; that protocol is distinct from a standalone SFT wrapper.

Record the selected checkpoint/hash, frozen VLA/readout, effective config,
completed and failed trials, interruptions and scoring definition locally.
A timeout, handoff or completed stage counter is not evidence of a successful
grasp/insertion. Evaluate fixed checkpoints; a changing policy's rolling training
success rate is not the same metric. Checkpoints, videos and per-trial logs stay
outside the public repository.

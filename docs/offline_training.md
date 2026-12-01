# Replay curation and offline retraining

Keep separate buffers for every arm/stage and action/feature contract. Freeze a
source journal while its writer is stopped, copy its `.contract.json` sidecar,
and retain the original. Inspect episode boundaries, rewards and wrong-arm or
otherwise invalid collection before selecting data. A label in replay is not
new evidence that the physical attempt succeeded.

## Retain successes and sample failures

The example retains every success episode once and randomly samples **20% of
existing failed episodes**. This differs from making failures 20% of the output.
Selection operates on whole episodes, retaining all their windows:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_offline_buffer.py" stats \
  --src "${SOURCE_JOURNAL:?Set the frozen source journal}"
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_offline_buffer.py" build \
  --src "$SOURCE_JOURNAL" --dst "${REWEIGHTED_JOURNAL:?Set a new destination}" \
  --failure-frac 0.2 --min-failure-len 1 --dup-success 1 --seed 0
```

Run independently for RL1/right and RL2/left. Save the manifest, source hash,
seed and selected episode identities locally. Incomplete or unsupported records
must be reviewed rather than silently counted as successful episodes. The
failure-retention fraction is task-dependent; 20% is an example recipe.

For the earbud stages, `prepare_earbud_offline.py --stage rl0|rl1|rl2
--source-dir /path/to/stage-run --output-dir /path/to/new-output --seed 0`
prepares stage-specific data and a training plan. Use its actual manifest and
match RL0's bimanual contract or RL1/RL2's insertion masks. It does not start
training. Consult `--help` and the [earbud guide](earbud_chain_pipeline.md).

## Train fresh candidates

This RIGHT gripper-only LEGO example uses isolated actor/replay ports 9105/9106.
Choose an unused run name, a new output directory and the derived replay above.
Do not point it at a live collector's journal:

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --host 127.0.0.1 --port 9105 --replay-url http://127.0.0.1:9106 --device cuda \
  --control-side right --skill rl1_grasp_right \
  --run-name "${OFFLINE_RUN:?Set a new run name}" --ckpt none \
  --replay-journal "$REWEIGHTED_JOURNAL" \
  --snapshot-dir "${OFFLINE_OUTPUT:?Set a new candidate directory}" \
  --z-dim 2048 --proprio-dim 7 --action-dim 7 --chunk-len 50 --execute-steps 25 --hidden 512 \
  --action-mask 0,0,0,0,0,0,1 \
  --utd 25 --batch-size 512 --fixed-std 0.05 \
  --bc-weight 0.5 --bc-fail-weight 0.5 --q-weight 0.15 --pos-frac 0.25 \
  --warmup-episodes 25 --warmup-min 100 \
  --offline-updates 10000 --offline-ckpt-every 1500
```

`--ckpt none` initializes fresh networks. Check that this is the intended
experiment; it differs from continuing a learned actor. For LEFT, use
`--control-side left --skill rl2_grasp_left`, add
`--visual-feature lego_left_wrist80_head20_v1`, and provide its own derived
journal, run and outputs. Train sequentially on the scratch ports or allocate
separate free ports. Other task variants need their actual dimensions, masks,
feature semantics and BC scaling, not the LEGO defaults.

The example saves candidates at 1,500, 3,000, 4,500, 6,000, 7,500, 9,000 and
10,000 updates. The final or lowest-loss model is not necessarily the best
physical policy. Evaluate fixed snapshots over comparable held-out robot trials.
`--pos-frac` controls rewarded-window sampling during updates; it is separate
from whole-episode reweighting.

## Return to online collection

Copy the selected checkpoint and its corresponding curated replay/contract into
new writable online paths. Keep the offline candidates immutable. Start the
matching service with explicit `--ckpt`, `--replay-journal` and `--run-name`,
remove offline-update options, and add `--wait-for-new-data` so new rollouts
arrive before further learning. Run the appropriate robot training overlay.

Keep source fingerprints, selection reports, run status, checkpoints and metrics
in local run storage. Public task guides document the procedure without tracking
per-run logs or claiming that a historical snapshot is the latest trained model.

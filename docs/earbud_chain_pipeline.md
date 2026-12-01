# Earbud training and evaluation: RL0 → RL1 → RL2

Commands below use the reference workstation paths. Adapt them and the companion
YAMLs to your installation. Model/readout assets and seed checkpoints are local
requirements, not downloads included in this repository. The stage launcher
resumes compatible seeds; it is not a fresh-install training command without
those assets. See [integrations](../integrations/README.md) for dependencies.

This development recipe uses human training rewards, independent learners/replay,
frozen evaluation, explicit controls and service checks, as in the
[LEGO pipeline](lego_grasp_pipeline.md). Earbud stage ownership is
sequential: the three skills cannot arbitrate freely like LEGO's two arms.

```text
VLA → RL0 case handover/open → stage end → VLA
    → RL1 first earbud/left slot → stage end → VLA
    → RL2 second earbud/right slot → stage end → VLA finishes the task
```

Only the current stage's selector can admit an RL attempt. Training advances
after your success label. The evaluation overlay sets
`chain_eval_advance_on_end: true`: every completed attempt advances exactly one
stage, including a timeout or unverified ending, and VLA runs between stages.
You supervise physical success and stop evaluation if a stage fails. After
RL2 ends, no stage reenters until an explicit new cycle.
RL0 remains bimanual (14 action coordinates); RL1 and RL2 use the right arm
(7 coordinates). All actors retain the historical earbud C25/P14/Z2048/H512
architecture and `rl_token_earbud_v2.npz`. These are not LEGO's gripper-only
C50/P7 policies.

## Training and evaluation behavior

| Event | Training | Evaluation |
|---|---|---|
| Success | L pedal supplies reward 1; next stage becomes eligible | Record a known positive verdict; return to VLA with the next stage eligible |
| Failure | R pedal supplies reward 0; hold both arms for restaging | Operator stops the evaluation; an ended attempt otherwise advances without an automatic retry |
| Candidate success/failure or deadline | Stop motion and wait for the human label; no automatic reward | End residual control, immediately return to VLA and make the next stage eligible |
| Unresolved visual verdict at stage end | Human label decides | Record `ENDED`, reward unset, source `operator_supervised`; do not wait or claim success |
| Missing/invalid actor observation | Discard unlabeled attempt and hold | Hold the trial; do not claim success |
| Stage data | Separate collector, actor and replay for RL0/RL1/RL2 | All three training collectors disabled |
| Policy noise | Existing actor exploration | Deterministic residual actors, learning disabled |

Evaluation motion budgets are wall-clock 20 s for RL0 and 13 s each for RL1/RL2.
Training keeps its 30 s RL0 budget and 13 s each for RL1/RL2.
A motion timeout, `end_pending`, or definitive verdict ends the attempt.
Evaluation immediately hands execution to VLA and makes the next RL stage
eligible under the same entry selector used in training. There is no visual
verification wait, same-stage retry, or failure cooldown in this mode. Known
positive verdicts may still be reported as `SUCCESS`; a negative, unresolved,
or timed-out attempt is reported as `ENDED` with no reward. A handoff therefore
does not prove success. Training still holds for a human label and has no
automatic label-wait deadline.

The optional strict comparison mode is selected with
`chain_eval_advance_on_end: false`. It permits post-motion image confirmation
for all stages (`confirm_after_timeout: true`): VLA moves while saved end images
are verified, but no RL stage enters until the verdict resolves. Its
`chain_verdict_timeout_s: 30.0` is a wall-clock deadline; the retained
`chain_verdict_timeout_steps` field is for legacy configuration compatibility,
with no tick fallback. Success advances one stage; failure or an unresolved
deadline retains the stage and requires 150 actual VLA control ticks before
its selector can retry. Stop/reset retires pending verification. The canonical
pipeline checker expects operator-supervised evaluation, not this comparison
override.

VLA may physically complete later task steps between RL attempts, including
while a verdict is pending in strict mode. The RL stage counter controls
residual-policy order; it does not track slot occupancy or physical task phase.

The policy receives 224×224 RGB. The earbud chain also receives separate,
aspect-preserving perception frames capped at 448 pixels on the longest side,
refreshed every 15 control ticks. With native 640×480 cameras this is 448×336.

The frozen VLA runs synchronously and refreshes after **35 executed actions**
in training, evaluation and the standalone earbud SFT baseline. All three RL
stages also refresh after at most **10 residual actions**, or earlier when a
new VLA chunk arrives. The prediction sizes remain compatible with the saved
models:

| Policy | Predicted actions | Executed actions before refresh |
| --- | ---: | ---: |
| SFT, including the standalone earbud baseline | 50 | 35 |
| RL0, RL1 and RL2 | 25 | 10 |

The chain overlays set `vla.execution_horizon: 35` and
`rl_execution_horizon: 10`; the baseline overlay sets
`inner_policy.execution_horizon: 35`. Keep `action_horizon: 50`, `chunk_len: 25`
and the service's `--chunk-len 25`. Reducing the RL prediction shape would
invalidate the existing checkpoint tensors and replay shapes. Stride2 replay
still stores C25 windows of the actual executed stream, including windows
crossing multiple 10-action plans. Legacy `execute_steps` identities remain
unset; the chain events and episode metadata record the prediction and
execution horizons separately.

Within a fresh SFT plan, RL refreshes at executed offsets 0, 10, 20 and 30.
The SFT refresh at 35 immediately refreshes RL as well; the last residual
prefix therefore executes only five actions. Every actor call still receives
a C25 reference, padding the tail when fewer than 25 SFT prediction rows remain.

Restart the recorder with its final earbud overlay to apply this change.
The existing SFT/RL backends and resume paths support these execution settings.
RL entry and completed RL→VLA handoffs preserve the current base plan.
Synchronous inference now runs more frequently, so measure its pauses during
collection; execution counts do not guarantee fixed wall-clock intervals.
This changes feedback frequency while retaining model/batch GPU memory needs.

Both insertion selectors require image confirmation of the held earbud:
`allow_width_fallback: false`. A missing/stale held-image result cannot become
an entry merely because a timer expired. RL0 retains its existing case-entry
proprioception gates. Verifiers can supply automatic success labels, but those
labels do not gate stage progression in operator-supervised evaluation.

## Services and isolation

| Stage | Skill identity | Actor / replay | Default training run |
|---|---|---|---|
| RL0 | `earbud_case_bimanual` | 9121 / 9122 | `earbud_chain_rl0_v1` |
| RL1 | `earbud_insert_right` | 9123 / 9124 | `earbud_chain_rl1_joints_v1` |
| RL2 | `earbud_insert2_right` | 9125 / 9126 | `earbud_chain_rl2_joints_v1` |

Earbud SFT uses port **8121**. These defaults avoid the documented LEGO ports.
SAM3 remains on 8114; the optional first-slot DINO verifier remains on 8118.
The existing earbud VLM detector configuration supplies case/alignment checks.
SAM3 preflight health alone does not validate those VLM verdicts or credentials.

Start the earbud SFT in its own terminal:

```bash
cd $LIMB_ROOT/openpi
env -u SUBRL_LEGO_LEFT_EMBED \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.60 \
  SUBRL_RETURN_EMBED=1 \
  SUBRL_RLTOKEN=$PARTS_ROOT/checkpoints/rl_token_earbud_v2.npz \
  uv run python scripts/serve_policy.py --port=8121 policy:checkpoint \
  --policy.config=pi05_yam_abc_earbuds \
  --policy.dir=$HOME/.cache/openpi/hf/pi05_yam_earbuds_teleop_15k
```

The `0.60` allocation fraction matches the LEGO and historical earbud SFT
commands and leaves GPU space for SAM3 and the three RL backends. Set it on
the **SFT process before startup**; changing the RL launcher's environment
cannot shrink an already-running SFT allocation. JAX otherwise preallocates
75% by default; see [JAX GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html).
Actual peak usage still depends on inference and concurrent training.

Use the earbud perception services configured by the companion
`limb/configs/yam_subtask_rl_earbud_insert.yaml`; see the
[integration bundle](../integrations/README.md) for the runtime/config source.
The new SFT handshake identifies both the base checkpoint and the exact
RL-token file hash. A LEGO server exporting the same tensor shape will fail
the earbud preflight. The changed metadata requires a newly launched server.

### Training backends

Run each line below in a separate terminal. All three backends stay running;
the robot agent decides which actor owns an attempt. These commands put all
three residual actors and learners on CPU and limit each process to two
OpenMP/MKL threads. The SFT and perception services retain their own devices.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PARTS_PYTHON" $PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py --stage rl0 --mode train --device cpu
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PARTS_PYTHON" $PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py --stage rl1 --mode train --device cpu
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PARTS_PYTHON" $PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py --stage rl2 --mode train --device cpu
```

If a stage is already running on GPU, stop it with Ctrl+C in its terminal so
it saves its latest checkpoint, then restart with its CPU command. Changing
device preserves that stage's checkpoint, replay, ports and action mask.
Measure CPU training throughput and concurrent inference latency during
collection. To select GPU explicitly, use `--device cuda` instead.

Append `--dry-run` to inspect any launcher command without starting services,
importing a GPU model or writing files. **All three stages resume from existing
checkpoints and replay buffers by default.** RL0 retains its original run.
RL1/RL2 now use the corrected continuation runs below; prepare them once before
launching the updated pipeline. Original historical seed pairs were:

| Stage | Checkpoint under `SubRL-VLA/checkpoints/` | Replay under `~/subrl_runs/` |
| --- | --- | --- |
| RL0 | `earbud_case_bimanual/earbud_case_v1_learner.pt` | `earbud_case_v1/replay_journal.pkl` |
| RL1 | `earbud_insert_right/earbud_insert_v6_learner.pt` | `earbud_insert_v6_offsucc20/replay_journal.pkl` |
| RL2 | `earbud_insert2_right/earbud_insert2_v1_learner.pt` | `earbud_insert2_v1/replay_journal.pkl` |

RL0's first launch copies its historical pair into `earbud_chain_rl0_v1`.
Insertion runs must first undergo the explicit migration below, using their
current saved checkpoint and replay together. A later launch resumes that
run's current checkpoint and replay.
Missing or empty checkpoint/replay files stop startup; foreign or incomplete
run directories are rejected. The training service checker also requires a
nonempty loaded replay buffer.

RL0 uses a 10-episode warmup threshold; RL1/RL2 use 25. Existing replay
counts toward warmup. Loaded actors are available immediately, and online
updates wait for new collection data. Checkpoints restore networks and update
counters; optimizer state is not serialized, so Adam starts afresh.

For a separate experiment, use a new `--run-name` and optionally override
`--seed-checkpoint` and/or `--seed-replay` with compatible source files. An
omitted seed flag still uses the corresponding stage default above. Seed
flags apply only to a new run; existing runs always resume their own files.
Pass the same name to the training checker with `--rlN-run-name`; actor/replay
ports stay the same.
Insertion experiment seeds must already have the corrected mask and matching
replay contract. The launcher rejects old unmasked insertion checkpoints.
Side/feature/execute-step identities remain unset for compatibility with the
existing observations and prediction shapes.

### Correcting the insertion gripper mismatch

RL1 and RL2 use residual mask **`[1,1,1,1,1,1,0]`** throughout actor inference,
exploration, replay, critic targets, actor Q and cloning losses. Absolute SFT
gripper commands, gripper references and proprioception remain intact. RL0
continues to use all 14 residual coordinates, including both grippers.

When converting legacy insertion runs, stop source writers and prepare
independent corrected copies once. The commands below illustrate the migration;
substitute your actual source and destination paths. Existing destinations are
never overwritten.

```bash
cd $PARTS_ROOT
"$PARTS_PYTHON" real_robot/services/earbud/migrate_earbud_insertion_joints.py \
  --stage rl1 \
  --checkpoint $HOME/subrl_runs/earbud_chain_rl1_v1/learner.pt \
  --replay $HOME/subrl_runs/earbud_chain_rl1_v1/replay_journal.pkl \
  --output-dir $HOME/subrl_runs/earbud_chain_rl1_joints_v1
"$PARTS_PYTHON" real_robot/services/earbud/migrate_earbud_insertion_joints.py \
  --stage rl2 \
  --checkpoint $HOME/subrl_runs/earbud_chain_rl2_v1/learner.pt \
  --replay $HOME/subrl_runs/earbud_chain_rl2_v1/replay_journal.pkl \
  --output-dir $HOME/subrl_runs/earbud_chain_rl2_joints_v1
```

`--dry-run` validates without writing. An existing destination is never
overwritten. Each new run contains `learner.pt`, `replay_journal.pkl`, its
mask contract, `earbud_stage.json` and a hash/provenance report `migration.json`.
Migration preserves all six network state dictionaries, update counters,
episodes, rewards, joint residuals and references. It zeros only stored gripper
residuals and sets the matching checkpoint/replay mask. Missing historical
`valid_steps` values remain unknown; the migration does not infer padding.

Use the normal stage launch commands above after migration and restart the
recorder with the final overlay. Updated clients/collectors require the mask;
the checker rejects an old unmasked learner or replay service. Continue
fine-tuning and evaluate the corrected policies: the critics still carry
weights learned under the old action semantics. This correction does not by
itself identify the empty slot or establish a higher success rate.

### GPU memory

Budget memory for the frozen VLA, perception and all three learners. Inspect
`nvidia-smi` before launching additional services. Stop unneeded services in their
own terminals between robot trials. CPU learner mode is available with
`--device cpu`; changing device does not change the replay/action contract.
Measure headroom after inference warmup and the first learner updates.

### Training recorder

Run the static checker first; after starting services, include the live mode:

```bash
$LIMB_ROOT/.venv/bin/python $PARTS_ROOT/real_robot/services/earbud/check_earbud_pipeline.py --services training
cd $LIMB_ROOT
uv run limb record --config-path \
  configs/yam_subtask_rl_earbud_chain3.yaml \
  configs/rl_collection_earbuds.yaml \
  configs/earbud_chain_train.yaml
```

Stage the full scene before starting the recorder: the chain begins in VLA
and admits RL0 first. During an RL attempt, **L = success; R = failure**.
Pedals do nothing outside RL and never resume a training restage.

After an RL1 failure, restage the first earbud while retaining the established
case grasp; press **r** to retry RL1. After an RL2 failure, restage the second
earbud with the first still seated; **r** retries RL2. If earlier stage outcomes
are no longer valid (case moved out of the grip, first earbud removed), fully
restage and use **s**, which always restarts RL0. **o** parks both arms. An
unlabeled parked/restarted attempt is discarded. Success advances the chain
without resetting an already achieved stage.

## Frozen evaluation

Use the [offline training guide](offline_training.md) to curate replay and
train fresh candidates before explicit checkpoint evaluation. Per-run logs and
selection reports remain local.

Use evaluation backends instead of training backends on the same earbud actor
ports. Start each in a separate terminal:

```bash
"$PARTS_PYTHON" $PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py --stage rl0 --mode eval
"$PARTS_PYTHON" $PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py --stage rl1 --mode eval
"$PARTS_PYTHON" $PARTS_ROOT/real_robot/services/earbud/serve_earbud_stage.py --stage rl2 --mode eval
```

RL0 defaults to its historical checkpoint. RL1/RL2 default to the corrected
`earbud_chain_rl1_joints_v1/learner.pt` and `earbud_chain_rl2_joints_v1/learner.pt`.
Before continuation these preserve the saved network weights; after training
they contain the updated candidate weights.
Select a candidate with `--checkpoint /absolute/path/learner.pt` and pass the
same path to the checker through `--rl0-checkpoint`, `--rl1-checkpoint` or
`--rl2-checkpoint`. Evaluation uses `--no-learner --no-with-replay --no-wandb`;
the service rejects `/episode` updates, including accidental posts that could
otherwise trigger a snapshot.

```bash
$LIMB_ROOT/.venv/bin/python $PARTS_ROOT/real_robot/services/earbud/check_earbud_pipeline.py --services evaluation
cd $LIMB_ROOT
uv run limb record --config-path \
  configs/yam_subtask_rl_earbud_chain3.yaml \
  configs/rl_collection_earbuds.yaml \
  configs/earbud_chain_eval.yaml
```

Each evaluation attempt ending returns to VLA and makes the next stage
eligible: RL0 end permits RL1; RL1 end permits RL2. The existing training entry
selectors still decide when those actors start. No pedal label, visual-verdict
wait, or automatic retry is required. Stop the evaluation if RL0 or a later
stage physically fails. The terminal and TUI report `ENDED (unverified)` for
unverified endings, the reason, and the next eligible stage. An actual positive
verdict may still be labeled `SUCCESS`; `RL0 -> VLA` alone is not success.
Restart the recorder with the same final evaluation overlay to load this
behavior; the actor checkpoint selection and service commands are unchanged.

For an interrupted trial, or when you choose to restage the whole scene, use
**o** to park, fully restage, then **s** to start a new RL0 cycle. **r** remains
disabled during evaluation. After all three stages end, VLA can finish lid
closing; **o**, restage, **s** starts the next trial. Evaluation pedals retain
pause/intervention behavior; a paused and resumed trial is held as interrupted,
never counted as an automatic success. Invalid actor observations also retain
their hold/discard protection.

The recorder is continuous, with `trigger: null`, so it does not compete for
the o/s/r controls. Video rotation is not a trial boundary and its session
success count is not the earbud task success rate. Stage/cycle outcomes are
written to session-specific JSONL files under:

- Training: `limb/recordings/subrl_earbud_chain_train_events/`
- Evaluation: `limb/recordings/eval_earbud_chain_events/`

Use `stage_start`, `stage_end` and `stage_discarded` events to audit each
attempt; retain failures and retries when reporting attempt success rates,
and report interrupted/unresolved attempts separately. An
`all_subtasks_success` event means all three stages have confirmed success.
Otherwise completion emits `rl_sequence_finished` with
`all_subtasks_verified: false`; `ENDED` outcomes have no reward and must not be
counted as successes or inferred failures. Both completion paths leave
`full_task_success` unassigned: lid closing and the complete task still require
a separate human/video judgment. Keep conditional stage success rates separate
from full-task trial success.

### Standalone SFT baseline

```bash
cd $LIMB_ROOT
uv run limb record --config-path configs/collection_eval_SFT.yaml configs/earbud_eval_sft.yaml
```

This overlay pins the earbud prompt, port 8121 and output directory without
changing the LEGO baseline. It retains the standalone recorder's controls:
Space starts/saves failure, S saves success, D discards, and the left pedal
starts policy motion. Stage-SR and full-task baseline-SR have different
denominators and must not be compared as the same metric.

## Verification

`check_earbud_pipeline.py` without `--services` checks the merged configs with
no model loading or robot access. The focused runtime tests use fake actors
and actual earbud selector artifacts to exercise ordered execution, both
reward modes, per-stage replay ownership, retries, resets, holds and invalid
observations. Service and policy metadata tests use CPU-only fixtures.

These checks establish software behavior; they do not measure physical
insertion accuracy or certify a new workstation. Historical single-skill configs and the RL1/RL2-only
evaluation remain available; use the final overlays above for the complete
three-stage task.

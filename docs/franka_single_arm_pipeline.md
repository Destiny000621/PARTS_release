# PARTS on a Franka FR3 single-arm station

PARTS — **Policy Adaptation with RL on Targeted Subtasks** — was trained and
evaluated on the avantbot-based Franka workstation for **cable unplug→insert**.
The reported evaluation transfers one cable. The frozen pi0.5-SFT unplugs it;
a bounded residual takes over after extraction and corrects the insertion
segment. Evaluation hands control back to
the VLA, which can continue with the next cable.

The validated Franka cable selector, verifier and primitives
([`real_robot/artifacts/franka_cable_insert`](../real_robot/artifacts/franka_cable_insert))
and the SAM3 server ([`serve_sam3_hf.py`](../real_robot/services/franka/serve_sam3_hf.py))
are included in this repository, copied unchanged from the Franka revision used
for the reported experiments. Reported results and demonstrations are on the
[project website](https://destiny000621.github.io/PARTS/). The commands
below adapt the service names and paths to current PARTS; they have not been
rerun on the Franka here.

## 1. Assemble the station

| Component | Implementation | Availability |
|---|---|---|
| Learner, actor, replay | [`parts_rl_service.py`](../real_robot/services/parts_rl_service.py), [`serve_replay.py`](../real_robot/services/serve_replay.py) | Included; dimensions are CLI arguments |
| Cable selector/verifier | [`franka_cable_insert`](../real_robot/artifacts/franka_cable_insert) | Included in this repository |
| SAM3 service | [`serve_sam3_hf.py`](../real_robot/services/franka/serve_sam3_hf.py) | Included; Hugging Face Transformers backend |
| Frozen VLA | [OpenPI `Franka_single_arm`](https://github.com/Destiny000621/openpi/tree/479b38bf79ffd16a6f493dc85d5f6051f1b9c2b7) | Published adapter, crop, feature hook and seed tools |
| Robot loop and sessions | `avantbot/policies/subtask/`, `config/sessions/policy/franka_subtask_rl_cable_insert{,_eval}.yaml` | Validated workstation checkout; not distributed |
| Replay storage dependency | [openpi-RLT](https://github.com/Yyshadow/openpi-RLT) `rlt_online_rl/src` | Separate dependency; retain the workstation revision |
| Models and calibration | SFT checkpoint and assets, residual checkpoint, camera/gripper/controller calibration | Station-local; residual model was published at a private HF repository |

**The avantbot subtask runtime and session YAMLs are not included in this
repository.** An existing workstation uses its validated checkout. A new station
needs those files or an implementation of the adapter contract in §3. Upstream
avantbot alone does not provide the custom PARTS loop. The
[YAM integration patches](../integrations/README.md) target `limb` and must not
be applied to avantbot or the Franka OpenPI branch.

On a fresh source workspace:

```bash
mkdir -p "$HOME/parts-deps"
git clone https://github.com/Destiny000621/PARTS_release.git "$HOME/PARTS"

git clone --branch Franka_single_arm https://github.com/Destiny000621/openpi.git \
  "$HOME/parts-deps/openpi-franka"
git -C "$HOME/parts-deps/openpi-franka" checkout --detach \
  479b38bf79ffd16a6f493dc85d5f6051f1b9c2b7
git clone https://github.com/Yyshadow/openpi-RLT.git "$HOME/parts-deps/openpi-RLT"
```

The OpenPI revision above was verified as the published branch tip on
2026-09-09 and contains the required hooks. The result report does not identify
its exact experiment-time dependency commits. Record the installed avantbot,
OpenPI and replay revisions with each new run; preserve an existing working
station's dependency versions when reproducing its checkpoint.

Use the station's installed service environment and avantbot `droid-openpi`
environment. The service environment needs PyTorch appropriate to its GPU,
NumPy, requests, msgpack, `openpi_client`, and optionally W&B; the HF SAM3 server
also needs a Transformers version exposing `Sam3Model`/`Sam3Processor`, FastAPI,
uvicorn, Pillow and tyro. Install `openpi_client` from the matching OpenPI checkout.
Use the station's existing HF access and VLM gateway configuration. The original station's
model aliases, credential-file name and measured inference latency are historical
station settings, not requirements for a new provider.

For the commands below, set these variables **in each terminal**. Change the
paths to the actual installed checkouts; the original station used
`~/Desktop/SubRL`, `~/Desktop/openpi` and `~/venvs/subrl`.

```bash
export PARTS_ROOT="$HOME/PARTS"
export FRANKA_OPENPI="$HOME/parts-deps/openpi-franka"
export FRANKA_AVANTBOT=/absolute/path/to/avantbot
export PARTS_PYTHON="$HOME/venvs/subrl/bin/python"
export PARTS_RLT_SRC="$HOME/parts-deps/openpi-RLT/rlt_online_rl/src"
export FRANKA_SFT="$HOME/.cache/openpi/hf/pi05_franka_double_cable_100_wcrop_10k"
export FRANKA_RUN="cable_insert_franka_parts_v1"
```

Configure the avantbot artifact directory to
`$PARTS_ROOT/real_robot/artifacts/franka_cable_insert` as a resolved path.

## 2. Preserve the action and observation contract

| Field | Franka cable contract |
|---|---|
| Physical platform | One FR3 arm; workstation gripper/controller calibration |
| Frozen policy | [`Sichang0621/pi05_franka_double_cable_100_wcrop_10k`](https://huggingface.co/Sichang0621/pi05_franka_double_cable_100_wcrop_10k) |
| Serve config | `pi05_franka_double_cable_100_r6_rawrot_wcrop` |
| Historical checkpoint prompt | `Unplug the two cables from the right router, then insert them into the left router` |
| Proprio and returned action | 10-D `[x,y,z, rot6d(6), gripper]`; XYZ in robot-base metres |
| RL visual state | 2,048-D image-token readout, `SUBRL_RETURN_EMBED=1`, view weights `SUBRL_EMBED_WEIGHTS=1,4,1` |
| Network | Action dimension 10, proprio dimension 10, predicted chunk C=50, hidden width 512 |
| Physical residual bound | `[0.01,0.01,0.01,0,0,0,0,0,0,0]`: ±1 cm XYZ; rotation and gripper follow the VLA |
| Wrist input | `camera0` → `observation/wrist_image` → `left_wrist_0_rgb` |
| Side input | `camera1` → `observation/image` → `base_0_rgb`; missing second wrist masked |
| Wrist preprocessing | RAW frame from client (`send_full_wrist: true`); server crop `(0.339,0.17,0.761,0.92)` before model resize |
| RL motion budget | Reported session setting: 1,800 ticks at nominal 30 Hz, approximately 60 s |

The historical checkpoint prompt mentions two cables. Preserve that model
conditioning when reproducing its behavior; it does not change the reported
evaluation unit of one cable transfer per trial.

The training representation uses relative XYZ/rot6d, but the serve output
pipeline applies `AbsoluteActions` before returning the 10-D reference.
Compose the metre-valued XYZ correction into that returned reference, then use
the normal avantbot pose conversion/controller path. Do not reinterpret it as
seven joint actions or add the current pose a second time. The actor already
returns normalized bounded residuals; there is no additional client tanh.
See the published [Franka transforms](https://github.com/Destiny000621/openpi/blob/479b38bf79ffd16a6f493dc85d5f6051f1b9c2b7/src/openpi/policies/franka_policy.py)
and [configuration](https://github.com/Destiny000621/openpi/blob/479b38bf79ffd16a6f493dc85d5f6051f1b9c2b7/src/openpi/training/config.py).

Keep the policy's gripper encoding separate from the selector's normalized
openness. The seed converter contains a station-specific inversion/scaling;
do not substitute raw gripper driver values for either interface. Likewise,
`left_wrist_0_rgb` is a model input slot, not a declaration of a second robot arm.

C=50 does **not** establish how many rows the robot executes before replanning.
The external avantbot config determines that prefix and the reference cursor.
The historical seed tool uses an anchor stride of 15, which describes its
sampling recipe and does not establish every deployed execution horizon.
Record the actual runtime value; do not copy LEGO's E=25 into this station.

### Legacy checkpoint compatibility with the current services

The validated branch used ten network output channels and enforced the XYZ-only
restriction with the **robot-side bound**. It did not stamp the newer actor-mask,
arm, feature or execution metadata. For that legacy lineage, the commands below
leave `--action-mask`, `--control-side`, `--visual-feature` and `--execute-steps`
unset. Main treats the missing actor mask as ten enabled network channels; the
physical bound still makes seven coordinates contribute zero correction.

For a new explicitly masked lineage, the XYZ mask would be
`1,1,1,0,0,0,0,0,0,0`. That changes the training contract and BC normalization;
it is not an option to append when loading an old checkpoint. Migrate data and
weights deliberately, and stamp matching contracts on the client, replay and
checkpoint. Franka has no `--control-side single` flag: the current service only
accepts `left`, `right` or unset. Capture station identity in the run manifest.

## 3. Implement the avantbot adapter and task artifacts

Use the [PARTS agent runbook](parts_agent_runbook.md) to define entry, reward,
recovery and evidence before authoring a new station/task. Inspect avantbot's
actual interfaces rather than copying the YAM factory unchanged.

1. **Observation and reference adapter.** Produce the 10-D state and camera
   mapping above. Associate each reference chunk and `image_embedding` with its
   observation timestamp; preserve the executable reference cursor at entry.
2. **Artifact loader.** Execute `primitives.py` with NumPy, `ee_pos(obs)`,
   normalized `gripper_width(obs)`, cropped `wrist_rgb(obs)`, full
   `wrist_rgb_full(obs)`, asynchronous `sam3`/`vlm_json` clients and the calibrated
   bands. Inject `primitives_dict(...)` into `selector.py` and `verifiers.py`.
   The exported classes are `CableInsertSelector` and `CableInsertVerifiers`.
3. **Control loop.** Map selector `"rl"` to the cable residual, run inference
   once per configured replan, scale the returned residual by the physical
   bound, and dispatch through the calibrated pose/gripper controller. Keep
   pause/abort and recording labels distinct from RL reward labels.
4. **Verifier lifecycle.** Reset attempt caches with `_reset()`; set `.mode`
   before evaluation and `.home_settled` only after homing. Handle
   `success_provisional`, `home_verdict` and `end_pending` explicitly.
   `force_end(obs)` supports a bounded verdict grace period at timeout; it does
   not create evidence of insertion.
5. **Replay collector.** Send float32 `z_rl`, `proprio`, reference/residual
   chunks, rewards and their next-state fields to `/extend` (or `/add`), with
   terminal boundaries and episode IDs. `/episode` on the actor reports one
   finalized attempt. `action_chunk` stores the **normalized executed residual
   in [-1,1]**, not the absolute EE target or metre-scaled correction. The
   demonstration seeder reconstructs XYZ as `clip((executed_xyz-ref_xyz)/0.01)`
   to [-1,1] and uses zero rotation/gripper residuals. Retain partial-window
   lengths when adopting the current explicit execution contract.
6. **Modes.** Training owns reward finalization and reset. Evaluation disables
   learner/replay writes and returns completed attempts to VLA. Start a fresh
   selector/verifier epoch for each cable so a prior seated plug cannot label
   the next insertion successful.

The [selector source](../real_robot/artifacts/franka_cable_insert/selector.py)
combines a held-width band with displacement from the first held pose and an
asynchronous unplug verdict. A vote captured before port clearance must not
veto a later clear state. Keep a request key stable until its result arrives;
rolling keys faster than inference latency previously caused missed entries.

The September 4 runbook reports a **30 mm** extraction gate and
`require_image: false` during training. The source constructor defaults are
**40 mm** and `require_image=True`; those are not proof of the station's merged
YAML. Training can fall back to sustained proprioception; strict evaluation
requires an image confirmation and retains a fresh veto. Record these mode
differences when comparing success and entry latency.

The [verifier](../real_robot/artifacts/franka_cable_insert/verifiers.py)
arms seating votes after a sustained insertion-depth dwell: its defaults are
45 ticks, Z at most port Z +1 mm, within 50 mm XY of the calibrated port centre.
It compares the attempt-entry image with live wrist images, requiring two
successful verdicts with a differently worded confirmation prompt. In the
historical code, `not_done` resets the count while `cannot_tell`/parse noise
preserves it. Being aligned at the port mouth is not a seat; keeping the gripper
closed does not invalidate a seat.
The arm continues moving during ordinary voting. Training then corroborates
the provisional seat from the **uncropped home view** after release and retreat.

The old implementation retains provisional success as `success_unconfirmed`
after prolonged home-lane uncertainty. Preserve that distinction when auditing
its replay; it is not a confirmed success. For new reward authoring, follow
the current human-feedback contract and leave unknown outcomes unresolved until
reviewed. Do not silently relabel historical replay. The old release-only
benchmark does not validate every later held/home-view prompt.

## 4. Train on the workstation

Start the services in separate terminals after setting §1's variables.

**T1 — frozen pi0.5-SFT:**

```bash
cd "$FRANKA_OPENPI"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 \
SUBRL_RETURN_EMBED=1 SUBRL_EMBED_WEIGHTS=1,4,1 \
uv run python scripts/serve_policy.py --port=8111 policy:checkpoint \
  --policy.config=pi05_franka_double_cable_100_r6_rawrot_wcrop \
  --policy.dir="$FRANKA_SFT"
```

**T2 — perception:**

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/franka/serve_sam3_hf.py" --port 8114
```

The avantbot perception client also needs its configured VLM lanes for unplug,
seating and start-state decisions. Starting SAM3 alone does not supply those
verdicts. GPU allocation is station-dependent; 0.6 is the recorded launch setting.

**T3 — current PARTS actor/learner and owned replay:**

```bash
"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --replay-url http://127.0.0.1:9102 --port 9101 --device cuda \
  --skill cable_insert_franka --run-name "$FRANKA_RUN" \
  --z-dim 2048 --proprio-dim 10 --action-dim 10 --chunk-len 50 --hidden 512 \
  --utd 15 --batch-size 256 --fixed-std 0.05 \
  --bc-weight 0.5 --bc-fail-weight 0.5 --q-weight 0.15 --pos-frac 0.25 \
  --warmup-episodes 25 --warmup-min 100 \
  --snapshot-dir "$PARTS_ROOT/checkpoints" \
  --replay-journal "$HOME/subrl_runs/$FRANKA_RUN/replay_journal.pkl" \
  --wandb-project subrl-franka-cable
```

`PARTS_RLT_SRC` configures the current replay import; the original Franka run used
`SUBRL_RLT_SRC`. The `SUBRL_RETURN_EMBED`/`SUBRL_EMBED_WEIGHTS` names remain the
published OpenPI compatibility interface.

The same run name, checkpoint path and journal resume that lineage. A new run
does not inherit the original run's 53 seeded successes: without seeding,
the actor returns zero residual until warmup and a learner update. If resuming
an existing checkpoint from `~/Desktop/SubRL`, pass its working path explicitly
with `--ckpt`; changing `PARTS_ROOT` alone does not move or load old weights.
Archive a checkpoint before using it as a writable online continuation target.

**T4 — validated avantbot controller and training loop:**

```bash
cd "$FRANKA_AVANTBOT"
./scripts/launch_single_franka_controller.sh "" "" robotiq
```

After the controller is ready, in the robot-loop terminal:

```bash
cd "$FRANKA_AVANTBOT"
pixi shell -e droid-openpi
python -m avantbot.collect --config policy/franka_subtask_rl_cable_insert
```

Use the workstation's calibrated controller configuration and merged training
session with `rl_client.mode: http`, the physical bound from §2, correct artifact
path and the two service URLs. These commands start physical control.

Training flow (reward finalization depends on the label source):

```text
VLA unplug → selector → RL insertion
  human label or failed attempt → finalize reward → open/re-home
  automatic seat candidate → open/re-home → home vote → finalize reward
Both paths → operator replugs cable → start-state confirmed → VLA
```

For an automatic candidate, release/re-home can precede final reward because
home-view corroboration is part of verification. Ordinary failure/timeout also
re-homes in this Franka recipe. The operator restages the cable during the home
hold; this is not LEGO's in-place table reset and is not a zero-human loop.

Agent controls: **`1` success**, **`0` failure**, **`h` abort**, **`p`
pause/resume**. Recording controls `s`/space/`d` label the recording, separately
from RL reward. Human feedback should be bound to the active attempt exactly
once. Inspect both label sources and any provisional outcomes in the audit.

```bash
curl --fail http://127.0.0.1:9101/healthz
curl --fail http://127.0.0.1:9102/stats
```

Confirm actor updates and replay growth after finalized attempts. The recording
paths are under the avantbot working directory:
`recordings/subtask_rl_cable_insert/session_*/ep*/meta.json`,
`logs/subtask_debug.jsonl`, and `logs/perception_audit/`.

## 5. Evaluate a fixed checkpoint and the baseline

Keep T1's checkpoint, prompt, crop and visual features unchanged. Keep the
perception stack needed by the standalone eval config. Stop the training actor
before reusing port 9101. Choose an actual trained, compatible immutable snapshot;
the published aggregate result does not identify its exact local checkpoint.

```bash
export FRANKA_EVAL_CKPT="/absolute/path/to/cable_insert_franka/snapshot/learner.pt"
test -f "$FRANKA_EVAL_CKPT" || { echo "Set FRANKA_EVAL_CKPT to an existing trained checkpoint"; exit 1; }

"$PARTS_PYTHON" "$PARTS_ROOT/real_robot/services/parts_rl_service.py" \
  --port 9101 --device cuda --no-learner --no-wandb --no-with-replay \
  --skill cable_insert_franka \
  --z-dim 2048 --proprio-dim 10 --action-dim 10 --chunk-len 50 --hidden 512 \
  --ckpt "$FRANKA_EVAL_CKPT"
```

Then, with the calibrated controller running:

```bash
cd "$FRANKA_AVANTBOT"
pixi shell -e droid-openpi
python -m avantbot.collect --config policy/franka_subtask_rl_cable_insert_eval
```

The eval session must use the inference profile, `rl_client.mode: http`,
**`deterministic: true`**, and null collector replay/episode-log URLs.
`--no-learner` alone does not disable request-time exploration. The current service
rejects training `/episode` writes in evaluation.

Evaluation runs **VLA → RL insertion → VLA continuation**, without the training
re-home/restaging cycle between cables. The reported evaluation uses operator
`1`/`0` labels to end each RL attempt and hand back to VLA; label the second
cable's attempt separately. It does not establish a fully automatic eval
verifier. Keep the recording-level outcome distinct from those attempt labels.

For the frozen baseline, use a copy of the same standalone eval session with
`rl_client.mode: dummy` (zero residual) and otherwise identical acquisition,
timing and staging settings. Use a separate output directory. Count full-task
recordings and per-cable attempts separately; report missed entries, unknowns,
discarded trials and timing definitions alongside success fractions.

## 6. Seed replay and improve a new bottleneck with human feedback

The published Franka OpenPI revision includes
[`seed_franka_insert_replay.py`](https://github.com/Destiny000621/openpi/blob/479b38bf79ffd16a6f493dc85d5f6051f1b9c2b7/scripts/seed_franka_insert_replay.py),
[`mine_sft_insert_seeds.py`](https://github.com/Destiny000621/openpi/blob/479b38bf79ffd16a6f493dc85d5f6051f1b9c2b7/scripts/mine_sft_insert_seeds.py)
and [`seed_sft_demo_replay.py`](https://github.com/Destiny000621/openpi/blob/479b38bf79ffd16a6f493dc85d5f6051f1b9c2b7/scripts/seed_sft_demo_replay.py).
They depend on local recordings/data and historical calibration. Review their
segment selection and reward evidence before constructing a **new** journal;
keep the learner stopped while preparing that copy. Recompute features with
the same frozen checkpoint, prompt, camera preprocessing and pooling weights.
Zero-residual base rollouts and reconstructed demonstration corrections are
different sources and should retain that provenance.

For another Franka bottleneck, collect a few clear successes and the specific
base-policy failures first. Include difficult negatives: a still-seated plug
held by the gripper, a partial extraction, a plug aligned outside the socket,
an already occupied neighboring port, and an occluded home view. Give agents
the [task brief and feedback record](parts_agent_runbook.md), then author the
selector/verifier against this station's primitive API. Calibrate fresh
coordinates, width units, dwell times and camera views; the supplied
`selector_bands.json` belongs to the original router placement.

Use human rewards until the new verifier's errors and latency are understood.
Check the effective constructors and one representative transition trace, then
use the authorized supervised robot run. The September 3 offline gate report
is historical; neither that report nor the present documentation update is a
new hardware validation. Keep checkpoint, replay and runtime configuration
hashes with the resulting evidence.

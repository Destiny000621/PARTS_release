# PARTS runtime integrations

The patch bundle below reconstructs the **YAM/limb** integration. For the
validated **Franka FR3 single-arm** workstation, use the separate
[Franka implementation guide](../docs/franka_single_arm_pipeline.md): avantbot
runtime/session files, the published `Franka_single_arm` OpenPI branch, and
pinned cable selector/verifier artifacts. These YAM patches are not Franka
adapters and must not be applied to the Franka checkouts.

These patches reproduce the real-world runtime changes used by PARTS — Policy
Adaptation with RL on Targeted Subtasks. Apply them to the pinned public
dependency revisions below, in fresh checkouts. They include the selected
runtime source, task configurations and focused tests; installation and robot
calibration remain the responsibility of each station.

| Dependency | Published source | Exact patch base | Patch |
|---|---|---|---|
| limb | [Destiny000621/limb-yam, YAM-abc](https://github.com/Destiny000621/limb-yam/tree/YAM-abc) | `66f00750cfd254a9d7cc5558231fc5b2e44a1e8d` | [limb-parts.patch](limb-parts.patch) |
| OpenPI | [Destiny000621/openpi, dsrl_yam](https://github.com/Destiny000621/openpi/tree/dsrl_yam) | `dddce9db5060a5d1800ce916a6e6f013325e47db` | [openpi-parts.patch](openpi-parts.patch) |

Both branch tips were verified with `git ls-remote` when exporting these patches.
The limb source station had additional unpublished commits through
`2e2046e092dca48f7f2f1fc6810bbf872e4b57d7`; the patch includes the selected changes
from the public ancestor as well as the current working tree. That unpublished
revision is not needed to apply the patch.

[manifest.json](manifest.json) records the source revisions, patch hashes,
per-file hashes after applying, excluded paths, licenses and verification
results. No source repository was staged, committed or changed during export.

## Apply to fresh dependency checkouts

Run from your PARTS repository root. The commands create a separate dependency
workspace so an existing robot checkout is not modified.

```bash
PARTS_ROOT="$(pwd)"
PARTS_DEPS="$HOME/parts-deps"
mkdir -p "$PARTS_DEPS"

git clone --branch YAM-abc https://github.com/Destiny000621/limb-yam.git "$PARTS_DEPS/limb"
git -C "$PARTS_DEPS/limb" checkout --detach 66f00750cfd254a9d7cc5558231fc5b2e44a1e8d
git -C "$PARTS_DEPS/limb" apply --check "$PARTS_ROOT/integrations/limb-parts.patch"
git -C "$PARTS_DEPS/limb" apply "$PARTS_ROOT/integrations/limb-parts.patch"

git clone --branch dsrl_yam https://github.com/Destiny000621/openpi.git "$PARTS_DEPS/limb/openpi"
git -C "$PARTS_DEPS/limb/openpi" checkout --detach dddce9db5060a5d1800ce916a6e6f013325e47db
git -C "$PARTS_DEPS/limb/openpi" apply --check "$PARTS_ROOT/integrations/openpi-parts.patch"
git -C "$PARTS_DEPS/limb/openpi" apply "$PARTS_ROOT/integrations/openpi-parts.patch"
```

Review with `git diff` in each checkout. Follow each dependency's installation
instructions for its Python environment and hardware dependencies. These
commands only clone source and apply patches; they do not install packages,
start services, or move a robot.

## Included behavior

The limb patch contains the VLA/RL state machine, active-arm selector, LEGO and
earbud task agents, perception/verifier integration, replay collection, residual
action composition, human reward controls, terminal episode reporting and the
corresponding train/evaluation overlays. It also includes the SFT evaluation
pedal agent required by `collection_eval_SFT.yaml`.

The OpenPI patch contains frozen-policy feature extraction, the shared and
left-wrist-prioritized LEGO embeddings, learned RL-token encoder extraction and
training tools, task configuration entries and serving metadata. Its legacy
`SUBRL_*` environment names remain part of the compatibility interface; changing
a feature representation still requires matching replay/checkpoint contracts.

Source changes to unrelated teleoperation, device drivers, calibration files and
submodules are excluded. No weights, replay journals, recorded images, videos,
logs or credentials are included. The manifest's excluded-path list is an audit
of the source checkout, not a list of files required to run PARTS.

## Adapt the configuration to your station

The patches preserve the actual source rather than silently rewriting paths or
hardware values. Before launching, set `artifacts_dir`, model/checkpoint paths,
replay and recording directories, camera serials, CAN interfaces and service
URLs for your workspace. Placeholder paths such as `/path/to/PARTS`, `/path/to/limb` and
`/path/to/subrl_runs` mark station-specific locations and must be replaced or
overridden on your station. `VIALS_ARTIFACTS_DIR` (named after the
upstream loader) can override the default artifact directory; task overlays have their own
explicit `artifacts_dir` settings.

The public limb baseline's `robot_configs/yam/left.yaml` and `right.yaml` retain
their example gripper endpoints. This export deliberately does not copy the
originating station's calibration edits. Calibrate your actual hardware and
confirm the normalized gripper convention, arm ordering and camera mapping
before executing a configured robot session. Keep credentials in environment
variables or your local secret store, not configuration commits.

Then use the [PARTS agent runbook](../docs/parts_agent_runbook.md) and the task's
documented preflight and training/evaluation commands. Applying a patch is a
source reconstruction check, not a validation of physical behavior.

## Verification and licensing

Each patch passed `git apply --check` against an isolated `git archive` of its
exact base. After applying in that disposable directory, every selected file
matched the source working tree byte for byte. This export ran no robot,
inference, or training workloads.

OpenPI retains its [Apache-2.0 license](licenses/openpi-LICENSE) and
[Gemma terms](licenses/openpi-LICENSE_GEMMA.txt), copied verbatim from the pinned
base. The limb base has no repository-wide license declaration; its vendored
OpenPI client has a separate [Apache-2.0 notice](licenses/limb-openpi-client-NOTICE.md).
Source URLs and notice hashes are recorded in the manifest. PARTS's repository
license does not replace upstream dependency licenses or grant additional rights
to upstream code or model weights.

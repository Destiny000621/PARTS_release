# SubRL to PARTS

As of 2026-09-09, the method is **PARTS — Policy Adaptation with RL on Targeted
Subtasks**, published at [Destiny000621/PARTS_release](https://github.com/Destiny000621/PARTS_release).
The repository focuses on real-world RL. The `simulation/` tree, LIBERO task
adapters, reset/verifier prototypes, media and external simulation symlink are
removed. The real-robot `selector/` analyses and YAM kinematics remain.

## Renamed interfaces

| Current name | Former name (removed in this release) |
|---|---|
| `real_robot/services/parts_rl_service.py` | `subrl_rl_service.py` |
| `PARTSLearner` | `SubRLLearner` |
| `real_robot/services/parts_offline_buffer.py` | `subrl_offline_buffer.py` |
| `real_robot/services/parts_side_contract.py` | `subrl_side_contract.py` |
| `real_robot/services/test_parts_*.py` | `test_subrl_*.py` |
| [PARTS agent runbook](parts_agent_runbook.md) | old new-task playbook |

Imports and launches must use the current names. Checkpoint payloads,
replay schema, action masks, physical-side fields and visual-feature identities
do not change because of the method rename. The default checkpoint library is
resolved relative to the repository, so a fresh clone named `PARTS` works too.

Define `PARTS_ROOT` as the path of your PARTS checkout. Historical run names, `~/subrl_runs`, W&B project IDs, RL-token
filenames and companion embedding flags such as `SUBRL_RETURN_EMBED`,
`SUBRL_LEGO_LEFT_EMBED` and `SUBRL_RLTOKEN` remain exact integration/provenance
identifiers. They are not renamed by search-and-replace. Existing trained data
and services can continue to resolve them.

New prose and maintained launch examples use the PARTS service entry point.
Detailed experiment reports and per-run launch/status files remain local.
Public guides retain reusable commands and contracts; historical experiment
settings are not new-task defaults.

## Repository boundary

This update removes simulation assets owned by this repository. It does not
delete simulation support from separately maintained `openpi`, `openpi-RLT`,
`limb` or `cap-x` dependencies. The real robot uses parts of those repositories;
their independent history and installations remain available.

YAM robot-loop/VLA changes are supplied as versioned companion patches in
[integrations](../integrations/README.md). The validated Franka branch's source,
external avantbot dependencies and current PARTS launch adaptation are documented
in the [Franka guide](franka_single_arm_pipeline.md). Raw recordings, replay and
weights remain local; selected demonstration clips have explicit provenance.
No robot trial or retraining is performed by the rename itself.

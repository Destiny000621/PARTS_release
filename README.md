# PARTS — Policy Adaptation with RL on Targeted Subtasks

**From Pretraining to Proficiency: Real-World Subtask RL for Long-Horizon
Manipulation with Minimal Human Intervention**

[Project website & videos](https://destiny000621.github.io/PARTS/) ·
[Paper](https://arxiv.org/pdf/2609.21788) ·
[Agent runbook](docs/parts_agent_runbook.md) ·
[Training commands](docs/training.md) ·
[Evaluation commands](docs/evaluation.md)

PARTS improves a frozen vision-language-action (VLA) policy by concentrating
real-world reinforcement learning on the subtasks where it fails. The base
policy supplies nominal actions throughout execution; lightweight residual
policies learn bounded corrections during targeted bottlenecks. The base policy
handles the remaining behaviors, and the same learned skill can be reused
whenever its subtask recurs in a long-horizon task.

Humans identify bottlenecks by observing base-policy failures and specify the
subtask boundaries and success criteria. Coding agents develop executable
selectors, verifiers and recovery rules from demonstrations and human feedback.
Language-guided visual perception supplies object and scene evidence;
selectors combine this evidence with robot state and task order to route
control. SAM3 provides promptable segmentation where configured.

<p align="center">
  <img src="assets/parts_architecture.png" alt="PARTS architecture (Figure 2 of the paper)" width="100%">
</p>

*PARTS architecture (Figure 2 of the [paper](https://arxiv.org/pdf/2609.21788)).
**Left:** humans identify bottlenecks from base-policy failures and specify
contracts; coding agents implement selection, verification and reset programs.
**Right:** residual policies correct the frozen base policy. Local rewards and
per-bottleneck replay support online TD3+BC and retraining on all successes plus
a fraction ρ of failures; retrained policies resume online learning. At
evaluation, PARTS switches between the base and residual policies to complete
the full task.*

The learner uses twin critics and behavior-cloning regularization. Offline
retraining selects all successful episodes and a random subset of failed
episodes into a separate buffer, trains fresh candidates, and returns a selected
checkpoint to online collection. Evaluation freezes weights and disables
exploration and replay writes; ending an RL segment returns control to the VLA.

## Real-world tasks

| Task | Platform | Targeted skills | Full-task behavior |
|---|---|---|---|
| LEGO sorting | Bimanual YAM | Right-arm and left-arm grasping, with separate policies and replay | Repeatedly grasp and sort ten pieces into color containers |
| Earbud assembly | Bimanual YAM | Case preparation → first insertion → second insertion | Sequential RL0 → RL1 → RL2 with VLA between stages |
| Cable unplug→insert | Single-arm Franka FR3 | Cable insertion after extraction | Unplug one cable and insert it into the destination router |

LEGO sorting tests repeated skill reuse over a long horizon. Its pi0.5-SFT
demonstrations come from an online dataset with larger pieces; smaller physical
LEGOs create a grasp-width mismatch. The repository supports both gripper-only
and seven-channel selected-arm residuals, with separate replay/checkpoint
contracts. See the [website](https://destiny000621.github.io/PARTS/) and
[paper](https://arxiv.org/abs/2609.21788) for the complete experiments and videos.

### Human involvement

The reported PARTS experiments use no corrective human actions or manual policy
handoffs during RL rollouts. Setup feedback, reward checks and scene resets
are separate forms of human involvement:

| Task | Reward labeling | Reset between training attempts |
|---|---|---|
| LEGO | Automatic verifier | Automatic return/release to the table after success; retry after a missed grasp |
| Earbuds | Verifier with human checks | Human restaging |
| Cable | Automatic verifier | Human restaging |

The supplied development recipes also support human reward labels for validating
new selectors and verifiers. A timeout, policy handoff or uncertain image does
not establish success. Training recovery is task-specific; full-task evaluation
continues the task instead of performing a training reset.

### Franka FR3 results — cable unplug→insert

Each method was evaluated over 20 one-cable trials. Completion times are means
over successful trials, measured from recording start to final cable release.
RL comparisons use matched **active RL rollout robot time**, excluding physical
resets, waiting for reward labels and RL update time.

| Policy | Full-task success | Mean successful-trial completion time |
|---|---:|---:|
| pi0.5-SFT | 50% (10/20) | 35.8 s |
| DSRL | 65% (13/20) | 21.0 s |
| EXPO-FT | 20% (4/20) | 41.1 s |
| RLT | 70% (14/20) | 24.0 s |
| **PARTS** | **95% (19/20)** | **20.1 s** |

These are the author-reported aggregates on the
[project website](https://destiny000621.github.io/PARTS/#completion-time),
not statistics recomputed from the example videos. See the
[Franka implementation guide](docs/franka_single_arm_pipeline.md).

## What this release contains

| Component | Where |
|---|---|
| Online residual RL loop: actor/learner service with twin critics and BC regularization, replay service | [`parts_rl_service.py`](real_robot/services/parts_rl_service.py), [`serve_replay.py`](real_robot/services/serve_replay.py) · [training commands](docs/training.md) |
| Success-reweighted retraining: build a new replay from all successes plus a sampled fraction of failures, train fresh candidates offline | [`parts_offline_buffer.py`](real_robot/services/parts_offline_buffer.py) · [offline training](docs/offline_training.md) |
| Evaluation protocol: frozen weights, no exploration or replay writes, control returns to the VLA after each RL segment | [evaluation commands](docs/evaluation.md) |
| Task artifacts: selectors, verifiers, reset and recovery primitives for the three paper tasks | [`real_robot/artifacts/`](real_robot/artifacts) (`lego_grasp`, `earbud_case`, `earbud_insert`, `franka_cable_insert`) |
| Coding-agent authoring of artifacts from demonstrations and human feedback | [`coding_agent/`](coding_agent) · [agent runbook](docs/parts_agent_runbook.md) |
| YAM runtime and frozen-VLA integration as patches on pinned public commits | [`integrations/`](integrations/README.md) |

Model weights, replay journals, raw recordings and run logs are not distributed.

## Getting started

| Goal | Guide |
|---|---|
| Understand the method and contracts | [Method](docs/parts_method.md) |
| Add a new bottleneck with human feedback | [Agent runbook](docs/parts_agent_runbook.md) · [Agent skill](coding_agent/skills/parts-real-world-rl/SKILL.md) |
| Install the YAM runtime/VLA integration | [Companion repositories and pinned patches](integrations/README.md) |
| Start or resume online RL | [General training commands](docs/training.md) |
| Evaluate selected checkpoints | [General evaluation commands](docs/evaluation.md) |
| Train and evaluate LEGO grasping | [Gripper-only pipeline](docs/lego_grasp_pipeline.md) · [Seven-action variant](docs/lego_arm7_pipeline.md) |
| Train and evaluate the earbud sequence | [Earbud pipeline](docs/earbud_chain_pipeline.md) |
| Implement PARTS on a Franka workstation | [Franka pipeline](docs/franka_single_arm_pipeline.md) |
| Curate replay and retrain offline | [Replay and offline training](docs/offline_training.md) |
| Run actors, learners and replay services | [Service guide](real_robot/services/SERVICES.md) |

```bash
git clone https://github.com/Destiny000621/PARTS_release.git
cd PARTS_release
export PARTS_ROOT="$PWD"
# Use the Python environment installed for the robot/RL services.
python real_robot/services/parts_rl_service.py --help
```

PARTS is a multi-repository robot system, not a standalone hardware driver.
YAM uses `limb`, OpenPI, the `openpi-RLT` replay storage and `cap-x` perception.
Franka uses the avantbot workstation runtime and its OpenPI adapter. Follow the
platform guide for dependencies, camera mappings, calibration and model assets.
Some station files and checkpoints are not distributed; the guides identify
these requirements. Adapt example paths before running on a different station.

Keep each policy and replay consistent in physical arm, subtask, visual features,
action units/mask/bounds, predicted chunk length and executed prefix. Equal tensor
dimensions alone do not make checkpoints or replay interchangeable.

## Repository layout

```text
PARTS_release/
├── coding_agent/       # artifact authoring, feedback and reusable agent skill
├── real_robot/
│   ├── services/       # shared actor/learner and replay; earbud/, lego/, franka/ task tools
│   ├── artifacts/      # task selectors, verifiers and reset primitives
│   └── tasks/          # task authoring contracts
├── integrations/       # pinned YAM companion patches and license notices
├── docs/               # method, agent runbook, training/evaluation and task pipelines
└── assets/             # README figure
```

Checkpoints are written to `checkpoints/` at run time; that directory is not
tracked.

This repository contains real-world RL code. The previous method name, SubRL,
remains only in data and integration identifiers such as `~/subrl_runs`, W&B
project names and the `SUBRL_*` flags read by the integration patches; see
[migration notes](docs/parts_migration.md). The YAM integration patch keeps the
upstream `limb` loader name `vials_artifacts`, which the LEGO and earbud tasks
use to load their artifacts; the vials task itself is not part of this release.
Credentials must come from environment variables or a local secret store;
see [credential handling](SECURITY.md).

## Citation

```bibtex
@misc{su2026pretrainingproficiencyrealworldsubtask,
  title={From Pretraining to Proficiency: Real-World Subtask RL for Long-Horizon Manipulation with Minimal Human Intervention},
  author={Sichang Su and Benjamin Yang and Zhiyun Deng and Boyuan Liang and Yip Fun Yeung and Zelin Wang and Lingfeng Sun},
  year={2026},
  eprint={2609.21788},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.21788},
}
```

## License

[MIT](LICENSE). Companion dependencies and model weights retain their own licenses.

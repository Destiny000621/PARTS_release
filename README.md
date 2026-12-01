# From Pretraining to Proficiency: Real-World Subtask RL for Long-Horizon Manipulation with Minimal Human Intervention

### PARTS: <ins>P</ins>olicy <ins>A</ins>daptation with <ins>R</ins>L on <ins>T</ins>argeted <ins>S</ins>ubtasks

[Sichang Su](https://destiny000621.github.io/)<sup>1,\*</sup>, Benjamin Yang<sup>2</sup>, Zhiyun Deng<sup>1</sup>, Boyuan Liang<sup>3</sup>, Yip Fun Yeung<sup>2</sup>, Zelin Wang<sup>2</sup>, [Lingfeng Sun](https://lingfeng.moe/)<sup>2,\*</sup>

<sup>1</sup> The University of Texas at Austin &nbsp; <sup>2</sup> Autel US &nbsp; <sup>3</sup> UC Berkeley &nbsp; <sup>\*</sup> Corresponding authors

<div align="center">
  <a href="https://destiny000621.github.io/PARTS/" target="_blank">
    <img alt="Website" src="https://img.shields.io/badge/Website-Visit-blue?style=for-the-badge&logo=googlechrome&logoColor=white" />
  </a>
  <a href="https://arxiv.org/pdf/2609.21788" target="_blank">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-red?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" />
  </a>
  <a href="https://arxiv.org/abs/2609.21788" target="_blank">
    <img alt="arXiv" src="https://img.shields.io/badge/arXiv-2609.21788-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" />
  </a>
  <br>
  <a href="https://huggingface.co/collections/Sichang0621/parts" target="_blank">
    <img alt="Hugging Face" src="https://img.shields.io/badge/HuggingFace-Checkpoints%20%26%20Datasets-yellow?style=for-the-badge&logo=huggingface&logoColor=yellow" />
  </a>
  <a href="docs/" target="_blank">
    <img alt="Docs" src="https://img.shields.io/badge/Docs-Read-green?style=for-the-badge&logo=readthedocs&logoColor=white" />
  </a>
</div>

<br>

<p align="center">
  <img src="assets/parts_overview.png" alt="PARTS overview" width="100%">
</p>

<hr>

<p align="center">
  <a href="#loudspeaker-news">News</a> |
  <a href="#rocket-about-parts">About</a> |
  <a href="#bar_chart-results">Results</a> |
  <a href="#package-what-this-release-contains">Release Contents</a> <br>
  <a href="#wrench-installation">Installation</a> |
  <a href="#rocket-quick-start">Quick Start</a> |
  <a href="#robot-tasks-and-guides">Tasks &amp; Guides</a> |
  <a href="#license">License</a> |
  <a href="#acknowledgement">Acknowledgement</a> |
  <a href="#citation">Citation</a>
</p>

This is the official implementation of _"From Pretraining to Proficiency: Real-World Subtask RL for Long-Horizon Manipulation with Minimal Human Intervention"_.

If you find PARTS useful, please consider giving the repository a star :star:.

## :loudspeaker: News

* [2026/11/30] Code released: the online residual RL loop, success-reweighted retraining, evaluation protocol and task artifacts. The π0.5-SFT checkpoints and their LeRobot v2.1 training sets are in the [Hugging Face collection](https://huggingface.co/collections/Sichang0621/parts).
* [2026/09/18] Paper posted on [arXiv](https://arxiv.org/abs/2609.21788).

## :rocket: About PARTS

A pretrained robot foundation policy often executes most of a long-horizon task yet
repeatedly fails at a few critical subtasks. **PARTS** concentrates real-world RL on
those bottlenecks and leaves the rest of the task to the frozen policy.

How does it work?
👉 The frozen **π0.5-SFT** base policy supplies nominal actions throughout execution.
👉 At each **bottleneck subtask**, a small **bounded residual policy** corrects those actions.
👉 Agent-written **selectors** decide when a residual is active, and **success verifiers** give it a sparse **0/1 local reward**.
👉 Training combines **online TD3+BC** with **success-reweighted retraining** (all successes plus a fraction ρ of failures), and each retrained residual is redeployed to collect more experience.

🧩 **Key ideas**

- ✅ Practice only where the base policy fails, with local rewards and local resets instead of full-task restarts
- ✅ Humans identify bottlenecks and specify contracts; coding agents implement the selection, verification and reset programs
- ✅ No corrective human actions or policy handoffs during RL rollouts
- ✅ The same residual is reused whenever its subtask recurs, for example for every brick in LEGO sorting

<p align="center">
  <img src="assets/parts_architecture.png" alt="PARTS architecture (Figure 2 of the paper)" width="100%">
</p>

<p align="center"><em>
PARTS architecture (Figure 2 of the paper). Left: humans identify bottlenecks from base-policy failures and
specify contracts; coding agents implement selection, verification and reset programs. Right: residual policies
correct the frozen base policy; local rewards and per-bottleneck replay support online TD3+BC and retraining.
At evaluation, PARTS switches between the base and residual policies to complete the full task.
</em></p>

Learn more on the 🔗 [project website](https://destiny000621.github.io/PARTS/) or in the [paper](https://arxiv.org/pdf/2609.21788).

## :bar_chart: Results

Full-task evaluation over 20 episodes per method (Fig. 4 of the paper). All RL methods start from the same
π0.5-SFT policy and receive the same RL robot-rollout time, excluding physical resets and update pauses.

| Task | Platform | Metric (%) | π0.5-SFT | DSRL | EXPO-FT | RLT | **PARTS** |
|---|---|---|---:|---:|---:|---:|---:|
| Earbud insertion | Bimanual YAM | Full-task success | 10 | 15 | 0 | 0 | **40** |
| LEGO sorting (10 bricks) | Bimanual YAM | Progress score | 54 | 44.5 | 48 | 50 | **82** |
| Cable unplug & insert | Single-arm Franka FR3 | Full-task success | 50 | 65 | 20 | 70 | **95** |

Averaged over the two YAM tasks, PARTS raises the score from 32% to 61%; on Franka, from 50% to 95%.
Each task used tens of minutes of real-world RL rollouts on average.

<details>
<summary><b>Franka cable task: success and completion time</b></summary>

Completion times are means over successful trials, measured from recording start to final cable release.

| Policy | Full-task success | Mean successful-trial completion time |
|---|---:|---:|
| π0.5-SFT | 50% (10/20) | 35.8 s |
| DSRL | 65% (13/20) | 21.0 s |
| EXPO-FT | 20% (4/20) | 41.1 s |
| RLT | 70% (14/20) | 24.0 s |
| **PARTS** | **95% (19/20)** | **20.1 s** |

These are the author-reported aggregates on the
[project website](https://destiny000621.github.io/PARTS/#completion-time).
</details>

<details>
<summary><b>Human involvement during RL data collection</b></summary>

The reported PARTS experiments use no corrective human actions or manual policy handoffs during RL
rollouts. Setup feedback, reward checks and scene resets are separate forms of human involvement:

| Task | Reward labeling | Reset between training attempts |
|---|---|---|
| LEGO | Automatic verifier | Automatic return/release to the table after success; retry after a missed grasp |
| Earbuds | Verifier with human checks | Human restaging |
| Cable | Automatic verifier | Human restaging |

The development recipes also support human reward labels for validating new selectors and verifiers.
A timeout, policy handoff or uncertain image does not establish success.
</details>

## :package: What this release contains

| Component | Where |
|---|---|
| Online residual RL loop: actor/learner with twin critics and BC regularization, plus the replay service | [`parts_rl_service.py`](real_robot/services/parts_rl_service.py), [`serve_replay.py`](real_robot/services/serve_replay.py) · [training commands](docs/training.md) |
| Success-reweighted retraining: a new replay from all successes plus a sampled fraction of failures, trained offline into fresh candidates | [`parts_offline_buffer.py`](real_robot/services/parts_offline_buffer.py) · [offline training](docs/offline_training.md) |
| Evaluation protocol: frozen weights, no exploration or replay writes, control returns to the VLA after each RL segment | [evaluation commands](docs/evaluation.md) |
| Task artifacts: selectors, verifiers, reset and recovery primitives for the three paper tasks | [`real_robot/artifacts/`](real_robot/artifacts) |
| Task-specific services: stage launchers, verifier servers, migrations and config checks | [`real_robot/services/`](real_robot/services/SERVICES.md) (`earbud/`, `lego/`, `franka/`) |
| Coding-agent authoring of artifacts from demonstrations and human feedback | [`coding_agent/`](coding_agent) · [agent runbook](docs/parts_agent_runbook.md) |
| YAM runtime and frozen-VLA integration, as patches on pinned public commits | [`integrations/`](integrations/README.md) |

Replay journals, raw recordings and run logs are not distributed. Residual-policy checkpoints stay local;
the π0.5-SFT base-policy checkpoints and their LeRobot v2.1 training sets are in the
[PARTS collection on Hugging Face](https://huggingface.co/collections/Sichang0621/parts).

## :wrench: Installation

PARTS is a multi-repository real-robot system, not a standalone hardware driver.

| Platform | Setup |
|---|---|
| Bimanual YAM (earbuds, LEGO) | Apply the pinned patches to [`limb-yam`](https://github.com/Destiny000621/limb-yam) and [`openpi`](https://github.com/Destiny000621/openpi) as described in [`integrations/README.md`](integrations/README.md); replay storage comes from [`openpi-RLT`](https://github.com/Yyshadow/openpi-RLT) |
| Single-arm Franka FR3 (cable) | Follow the [Franka guide](docs/franka_single_arm_pipeline.md): avantbot runtime, the `Franka_single_arm` OpenPI branch and the included cable artifacts |

Each station supplies its own camera mappings, calibration and model paths. Adapt the example paths in
the guides before running on a different station.

## :rocket: Quick Start

```bash
git clone https://github.com/Destiny000621/PARTS_release.git
cd PARTS_release
export PARTS_ROOT="$PWD"
export PARTS_RLT_SRC=/absolute/path/to/openpi-RLT/rlt_online_rl/src
# Use the Python environment installed for the robot/RL services.
python real_robot/services/parts_rl_service.py --help
```

Then follow the [training commands](docs/training.md) in order:

1. Configure the environment and the policy contract, and start the frozen VLA and perception services from your task guide.
2. Start a new learner, or resume a run, with one actor/learner per bottleneck.
3. Check the services, then start the robot collector.
4. Optionally retrain offline on a success-reweighted replay ([offline training](docs/offline_training.md)).
5. Evaluate fixed checkpoints on the full task ([evaluation commands](docs/evaluation.md)).

Keep each policy and replay consistent in physical arm, subtask, visual features, action
units/mask/bounds, predicted chunk length and executed prefix. Equal tensor dimensions alone do not make
checkpoints or replay interchangeable.

## :robot: Tasks and Guides

| Goal | Guide |
|---|---|
| Understand the method and contracts | [Method](docs/parts_method.md) |
| Add a new bottleneck with human feedback | [Agent runbook](docs/parts_agent_runbook.md) · [Agent skill](coding_agent/skills/parts-real-world-rl/SKILL.md) |
| Train and evaluate LEGO grasping | [Gripper-only pipeline](docs/lego_grasp_pipeline.md) · [Seven-action variant](docs/lego_arm7_pipeline.md) |
| Train and evaluate the earbud sequence | [Earbud pipeline](docs/earbud_chain_pipeline.md) |
| Implement PARTS on a Franka workstation | [Franka pipeline](docs/franka_single_arm_pipeline.md) |
| Curate replay and retrain offline | [Replay and offline training](docs/offline_training.md) |
| Run actors, learners and replay services | [Service guide](real_robot/services/SERVICES.md) |

<details>
<summary><b>Repository layout</b></summary>

```text
PARTS_release/
├── coding_agent/       # artifact authoring, feedback and reusable agent skill
├── real_robot/
│   ├── services/       # shared actor/learner and replay; earbud/, lego/, franka/ task tools
│   ├── artifacts/      # task selectors, verifiers and reset primitives
│   └── tasks/          # task authoring contracts
├── integrations/       # pinned YAM companion patches and license notices
├── docs/               # method, agent runbook, training/evaluation and task pipelines
└── assets/             # README figures
```

Checkpoints are written to `checkpoints/` at run time; that directory is not tracked.

The previous method name, SubRL, remains only in data and integration identifiers such as
`~/subrl_runs`, W&B project names and the `SUBRL_*` flags read by the integration patches; see the
[migration notes](docs/parts_migration.md). The YAM integration patch keeps the upstream `limb` loader name
`vials_artifacts`, which the LEGO and earbud tasks use to load their artifacts. Credentials must come
from environment variables or a local secret store; see [credential handling](SECURITY.md).
</details>

## License

This repository is released under the [MIT license](LICENSE). Companion dependencies, datasets and
model weights keep their own licenses; see [`integrations/`](integrations/README.md) for the retained
notices.

## Acknowledgement

PARTS builds on several open-source projects and datasets:

- [OpenPI](https://github.com/Physical-Intelligence/openpi): the π0.5 vision-language-action model and its fine-tuning and serving code.
- [limb](https://github.com/TToTMooN/limb): the YAM robot runtime that our integration patches extend.
- [openpi-RLT](https://github.com/Yyshadow/openpi-RLT): the replay storage used by our learner.
- [ABC-130k](https://huggingface.co/datasets/XDOF/ABC-130k): the public bimanual YAM teleoperation dataset behind our YAM base policies.
- [LeRobot](https://github.com/huggingface/lerobot): the dataset format of our SFT training sets.

## Citation

```bibtex
@article{su2026pretraining,
  title={From Pretraining to Proficiency: Real-World Subtask RL for Long-Horizon Manipulation with Minimal Human Intervention},
  author={Su, Sichang and Yang, Benjamin and Deng, Zhiyun and Liang, Boyuan and Yeung, Yip Fun and Wang, Zelin and Sun, Lingfeng},
  journal={arXiv preprint arXiv:2609.21788},
  year={2026}
}
```

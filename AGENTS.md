# PARTS repository guide

PARTS means Policy Adaptation with RL on Targeted Subtasks. Start with
[README.md](README.md). For new robot bottlenecks, selector/verifier authoring,
human-feedback iteration, replay curation or training/evaluation setup, read
[the PARTS skill](coding_agent/skills/parts-real-world-rl/SKILL.md) and its linked
[runbook](docs/parts_agent_runbook.md).

The user’s current task contract and feedback take precedence over dated task
plans. Preserve the physical side, visual-feature identity, action mask/units,
chunk execution contract and replay lineage unless the requested change modifies
them explicitly. Historical SubRL identifiers remain only where data or the integration patches
use them (`~/subrl_runs`, W&B projects, `SUBRL_*` flags); use PARTS names for
new prose and service entry points.

The robot runtime and frozen VLA integration live in companion repositories;
see [integrations](integrations/README.md). This repository contains real-world
RL code. Do not reintroduce a simulation dependency into the launch path.

Keep weights, raw recordings, replay journals, credentials and runtime logs local.
Use focused checks appropriate to the change and report what was actually
verified. Preserve existing user authorization; generating an artifact or reading
service status is separate from commanding hardware motion.

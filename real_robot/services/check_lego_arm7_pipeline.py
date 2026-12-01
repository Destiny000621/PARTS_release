"""Read-only preflight for RL1_7/right and RL2_7/left LEGO training/evaluation.

Run with limb/.venv/bin/python; --mode evaluation selects full-task evaluation.
Add --services after both matching arm7 services start.
Only configuration, disconnected verifier constructors and optional HTTP
metadata are inspected. No robot, camera or GPU inference is started.
"""
import argparse
import pathlib
import sys

from check_lego_pipeline import LIMB, ROOT, PROMPT, config, get_service, require
from check_lego_dual_pipeline import (
    DUAL_TARGET, SKILL_TARGET, LEFT_VISUAL_FEATURE, check_verifier_constructors,
)

CONFIGS = (
    "yam_subtask_rl_lego_grasp_auto.yaml", "rl_collection_lego.yaml",
    "yam_subtask_rl_lego_dual.yaml", "lego_grasp_dual_train.yaml",
    "lego_grasp_dual_arm7_train.yaml",
)
EVAL_CONFIGS = (
    "yam_subtask_rl_lego_eval.yaml", "yam_subtask_rl_lego_dual.yaml",
    "lego_grasp_dual_eval.yaml", "lego_grasp_dual_arm7_eval.yaml",
)
RUNS = {"right": "lego_rl1_7_online_20260908", "left": "lego_rl2_7_online_20260908"}
SKILLS = {"right": "rl1_7_grasp_right", "left": "rl2_7_grasp_left"}
PORTS = {"right": (9211, 9212), "left": (9221, 9222)}
ACTION_MASK = [1] * 7
JOINT_BOUND = 0.02


def check_config(cfg, mode="training"):
    a = cfg["agent"]
    training = mode == "training"
    require(a["_target_"] == DUAL_TARGET and a["left_skill"]["_target_"] == SKILL_TARGET,
            "arm7 requires the dual LEGO agent and left skill")
    require(a.get("residual_action_mode") == "arm7", "arm7 residual mode is not enabled")
    require(a["bound"] == ([JOINT_BOUND] * 6 + [0.0]) * 2
            and a["rl_gripper_residual_bound"] == 0.50
            and a["mask_inactive_residuals"] is True,
            "arm7 requires six 0.02-rad joint bounds per arm and gripper bound 0.50")
    require(a["single_arm_grasp_only"] is True and a["right_grasp_only"] is False
            and a["controlled_indices"] == list(range(7, 14)) and a["rl_proprio"] == "right"
            and a["left_skill"]["side"] == "left" and set(a["fk"]["sides"]) == {"left", "right"},
            "arm7 requires shared motion selection with explicit physical arm ownership")
    require(a["vla"]["action_horizon"] == a["chunk_len"] == 50
            and a["vla"]["execution_horizon"] == (25 if training else 50)
            and a["rl_execution_horizon"] == 25
            and a["vla"]["async_inference"] is False and a["transition_stride"] == 2,
            f"arm7 {mode} requires H50, VLA E{25 if training else 50}, RL E25 and stride 2")
    require(a["vla"]["obs_transform"]["prompt"] == PROMPT
            and cfg["collection"]["task_instruction"] == PROMPT,
            "arm7 must retain the frozen LEGO policy task")
    require(a["machine"]["profile"] == ("training" if training else "inference")
            and a["grasp_only"] is training and a["pedal_reward_labels"] is training
            and a["human_reward_only"] is training and a["human_reset_only"] is False
            and a["rl_timeout_s"] == 20.0 and a["gripper_open_cmd"] == 1.0,
            f"arm7 {mode}: reward, reset or grasp/full-task mode mismatch")
    if training:
        require(a["reset_on_success_only"] is True
                and a.get("eval_grasp_control", False) is False,
                "arm7 training must retain the human-labeled success-only place-back loop")
        require(a["phase_trigger"]["pause_resume_key"] == "KEY_A"
                and a["phase_trigger"]["correction_key"] == "KEY_B",
                "human labels must retain L pedal success / R pedal failure")
    else:
        require(a.get("eval_grasp_control") is True
                and a["eval_gripper_residual_step"] == 0.02 and a["eval_lift_handoff_s"] == 1.0
                and a["vla_replan_after_rl"] is False and a["human_from_vla"] is False
                and a["rl_entry_replan"] is False
                and a["rl_reentry_cooldown_steps"] == a["rl_reentry_cooldown_fail_steps"] == 0,
                "arm7 evaluation must hand grasp stages to VLA carry/release and allow repeated arm entries")
    # The final overlay may change residual ownership, scales, noise and routes.
    # Entry, reward/reset semantics, base-policy inputs and timing must match
    # the corresponding existing pipeline for this separate action-space experiment.
    baseline = config(*(CONFIGS if training else EVAL_CONFIGS)[:-1])["agent"]
    for name in ("vla", "machine", "phase_trigger", "motion_selector"):
        require(a.get(name) == baseline.get(name), f"arm7 changed inherited {name}")
    out_dirs = []
    for side, skill in (("right", a), ("left", a["left_skill"])):
        old_skill = baseline if side == "right" else baseline["left_skill"]
        for name in ("selector", "verifiers", "reset_policy"):
            require(skill[name] == old_skill[name], f"{side}: arm7 changed inherited {name}")
            require(skill[name]["side"] == side, f"{side}: {name} has the wrong physical side")
        require(skill["skill_label"] == SKILLS[side], f"{side}: wrong arm7 skill label")
        actor_port, replay_port = PORTS[side]
        client, collector = skill["rl_client"], skill["collector"]
        feature = LEFT_VISUAL_FEATURE if side == "left" else None
        require(client["action_dim"] == 7 and client["mode"] == "http"
                and client["deterministic"] is (not training)
                and client["gripper_exploration_std"] == (0.01 if training else None)
                and client["joint_exploration_std"] == (0.05 if training else None),
                f"{side}: arm7 {mode} actor deterministic/noise mode mismatch")
        require(skill["verifiers"]["human_reward_only"] is training,
                f"{side}: verifier reward mode must match {mode}")
        components = (("actor", client), ("collector", collector)) if training else (("actor", client),)
        for name, component in components:
            require(component["action_mask"] == ACTION_MASK
                    and component["control_side"] == side
                    and component.get("visual_feature") == feature
                    and component["execute_steps"] == 25,
                    f"{side}: {name} action mask, physical side, feature or execution identity mismatch")
        require(client["url"] == f"http://127.0.0.1:{actor_port}/infer",
                f"{side}: arm7 actor must use its separate port")
        if training:
            require(collector["push_url"] == f"http://127.0.0.1:{replay_port}/extend"
                    and collector["episode_log_url"] == f"http://127.0.0.1:{actor_port}/episode",
                    f"{side}: arm7 replay and episode metrics must use their separate ports")
            require(collector["out_dir"] == f"recordings/subtask_rl_lego_dual_arm7_train_{side}",
                    f"{side}: arm7 collector must have a separate output directory")
            out_dirs.append(collector["out_dir"])
        else:
            require(collector is None, f"{side}: evaluation must disable replay and episode collectors")
    require(len(set(out_dirs)) == (2 if training else 0), "arm7 collector routes mismatch")
    recording_dir = "subrl_lego_dual_arm7" if training else "eval_lego_dual_arm7"
    require(cfg["collection"]["recorder"]["base_dir"] == f"recordings/{recording_dir}",
            "arm7 robot recording must have a separate output directory")
    check_verifier_constructors(f"arm7 {mode}", cfg)


def check_services(run_names, mode="training", checkpoints=None):
    training = mode == "training"
    for side in ("right", "left"):
        actor_port, replay_port = PORTS[side]
        actor = get_service(f"http://127.0.0.1:{actor_port}/healthz", f"{side} arm7 actor",
                            f"Start the {side} arm7 {'online learner' if training else 'frozen evaluation actor'}",
                            as_json=True)
        replay = None
        if training:
            replay = get_service(f"http://127.0.0.1:{replay_port}/stats", f"{side} arm7 replay",
                                 "Keep the matching arm7 learner and replay child running", as_json=True)
        feature = LEFT_VISUAL_FEATURE if side == "left" else None
        services = (("actor", actor), ("replay", replay)) if training else (("actor", actor),)
        for name, service in services:
            require(service.get("control_side") == side
                    and service.get("visual_feature") == feature
                    and service.get("execute_steps") == 25
                    and service.get("action_mask") == ACTION_MASK,
                    f"{side} {name}: action mask, side, feature or execution identity mismatch")
            require(service.get("require_action_mask") is True,
                    f"{side} {name}: arm7 must reject payloads without explicit action-mask identity")
        for key, value in dict(chunk_len=50, action_dim=7, z_dim=2048, proprio_dim=7, hidden=512).items():
            require(actor.get(key) == value, f"{side} actor: expected {key}={value}")
        require(actor.get("learner_enabled") is training and actor.get("skill") == SKILLS[side],
                f"{side} actor: expected the matching arm7 {mode} actor")
        if not training:
            require(actor.get("updates", 0) > 0, f"{side}: evaluation requires a trained checkpoint")
            checkpoint = pathlib.Path(actor.get("checkpoint") or "")
            require(checkpoint.is_file(), f"{side}: evaluation checkpoint is missing: {checkpoint}")
            expected = (checkpoints or {}).get(side)
            if expected:
                require(checkpoint.resolve() == pathlib.Path(expected).expanduser().resolve(),
                        f"{side}: actor is not serving requested checkpoint {expected}")
            else:
                library = ROOT / "SubRL-VLA/checkpoints" / SKILLS[side]
                require(checkpoint.resolve().is_relative_to(library.resolve()),
                        f"{side}: evaluation checkpoint must be in its arm7 checkpoint library {library}")
            continue
        require(actor.get("run_name") == run_names[side],
                f"{side} actor: expected the matching arm7 online run")
        journal = pathlib.Path.home() / "subrl_runs" / run_names[side] / "replay_journal.pkl"
        checkpoint = ROOT / "SubRL-VLA/checkpoints" / SKILLS[side] / f"{run_names[side]}_learner.pt"
        require(pathlib.Path(actor.get("replay_journal", "")).resolve() == journal.resolve()
                and pathlib.Path(replay.get("journal_path", "")).resolve() == journal.resolve(),
                f"{side}: actor/replay must both use {journal}")
        require(pathlib.Path(actor.get("checkpoint", "")).resolve() == checkpoint.resolve(),
                f"{side}: actor must use its separate arm7 checkpoint {checkpoint}")
        for path in (journal, checkpoint):
            require(path.is_file(), f"{side}: required arm7 file missing: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("training", "evaluation"), default="training")
    parser.add_argument("--services", action="store_true", help="read actor metadata; training also checks replay")
    parser.add_argument("--right-run-name", default=RUNS["right"])
    parser.add_argument("--left-run-name", default=RUNS["left"])
    parser.add_argument("--right-ckpt", help="expected right evaluation checkpoint path")
    parser.add_argument("--left-ckpt", help="expected left evaluation checkpoint path")
    args = parser.parse_args()
    require(args.right_run_name != args.left_run_name, "arm7 runs must have separate identities")
    require(args.mode == "evaluation" or not (args.right_ckpt or args.left_ckpt),
            "--right-ckpt/--left-ckpt are evaluation-only options")
    check_config(config(*(CONFIGS if args.mode == "training" else EVAL_CONFIGS)), args.mode)
    detail = ("H50/E25, human rewards and separate routes" if args.mode == "training" else
              "VLA H50/E50, RL H50/E25, deterministic full-task handoff and no replay writes")
    print(f"PASS arm7 {args.mode}: sides, seven active actions, bounds/noise, {detail}")
    for path in (LIMB / "openpi/scripts/serve_policy.py",
                 ROOT / "cap-x/capx/serving/launch_sam3_server.py",
                 pathlib.Path.home() / ".cache/openpi/hf/pi05_yam_abc_sort_legos_18k/params"):
        require(path.exists(), f"Required local path missing: {path}")
    print("PASS local SFT/SAM3 scripts and frozen LEGO checkpoint")
    if args.services:
        check_services({"right": args.right_run_name, "left": args.left_run_name}, args.mode,
                       {"right": args.right_ckpt, "left": args.left_ckpt})
        print(f"PASS arm7 {args.mode} services: actor and checkpoint identities"
              + (", separate replay journals" if args.mode == "training" else ", learners disabled"))
    print("Checks passed. No robot motion or policy inference commanded.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyError, TypeError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        sys.exit(1)

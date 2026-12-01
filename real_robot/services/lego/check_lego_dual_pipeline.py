"""Read-only checks for two arm-local LEGO grasp actors; never starts hardware.

Run with limb/.venv/bin/python. --services smoke checks SFT metadata and SAM3;
training/evaluation also check the two explicitly side-bound actors.
"""
import argparse
import pathlib
import sys

from check_lego_pipeline import (
    LIMB, ROOT, PROMPT, config, require, get_service,
    check_gripper_contract, check_actor_mask,
)

DUAL_TARGET = "limb.agents.policy_learning.subtask.dual_arm_lego_agent.DualArmLegoGraspAgent"
SKILL_TARGET = "limb.agents.policy_learning.subtask.dual_arm_lego_agent.LegoArmSkill"
RIGHT_RUN = "lego_rl1_off4500_online_20260908"
LEFT_RUN = "lego_rl2_off3000_online_20260908"
LEFT_VISUAL_FEATURE = "lego_left_wrist80_head20_v1"
LEFT_REGION = [0.22, 0.35, -0.20, -0.13]
LEFT_PLACE_REGION = [0.22, 0.35, -0.24, -0.13]
LEFT_HUMAN_VIEWING_REGION = [[0.22, 0.39, -0.20, -0.13], [0.30, 0.39, 0.01, 0.11]]
RIGHT_PLACE_REGION = [[0.17, 0.43, -0.21, 0.29], [0.43, 0.55, -0.17, 0.10]]
PORTS = {"right": (9101, 9102), "left": (9111, 9112)}


def merged_modes():
    training = ("yam_subtask_rl_lego_grasp_auto.yaml", "rl_collection_lego.yaml",
                "yam_subtask_rl_lego_dual.yaml")
    return {
        "train": config(*training, "lego_grasp_dual_train.yaml"),
        "smoke": config(*training, "lego_grasp_dual_smoke.yaml"),
        "eval": config("yam_subtask_rl_lego_eval.yaml", "yam_subtask_rl_lego_dual.yaml",
                       "lego_grasp_dual_eval.yaml"),
    }


def check_verifier_constructors(mode, cfg):
    """Instantiate the actual verifier subtree with perception disconnected.

    YAML equality alone missed an invalid automatic rearm/close combination.
    No camera, robot or detector service is constructed or queried here.
    """
    if str(LIMB) not in sys.path:
        sys.path.insert(0, str(LIMB))
    from limb.envs.configs.instantiate import instantiate

    a = cfg["agent"]
    for side, skill in (("right", a), ("left", a["left_skill"])):
        verifier_cfg = dict(skill["verifiers"], detector=None)
        try:
            instantiate(verifier_cfg)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{mode}/{side}: verifier initialization failed: {exc}") from exc


def check_mode(mode, cfg):
    a = cfg["agent"]
    manual = mode in ("train", "smoke")
    require(a["_target_"] == DUAL_TARGET and a["left_skill"]["_target_"] == SKILL_TARGET,
            f"{mode}: expected the dual LEGO agent and left skill")
    require(a["skill_label"] == "rl1_grasp_right"
            and a["left_skill"]["skill_label"] == "rl2_grasp_left"
            and a["left_skill"]["side"] == "left",
            f"{mode}: grasp skill labels or left side changed")
    require(a.get("single_arm_grasp_only") is True and a.get("right_grasp_only") is False,
            f"{mode}: arm motion selection must own both grasp skills")
    require(set(a["fk"]["sides"]) == {"left", "right"}, f"{mode}: both arms require FK")
    require(a["vla"]["obs_transform"]["prompt"] == PROMPT
            and cfg["collection"]["task_instruction"] == PROMPT, f"{mode}: wrong LEGO task")
    obs = a["vla"]["obs_transform"]
    require(obs["state_keys"] == ["left-joint_pos", "left-gripper_pos",
                                   "right-joint_pos", "right-gripper_pos"]
            and obs["image_keys"] == {
                "cam_high": "head_camera-images-rgb",
                "cam_left_wrist": "left_wrist_camera-images-rgb",
                "cam_right_wrist": "right_wrist_camera-images-rgb"},
            f"{mode}: keep the frozen SFT's physical bimanual state and three camera inputs")
    vla_execute = 25 if manual else 50
    require(a["vla"]["async_inference"] is False and a["vla"]["action_horizon"] == 50
            and a["vla"]["execution_horizon"] == vla_execute and a["chunk_len"] == 50
            and a["rl_execution_horizon"] == 25 and a["transition_stride"] == 2,
            f"{mode}: predict H/C50, VLA executes {vla_execute}, RL executes25, stride2 arm-local replay")
    check_gripper_contract(a, mode)
    require(a["rl_entry_replan"] is False and a["rl_timeout_s"] == 20.0,
            f"{mode}: preserve approach chunks and the 20-second attempt limit")
    require(a["machine"]["profile"] == ("training" if manual else "inference")
            and a.get("grasp_only") is manual
            and a.get("pedal_reward_labels") is manual
            and a.get("human_reward_only") is manual,
            f"{mode}: expected {'human labels and grasp-only motion' if manual else 'automatic full-task evaluation'}")
    if manual:
        require(a.get("eval_grasp_control", False) is False,
                f"{mode}: evaluation handoff must not replace human labels or training reset")
        require(a["reset_on_success_only"] is True and a["human_reset_only"] is False
                and a["grasp_verify_timeout_s"] == 3.0,
                f"{mode}: human success alone may trigger automatic place-back")
        require(a["phase_trigger"]["pause_resume_key"] == "KEY_A"
                and a["phase_trigger"]["correction_key"] == "KEY_B",
                f"{mode}: L pedal must label success; R pedal must label failure")
    else:
        require(a.get("eval_grasp_control") is True
                and a.get("eval_gripper_residual_step") == 0.02
                and a.get("eval_lift_handoff_s") == 1.0,
                "eval: stabilize the gripper and hand completed lift stages back to VLA")
        require(a["vla_replan_after_rl"] is False
                and a["human_from_vla"] is False
                and a["rl_reentry_cooldown_steps"] == 0
                and a["rl_reentry_cooldown_fail_steps"] == 0,
                "eval: continue VLA carry/bin chunks and allow the next arm's eligible grasp")

    out_dirs = []
    for side, skill in (("right", a), ("left", a["left_skill"])):
        actor_port, replay_port = PORTS[side]
        client, collector = skill["rl_client"], skill["collector"]
        selector, verifier, reset = skill["selector"], skill["verifiers"], skill["reset_policy"]
        require(client["control_side"] == side and client["action_dim"] == 7,
                f"{mode}/{side}: actor must use its own explicit physical side and 7-D context")
        require(client.get("execute_steps") == 25,
                f"{mode}/{side}: actor request must identify 25-step execution")
        feature = LEFT_VISUAL_FEATURE if side == "left" else None
        require(client.get("visual_feature") == feature,
                f"{mode}/{side}: wrong actor visual feature identity; left requires wrist80/head20")
        require(client["url"] == f"http://127.0.0.1:{actor_port}/infer"
                and client["mode"] == ("dummy" if mode == "smoke" else "http")
                and client["deterministic"] is (mode == "eval"),
                f"{mode}/{side}: actor route, zero-residual smoke or exploration mode mismatch")
        require(client.get("gripper_exploration_std") == (0.01 if mode == "train" else None),
                f"{mode}/{side}: dual training requires collection-only gripper noise std 0.01")
        if mode == "eval":
            require(collector is None, f"eval/{side}: collectors must be disabled")
        else:
            require(collector is not None and collector["control_side"] == side,
                    f"{mode}/{side}: collector must stamp the physical side")
            require(collector.get("visual_feature") == feature,
                    f"{mode}/{side}: collector must stamp the actor's visual feature identity")
            require(collector.get("execute_steps") == 25,
                    f"{mode}/{side}: collector must stamp 25-step execution identity")
            out_dirs.append(collector["out_dir"])
            expected_push = f"http://127.0.0.1:{replay_port}/extend" if mode == "train" else None
            expected_episode = f"http://127.0.0.1:{actor_port}/episode" if mode == "train" else None
            require(collector["push_url"] == expected_push
                    and collector["episode_log_url"] == expected_episode,
                    f"{mode}/{side}: replay and episode metrics must stay on the matching learner")
        require(selector["side"] == verifier["side"] == reset["side"] == side,
                f"{mode}/{side}: selector, verifier and reset must use the physical skill arm")
        require(selector["class_name"] == "LegoGraspSelector"
                and selector["require_other_arm_open"] is False and selector["strict_wrist"] is True,
                f"{mode}/{side}: wrist entry must use motion ownership")
        require(selector.get("enforce_region") is False and selector.get("region") is None,
                f"{mode}/{side}: neither arm has an XY pickup restriction")
        require(selector["pre_grasp_width"] == 0.45
                and selector["approach_z_min"] == 0.0
                and selector["stand_veto"] is True,
                f"{mode}/{side}: training and evaluation admit partial reopening at 0.45 "
                "and entry down to table height; bin veto remains active")
        require(verifier["class_name"] == "LegoGraspVerifiers"
                and verifier["human_reward_only"] is manual
                and verifier["reopen_width"] == (0.45 if manual else 0.60)
                and verifier["success_image_confirm"] is True
                and verifier["stable_hold_s"] >= 1.0
                and verifier["held_sample_max_age_s"] == 1.5,
                f"{mode}/{side}: human reopening must match admission; automatic reward "
                "requires separate 0.60 rearm hysteresis and a one-second image hold")
        require(reset["class_name"] == "LegoGraspReset"
                and reset["place_in_place"] is True and reset["noop_when_empty"] is True
                and reset.get("place_region") == (
                    None if manual else LEFT_PLACE_REGION if side == "left" else RIGHT_PLACE_REGION)
                and reset["orientation_mode"] == "entry" and reset["gripper_open_cmd"] == 1.0,
                f"{mode}/{side}: successful reset must lower/release in place; "
                "human training disables the reset XY region, evaluation retains its region")
        for component in (selector, verifier, reset):
            detector = component["detector"]
            require(detector == a["verifiers"]["detector"] and detector["backend"] == "sam3_lego",
                    f"{mode}/{side}: share the same SAM3 backend and lane settings")
            require(0 < detector["lane_throttles"]["left_wrist_camera"] <= 1.0
                    and 0 < detector["lane_throttles"]["right_wrist_camera"] <= 1.0,
                    f"{mode}/{side}: neither wrist may retain the old eight-second throttle")
    require(len(out_dirs) == len(set(out_dirs)), f"{mode}: arm collectors must have distinct directories")
    left = a["left_skill"]
    require(left["selector"]["head_fallback"] is True
            and left["selector"].get("region") is None
            and left["verifiers"]["viewing_region"] == (LEFT_HUMAN_VIEWING_REGION if manual else LEFT_REGION)
            and left["selector"]["bin_guard_xy"] == [0.43, -0.40]
            and all(left[key]["table_z"] == 0.130 for key in ("selector", "verifiers", "reset_policy")),
            f"{mode}: wrong left viewing/bin/table geometry or pickup restriction")
    check_verifier_constructors(mode, cfg)


def check_actor(actor, side, mode):
    for key, value in dict(chunk_len=50, action_dim=7, z_dim=2048, proprio_dim=7, hidden=512).items():
        require(actor.get(key) == value, f"{side} actor {key}: expected {value}, got {actor.get(key)}")
    check_actor_mask(actor)
    require(actor.get("control_side") == side,
            f"{side} actor physical side mismatch; launch with --control-side {side}")
    require(actor.get("visual_feature") == (LEFT_VISUAL_FEATURE if side == "left" else None),
            f"{side} actor visual feature mismatch; left requires --visual-feature {LEFT_VISUAL_FEATURE}")
    require(actor.get("execute_steps") == 25,
            f"{side} actor execution mismatch; launch with --execute-steps 25")
    if mode == "evaluation":
        require(actor.get("learner_enabled") is False and actor.get("updates", 0) > 0,
                f"{side} evaluation requires a trained matching-side checkpoint and --no-learner")
    else:
        require(actor.get("learner_enabled") is True, f"{side} training learner is disabled")


def get_sft_metadata():
    """Read the server's unsolicited handshake only; never request inference."""
    import msgpack
    from websockets.sync.client import connect

    try:
        with connect("ws://127.0.0.1:8111", compression=None, max_size=8 * 1024 * 1024,
                     open_timeout=5, close_timeout=1) as websocket:
            metadata = msgpack.unpackb(websocket.recv(timeout=5), raw=False)
    except Exception as exc:
        raise RuntimeError(f"Frozen SFT metadata handshake failed: {exc}") from None
    return metadata


def check_sft_metadata(metadata):
    require(isinstance(metadata, dict)
            and metadata.get("image_embedding_left_contract") == LEFT_VISUAL_FEATURE,
            "Frozen SFT lacks the weighted-left feature contract. Restart terminal A with "
            "SUBRL_RETURN_EMBED=1 SUBRL_LEGO_LEFT_EMBED=1 and SUBRL_RLTOKEN unset")


def check_services(mode, right_run_name=RIGHT_RUN, left_run_name=LEFT_RUN):
    get_service("http://127.0.0.1:8111/healthz", "Frozen LEGO policy", "Start the frozen SFT server")
    check_sft_metadata(get_sft_metadata())
    sam = get_service("http://127.0.0.1:8114/openapi.json", "SAM3", "Start the SAM3 server", as_json=True)
    require("/segment" in sam["paths"], "wrong SAM3 service on 8114")
    require("min_score" in sam.get("components", {}).get("schemas", {})
            .get("SegmentRequest", {}).get("properties", {}),
            "SAM3 lacks server-side mask filtering. Restart terminal B with the updated "
            "cap-x/capx/serving/launch_sam3_server.py; keep both learners running")
    if mode == "smoke":
        return
    for side, run_name in (("right", right_run_name), ("left", left_run_name)):
        actor_port, replay_port = PORTS[side]
        actor = get_service(f"http://127.0.0.1:{actor_port}/healthz", f"{side} actor",
                            f"Start the {side} learner with --control-side {side}", as_json=True)
        check_actor(actor, side, mode)
        if mode == "training":
            replay = get_service(f"http://127.0.0.1:{replay_port}/stats", f"{side} replay",
                                 f"Keep the {side} learner and its replay child running", as_json=True)
            require(replay.get("control_side") == side, f"{side} replay physical side mismatch")
            require(replay.get("visual_feature") == (LEFT_VISUAL_FEATURE if side == "left" else None),
                    f"{side} replay visual feature mismatch")
            require(replay.get("execute_steps") == 25, f"{side} replay execution identity mismatch")
            want = pathlib.Path.home() / "subrl_runs" / run_name / "replay_journal.pkl"
            require(pathlib.Path(replay.get("journal_path", "")).resolve() == want.resolve(),
                    f"{side} replay belongs to a different run; expected {want}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--services", choices=("smoke", "training", "evaluation"))
    parser.add_argument("--right-run-name", default=RIGHT_RUN)
    parser.add_argument("--left-run-name", default=LEFT_RUN)
    args = parser.parse_args()
    require(args.right_run_name != args.left_run_name, "left and right need separate run identities")
    for mode, cfg in merged_modes().items():
        check_mode(mode, cfg)
        print(f"PASS dual {mode}: physical sides, gripper-only actions, rewards, camera/geometry and routes")
    for path in (LIMB / "openpi/scripts/serve_policy.py",
                 ROOT / "cap-x/capx/serving/launch_sam3_server.py",
                 pathlib.Path.home() / ".cache/openpi/hf/pi05_yam_abc_sort_legos_18k/params"):
        require(path.exists(), f"Required local path missing: {path}")
    print("PASS local SFT/SAM3 scripts and frozen LEGO checkpoint")
    if args.services:
        check_services(args.services, args.right_run_name, args.left_run_name)
        detail = "SFT weighted-left metadata and SAM3" if args.services == "smoke" else "SFT metadata and actor/replay identity"
        print(f"PASS dual {args.services}: {detail} (no inference or motion commanded)")
    print("Checks passed. Validate motion selection and table place-back in the first supervised training episodes or an optional smoke run.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        sys.exit(1)

"""Read-only LEGO launch checks; never instantiates cameras or robot drivers.

Run with limb/.venv/bin/python. Add --services training|evaluation after startup.
"""
import argparse
import json
import pathlib
import sys
import urllib.error
import urllib.request

from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).resolve().parents[3]
LIMB = ROOT / "limb"
PROMPT = "sort the legos into containers by color"
GRIPPER_ACTION_MASK = [0, 0, 0, 0, 0, 0, 1]
HUMAN_REWARD_RUN = "lego_gripper_human_v4_20260907"


def check_gripper_contract(agent, mode):
    require(agent["rl_proprio"] == "right"
            and agent["controlled_indices"] == list(range(7, 14))
            and agent["rl_client"]["action_dim"] == 7,
            f"{mode}: keep the right-arm 7-D actor/reference contract")
    require(agent.get("bound") == [0.0] * 14,
            f"{mode}: joint residuals must be zero; only the right gripper may change")
    require(agent.get("mask_inactive_residuals") is True,
            f"{mode}: replay must record zero for disabled joint residuals")
    require(agent["rl_gripper_residual_bound"] == 0.50,
            f"{mode}: expected the gripper-only residual bound 0.50")
    require(agent["vla"]["action_transform"]["gripper_clip"] == [0.0, 1.0]
            and agent["gripper_open_cmd"] == 1.0,
            f"{mode}: gripper commands must use normalized [0, 1] limits")


def check_actor_mask(actor):
    require(actor.get("action_mask") == GRIPPER_ACTION_MASK,
            "actor action mask mismatch: restart the gripper-only learner with "
            "--action-mask 0,0,0,0,0,0,1; old v2 checkpoints/replay are incompatible")


def check_reward_contract(agent, mode):
    manual = mode in ("train", "smoke")
    require(bool(agent.get("pedal_reward_labels", False)) is manual
            and bool(agent.get("human_reward_only", False)) is manual
            and bool(agent["verifiers"].get("human_reward_only", False)) is manual,
            f"{mode}: expected {'human-only RL1 labels' if manual else 'automatic evaluation labels'}")
    if manual:
        require(agent["machine"]["profile"] == "training"
                and agent.get("human_reset_only") is False,
                f"{mode}: human rewards require the success-only automatic place-back loop")
        require(agent["phase_trigger"]["pause_resume_key"] == "KEY_A"
                and agent["phase_trigger"]["correction_key"] == "KEY_B",
                f"{mode}: expected L pedal success and R pedal failure")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def config(*names):
    return OmegaConf.to_container(OmegaConf.merge(*[
        OmegaConf.load(LIMB / "configs" / name) for name in names]), resolve=True)


def get_service(url, name, hint, *, as_json=False):
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = response.read()
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"{name} unavailable at {url}: {exc}. {hint}") from None
    if as_json:
        try:
            return json.loads(body)
        except (ValueError, UnicodeError):
            raise RuntimeError(f"{name} returned invalid JSON at {url}") from None
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--services", choices=("training", "evaluation"))
    parser.add_argument("--run-name", default=HUMAN_REWARD_RUN)
    args = parser.parse_args()
    base = ("yam_subtask_rl_lego_grasp_auto.yaml", "rl_collection_lego.yaml")
    modes = {
        "train": config(*base, "lego_grasp_train.yaml"),
        "smoke": config(*base, "lego_grasp_smoke.yaml"),
        "eval": config("yam_subtask_rl_lego_eval.yaml"),
        "baseline": config("yam_subtask_rl_lego_eval.yaml", "lego_eval_baseline.yaml"),
    }
    for mode, cfg in modes.items():
        a = cfg["agent"]
        require(a["vla"]["obs_transform"]["prompt"] == PROMPT, f"{mode}: wrong policy prompt")
        require(cfg["collection"]["task_instruction"] == PROMPT, f"{mode}: wrong recorded task")
        require(a["vla"]["async_inference"] is False, f"{mode}: LEGO needs full sync chunks")
        require(a["chunk_len"] == 25 and a["vla"]["action_horizon"] == 50, f"{mode}: chunk mismatch")
        check_gripper_contract(a, mode)
        check_reward_contract(a, mode)
        require(a["rl_entry_replan"] is False, f"{mode}: grasp entry must preserve its chunk")
        require(a["rl_timeout_s"] == 20.0, f"{mode}: RL1 needs a 20-second elapsed-time limit")
        require(a["verifiers"]["success_image_confirm"] is True,
                f"{mode}: automatic verifier compatibility requires held images")
        require(a["verifiers"]["class_name"] == "LegoGraspVerifiers", f"{mode}: wrong verifier")
        require(a["verifiers"]["reopen_width"] == 0.60, f"{mode}: partial reopening must arm a fresh grasp")
        require(a["verifiers"]["stable_hold_s"] >= 1.0
                and a["verifiers"]["held_sample_max_age_s"] == 1.5,
                f"{mode}: success needs at least one second of fresh post-lift held images")
        require(a["selector"]["require_other_arm_open"] is True
                and a["selector"]["pre_grasp_width"] == 0.60
                and a["selector"]["other_arm_open_width"] == 0.60,
                f"{mode}: RL1 must select right-arm grasps and exclude left-arm holds")
        expected = "http" if mode in ("train", "eval") else "dummy"
        require(a["rl_client"]["mode"] == expected, f"{mode}: expected {expected} client")
        if mode == "train":
            require(a["transition_stride"] == 2, "training requires stride-2 replay")
            require(a["collector"]["push_url"] == "http://127.0.0.1:9102/extend", "training replay disabled")
            require(a["rl_client"]["deterministic"] is False, "training exploration disabled")
        else:
            require(a["collector"]["push_url"] is None and a["collector"]["episode_log_url"] is None,
                    f"{mode}: must not write training replay or learner metrics")
        if mode in ("train", "smoke"):
            require(a["reset_on_success_only"] is True, f"{mode}: failed grasps must skip reset")
            require(a["grasp_only"] is True, f"{mode}: training must stop before carry/bin actions")
            require(a["right_grasp_only"] is True, f"{mode}: left-only activity must stay outside RL1")
            require(a["grasp_verify_timeout_s"] == 3.0, f"{mode}: verification hold must be bounded")
            r = a["reset_policy"]
            require(r["place_in_place"] and r["noop_when_empty"] and r["orientation_mode"] == "entry",
                    f"{mode}: in-place reset settings missing")
        else:
            require(a["machine"]["profile"] == "inference" and a["vla_replan_after_rl"] is False,
                    f"{mode}: full-task VLA continuation missing")
            require(a["rl_client"]["deterministic"] is True, f"{mode}: evaluation noise enabled")
        print(f"PASS {mode}: config merge, task, action/reward contracts, reset and data routing")
    sft = config("collection_eval_SFT.yaml", "lego_eval_sft.yaml")
    require(sft["agent"]["inner_policy"]["obs_transform"]["prompt"] == PROMPT
            and sft["collection"]["task_instruction"] == PROMPT, "SFT baseline is not LEGO")
    print("PASS standalone SFT LEGO overlay")
    for path in (LIMB / "openpi/scripts/serve_policy.py",
                 ROOT / "cap-x/capx/serving/launch_sam3_server.py",
                 pathlib.Path.home() / ".cache/openpi/hf/pi05_yam_abc_sort_legos_18k/params"):
        require(path.exists(), f"Required local path missing: {path}")
    print("PASS local serving scripts and frozen LEGO checkpoint")
    if args.services:
        get_service("http://127.0.0.1:8111/healthz", "Frozen LEGO policy",
                    "Start terminal A and keep it running")
        sam = get_service("http://127.0.0.1:8114/openapi.json", "SAM3",
                          "Start terminal B and keep it running", as_json=True)
        require("/segment" in sam["paths"], "wrong SAM3 service on 8114")
        actor = get_service("http://127.0.0.1:9101/healthz", "SubRL actor",
                            "Start terminal C and keep it running; run this check in a separate "
                            "terminal. Ctrl-C stops the actor and its replay child. "
                            "Training warmup waits for robot data", as_json=True)
        for key, val in dict(chunk_len=25, action_dim=7, z_dim=2048, proprio_dim=7, hidden=512).items():
            require(actor.get(key) == val, f"actor {key}: expected {val}, got {actor.get(key)}")
        check_actor_mask(actor)
        if args.services == "evaluation":
            require(actor.get("learner_enabled") is False and actor.get("updates", 0) > 0,
                    "evaluation requires a trained actor with --no-learner")
        else:
            require(actor.get("learner_enabled") is True, "training learner is disabled")
            replay = get_service("http://127.0.0.1:9102/stats", "SubRL replay",
                                 "Terminal C starts replay automatically; check its startup output "
                                 "and ~/subrl_runs/replay.log", as_json=True)
            want = pathlib.Path.home() / "subrl_runs" / args.run_name / "replay_journal.pkl"
            require(pathlib.Path(replay.get("journal_path", "")).resolve() == want.resolve(),
                    f"replay belongs to a different run; expected {want}")
        print(f"PASS {args.services} service health and actor/replay identity (no motion commanded)")
    print("Checks passed. Human RL1 labels and success-only place-back still need the robot smoke test.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        sys.exit(1)

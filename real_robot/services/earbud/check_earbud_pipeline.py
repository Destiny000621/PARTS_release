"""Read-only checks for the ordered RL0 -> RL1 -> RL2 earbud pipeline.

Run with limb/.venv/bin/python. Static checks never construct hardware. Optional
--services training|evaluation only reads health and replay identity endpoints;
it neither requests policy inference nor starts or stops any service.
"""

import argparse
import hashlib
import pathlib
import sys

_LEGO_DIR = pathlib.Path(__file__).resolve().parents[1] / "lego"  # shared config checks
if str(_LEGO_DIR) not in sys.path:
    sys.path.insert(0, str(_LEGO_DIR))

from check_lego_pipeline import ROOT, config, get_service, require
from serve_earbud_stage import (RUNS_ROOT, DEFAULT_RUN_NAMES, INSERTION_MASK,
                              check_contract, identity, replay_contract, STAGES as LAUNCH_STAGES)

PROMPT = "insert the wireless bluetooth earbuds into the charging case"
AGENT_TARGET = "limb.agents.policy_learning.subtask.earbud_chain_agent.EarbudChainAgent"
STAGES = {
    "rl0": {"prefix": "pre_", "skill": "earbud_case_bimanual", "label": "rl0_earbud_case",
            "action_dim": 14, "actor_port": 9121, "replay_port": 9122,
            "selector": "EarbudCaseSelector", "verifier": "EarbudCaseVerifiers",
            "legacy_run": "earbud_case_v1"},
    "rl1": {"prefix": "aux_", "skill": "earbud_insert_right", "label": "rl1_earbud_insert",
            "action_dim": 7, "actor_port": 9123, "replay_port": 9124,
            "selector": "EarbudInsertSelector", "verifier": "EarbudInsertVerifiers",
            "legacy_run": "earbud_insert_v6"},
    "rl2": {"prefix": "", "skill": "earbud_insert2_right", "label": "rl2_earbud_insert2",
            "action_dim": 7, "actor_port": 9125, "replay_port": 9126,
            "selector": "EarbudInsertSelector", "verifier": "EarbudInsertVerifiers",
            "legacy_run": "earbud_insert2_v1"},
}
RUN_NAMES = dict(DEFAULT_RUN_NAMES)
EVAL_CHECKPOINTS = {
    stage: (ROOT / "SubRL-VLA/checkpoints" / spec["skill"] / f"{spec['legacy_run']}_learner.pt"
            if stage == "rl0" else RUNS_ROOT / RUN_NAMES[stage] / "learner.pt")
    for stage, spec in STAGES.items()
}
LEGACY_IDENTITY_FIELDS = ("control_side", "visual_feature", "execute_steps")
SFT_PORT = 8121
RL_TOKEN = ROOT / "SubRL-VLA/checkpoints/rl_token_earbud_v2.npz"
SFT_CONFIG = "pi05_yam_abc_earbuds"
SFT_CHECKPOINT = pathlib.Path.home() / ".cache/openpi/hf/pi05_yam_earbuds_teleop_15k"


def merged_modes():
    base = ("yam_subtask_rl_earbud_chain3.yaml", "rl_collection_earbuds.yaml")
    return {mode: config(*base, f"earbud_chain_{mode}.yaml") for mode in ("train", "eval")}


def check_legacy_identity(value, source):
    for field in LEGACY_IDENTITY_FIELDS:
        require(value.get(field) is None,
                f"{source}: {field} must remain unset for the existing earbud checkpoints/replay")


def check_mode(mode, cfg):
    require(mode in ("train", "eval"), f"Unknown earbud mode: {mode}")
    a = cfg["agent"]
    training = mode == "train"
    expected_log_dir = ("recordings/subrl_earbud_chain_train_events" if training else
                        "recordings/eval_earbud_chain_events")
    require(a.get("chain_log_dir") == expected_log_dir,
            f"{mode}: preserve independent stage/cycle event logs in {expected_log_dir}")
    require(a["_target_"] == AGENT_TARGET,
            f"{mode}: use EarbudChainAgent for explicit RL0 -> RL1 -> RL2 ordering")
    require(a.get("chain_training") is training
            and a.get("full_task_training") is training
            and a.get("pedal_reward_labels") is training,
            f"{mode}: chain training, replay and human-reward modes disagree")
    require(a["machine"]["profile"] == "inference",
            f"{mode}: full-task training and evaluation require RL -> VLA mode edges")
    require(a.get("pre_gates_chain") is True and a.get("aux_first") is True
            and a.get("aux_success_gates_primary") is True,
            f"{mode}: preserve RL0 -> RL1 -> RL2 stage ordering")
    require(a.get("primary_success_to_vla") is True and a.get("vla_replan_after_rl") is False,
            f"{mode}: complete RL2 and preserve the VLA continuation between stages")
    require(a["chunk_len"] == 25 and a.get("rl_execution_horizon") == 10
            and a["transition_stride"] == 2 and a["rl_proprio"] == "both",
            f"{mode}: require C25 prediction/replay, execution10, stride2 and both-arm proprioception")
    require(a["controlled_indices"] == list(range(7, 14))
            and a["pre_controlled_indices"] == list(range(14)),
            f"{mode}: RL0 is bimanual; RL1/RL2 control the right arm")
    vla = a["vla"]
    require(vla["client"]["host"] == "127.0.0.1" and vla["client"]["port"] == SFT_PORT,
            f"{mode}: use the dedicated earbud SFT endpoint on {SFT_PORT}")
    require(vla["async_inference"] is False and vla["action_horizon"] == 50
            and vla["execution_horizon"] == 35 and vla["expose_rl_features"] is True,
            f"{mode}: require synchronous VLA H50/execution35 with RL features")
    obs = vla["obs_transform"]
    require(obs["prompt"] == PROMPT and cfg["collection"]["task_instruction"] == PROMPT,
            f"{mode}: both policy and recording must use the earbud task prompt")
    require(obs["state_keys"] == ["left-joint_pos", "left-gripper_pos",
                                   "right-joint_pos", "right-gripper_pos"]
            and obs["image_keys"] == {
                "cam_high": "head_camera-images-rgb",
                "cam_left_wrist": "left_wrist_camera-images-rgb",
                "cam_right_wrist": "right_wrist_camera-images-rgb"},
            f"{mode}: keep the frozen SFT's physical arm ordering and all three cameras")
    if training:
        require(a.get("chain_eval_advance_on_end", False) is False,
                "train: preserve human labels; advance-on-end belongs to evaluation")
        require(a["phase_trigger"]["pause_resume_key"] == "KEY_A"
                and a["phase_trigger"]["correction_key"] == "KEY_B",
                "train: L pedal labels success and R pedal labels failure for the active stage")
    else:
        require(a.get("chain_eval_advance_on_end") is True,
                "eval: canonical operator-supervised evaluation must advance on each stage end")
        cooldown = a.get("rl_reentry_cooldown_fail_steps")
        require(type(cooldown) is int and cooldown == 150,
                "eval: retained strict-mode retry delay must be 150 control ticks")
        wait = a.get("chain_verdict_timeout_steps")
        require(type(wait) is int and wait > 0,
                "eval: legacy compatibility field must remain a positive tick count")
        seconds = a.get("chain_verdict_timeout_s")
        require(type(seconds) in (int, float) and seconds == 30.0,
                "eval: retained strict-mode verification requires the 30-second wall-clock deadline")
        for key in ("pre_verifiers", "aux_verifiers", "verifiers"):
            require(a[key].get("confirm_after_timeout") is True,
                    f"eval: {key} must allow visual confirmation after motion timeout")

    outputs = []
    for stage, spec in STAGES.items():
        prefix = spec["prefix"]
        source = f"{mode}/{stage}"
        client = a[f"{prefix}rl_client"]
        require(a[f"{prefix}skill_label"] == spec["label"], f"{source}: wrong stage label")
        require(a[f"{prefix}selector"]["class_name"] == spec["selector"]
                and a[f"{prefix}verifiers"]["class_name"] == spec["verifier"],
                f"{source}: wrong stage selector or verifier")
        require(client["action_dim"] == spec["action_dim"] and client["mode"] == "http"
                and client["url"] == f"http://127.0.0.1:{spec['actor_port']}/infer"
                and client["deterministic"] is (not training)
                and client.get("gripper_exploration_std") is None,
                f"{source}: use the matching actor, dimensions and mode-specific exploration")
        check_legacy_identity(client, f"{source} client")
        expected_wire_mask = None if stage == "rl0" else INSERTION_MASK
        require(client.get("action_mask") == expected_wire_mask,
                f"{source}: insertion clients must explicitly disable the gripper coordinate")
        collector = a.get(f"{prefix}collector")
        if not training:
            require(collector is None, f"{source}: evaluation must disable the entire collector")
            continue
        require(isinstance(collector, dict), f"{source}: training needs its own collector")
        check_legacy_identity(collector, f"{source} collector")
        require(collector.get("action_mask") == expected_wire_mask,
                f"{source}: insertion collectors must stamp the joint-only action mask")
        require(collector.get("push_url") == f"http://127.0.0.1:{spec['replay_port']}/extend"
                and collector.get("episode_log_url") == f"http://127.0.0.1:{spec['actor_port']}/episode",
                f"{source}: replay and episode metrics must go to this stage's learner")
        require(bool(collector.get("out_dir")), f"{source}: collector needs a recording directory")
        outputs.append(pathlib.Path(collector["out_dir"]).expanduser().resolve())
    require(len(outputs) == len(set(outputs)), f"{mode}: each stage needs a distinct recording directory")
    require(a["aux_verifiers"]["detector"]["align_slot"] == "left"
            and a["verifiers"]["detector"]["align_slot"] == "right",
            f"{mode}: RL1 verifies the first/left slot and RL2 the second/right slot")
    require(a["aux_selector"].get("allow_width_fallback") is False
            and a["selector"].get("allow_width_fallback") is False,
            f"{mode}: RL1/RL2 entry requires held-image evidence; width-only fallback is disabled")


def check_actor(actor, stage, mode, run_name, checkpoint=None):
    spec = STAGES[stage]
    for key, expected in dict(chunk_len=25, action_dim=spec["action_dim"], z_dim=2048,
                              proprio_dim=14, hidden=512).items():
        require(actor.get(key) == expected,
                f"{stage} actor {key}: expected {expected}, got {actor.get(key)}")
    check_legacy_identity(actor, f"{stage} actor")
    expected_mask = identity(LAUNCH_STAGES[stage])["action_mask"]
    require(actor.get("action_mask") == expected_mask,
            f"{stage}: actor action mask must match the executed residual coordinates {expected_mask}")
    if stage != "rl0":
        require(actor.get("require_action_mask") is True,
                f"{stage}: corrected insertion actor requires --require-action-mask")
    require(actor.get("skill") == spec["skill"],
            f"{stage}: actor skill mismatch; same-shaped RL1/RL2 are not interchangeable")
    require(bool(actor.get("checkpoint")), f"{stage}: actor must advertise its checkpoint path")
    if checkpoint is not None:
        require(pathlib.Path(actor["checkpoint"]).expanduser().resolve()
                == pathlib.Path(checkpoint).expanduser().resolve(),
                f"{stage}: actor is not serving the selected checkpoint {checkpoint}")
    if mode == "evaluation":
        require(actor.get("learner_enabled") is False and actor.get("updates", 0) > 0,
                f"{stage}: evaluation requires trained weights and --no-learner")
    else:
        require(actor.get("learner_enabled") is True, f"{stage}: training learner is disabled")
        require(actor.get("run_name") == run_name, f"{stage}: training actor belongs to a different run")


def get_sft_metadata():
    """Read only the unsolicited metadata handshake; do not request inference."""
    import msgpack
    from websockets.sync.client import connect

    try:
        with connect(f"ws://127.0.0.1:{SFT_PORT}", compression=None, max_size=8 * 1024 * 1024,
                     open_timeout=5, close_timeout=1) as websocket:
            return msgpack.unpackb(websocket.recv(timeout=5), raw=False)
    except Exception as exc:
        raise RuntimeError(f"Frozen earbud SFT metadata handshake failed: {exc}") from None


def check_sft_metadata(metadata):
    require(isinstance(metadata, dict) and metadata.get("policy_config") == SFT_CONFIG,
            f"Earbud SFT must serve policy config {SFT_CONFIG}")
    require(pathlib.Path(metadata.get("policy_checkpoint", "")).expanduser().resolve()
            == SFT_CHECKPOINT.resolve(), f"Earbud SFT must serve the selected checkpoint {SFT_CHECKPOINT}")
    require(isinstance(metadata, dict) and metadata.get("image_embedding_contract") == "rl_token",
            "Earbud SFT must export RL-token features; mean pooling and LEGO left features are incompatible")
    require(pathlib.Path(metadata.get("rl_token_path", "")).expanduser().resolve() == RL_TOKEN.resolve(),
            f"Earbud SFT must load the documented v2 encoder: {RL_TOKEN}")
    require(RL_TOKEN.is_file(), f"Missing local v2 encoder: {RL_TOKEN}")
    expected = hashlib.sha256(RL_TOKEN.read_bytes()).hexdigest()
    require(metadata.get("rl_token_sha256") == expected,
            "Earbud SFT encoder hash differs from the local v2 encoder; restart with the matching file")


def check_services(mode, run_names=None, checkpoints=None):
    require(mode in ("training", "evaluation"), f"Unknown services mode: {mode}")
    run_names = dict(RUN_NAMES if run_names is None else run_names)
    checkpoints = dict(EVAL_CHECKPOINTS if checkpoints is None else checkpoints)
    require(set(run_names) == set(STAGES) and len(set(run_names.values())) == 3,
            "All three stages need distinct run identities")
    get_service(f"http://127.0.0.1:{SFT_PORT}/healthz", "Frozen earbud policy",
                "Start the earbud SFT server with the v2 RL-token encoder")
    check_sft_metadata(get_sft_metadata())
    sam = get_service("http://127.0.0.1:8114/openapi.json", "SAM3",
                      "Start the SAM3 perception server", as_json=True)
    require("/segment" in sam.get("paths", {}), "Wrong SAM3 service on port 8114")
    for stage, spec in STAGES.items():
        run = run_names[stage]
        actor = get_service(f"http://127.0.0.1:{spec['actor_port']}/healthz", f"{stage} actor",
                            f"Start {stage} on its dedicated earbud port", as_json=True)
        checkpoint = checkpoints[stage] if mode == "evaluation" else RUNS_ROOT / run / "learner.pt"
        check_actor(actor, stage, mode, run, checkpoint)
        if mode == "evaluation":
            continue
        journal = RUNS_ROOT / run / "replay_journal.pkl"
        require(pathlib.Path(actor.get("replay_journal", "")).expanduser().resolve() == journal.resolve(),
                f"{stage}: learner points to a different replay journal; expected {journal}")
        replay = get_service(f"http://127.0.0.1:{spec['replay_port']}/stats", f"{stage} replay",
                             "Keep the matching learner and replay child running", as_json=True)
        check_legacy_identity(replay, f"{stage} replay")
        require(pathlib.Path(replay.get("journal_path", "")).expanduser().resolve() == journal.resolve(),
                f"{stage}: replay belongs to a different run; expected {journal}")
        size = replay.get("size")
        require(type(size) is int and size > 0,
                f"{stage}: resume requires a nonempty loaded replay buffer; got size={size!r}")
        if stage != "rl0":
            require(replay.get("action_mask") == INSERTION_MASK and replay.get("require_action_mask") is True,
                    f"{stage}: insertion replay must enforce the joint-only action mask")
            try:
                check_contract(replay_contract(journal), identity(LAUNCH_STAGES[stage]))
            except ValueError as exc:
                raise RuntimeError(f"{stage}: corrected replay requires its matching sidecar: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--services", choices=("training", "evaluation"))
    for stage in STAGES:
        parser.add_argument(f"--{stage}-run-name", default=RUN_NAMES[stage])
        parser.add_argument(f"--{stage}-checkpoint", type=pathlib.Path, default=EVAL_CHECKPOINTS[stage],
                            help="Expected evaluation checkpoint; overrides the documented legacy default")
    args = parser.parse_args()
    for mode, cfg in merged_modes().items():
        check_mode(mode, cfg)
        print(f"PASS earbud {mode}: ordered RL0/RL1/RL2, VLA50/RL25 predictions, "
              "VLA35/RL10 execution, independent routes and rewards")
    if args.services:
        check_services(args.services,
                       {stage: getattr(args, f"{stage}_run_name") for stage in STAGES},
                       {stage: getattr(args, f"{stage}_checkpoint") for stage in STAGES})
        print(f"PASS earbud {args.services}: three actor identities and mode-specific replay isolation")
        print("PASS earbud SFT: v2 RL-token path and SHA-256 match (metadata handshake only)")
    print("No inference, robot motion, service startup or data writes were requested.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyError, TypeError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        sys.exit(1)

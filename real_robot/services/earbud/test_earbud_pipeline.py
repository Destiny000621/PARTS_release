"""No-hardware regressions for ordered earbud launch and replay isolation."""

import copy
import hashlib
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import check_earbud_pipeline as pipeline


def actor_health(stage, mode="training"):
    spec = pipeline.STAGES[stage]
    run = pipeline.RUN_NAMES[stage]
    checkpoint = (pipeline.EVAL_CHECKPOINTS[stage] if mode == "evaluation" else
                  pipeline.RUNS_ROOT / run / "learner.pt")
    return dict(chunk_len=25, action_dim=spec["action_dim"], z_dim=2048, proprio_dim=14,
                hidden=512, action_mask=pipeline.identity(pipeline.LAUNCH_STAGES[stage])["action_mask"],
                require_action_mask=stage != "rl0", control_side=None,
                visual_feature=None, execute_steps=None, skill=spec["skill"],
                run_name=None if mode == "evaluation" else run,
                checkpoint=str(checkpoint), updates=20, learner_enabled=mode == "training",
                replay_journal=str(pipeline.RUNS_ROOT / run / "replay_journal.pkl"))


class EarbudPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modes = pipeline.merged_modes()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.runs = pathlib.Path(temporary.name)
        patcher = patch.object(pipeline, "RUNS_ROOT", self.runs)
        patcher.start()
        self.addCleanup(patcher.stop)
        for stage in ("rl1", "rl2"):
            journal = self.runs / pipeline.RUN_NAMES[stage] / "replay_journal.pkl"
            journal.parent.mkdir()
            journal.write_bytes(b"corrected replay fixture")
            pipeline.replay_contract(journal).write_text(json.dumps(pipeline.identity(pipeline.LAUNCH_STAGES[stage])))

    def test_complete_train_and_eval_recipes(self):
        for mode, cfg in self.modes.items():
            with self.subTest(mode=mode):
                pipeline.check_mode(mode, cfg)

    def test_canonical_evaluation_advances_on_end_and_training_keeps_human_labels(self):
        for advance in (None, False, 1, "true", [True, True, True]):
            cfg = copy.deepcopy(self.modes["eval"])
            if advance is None:
                cfg["agent"].pop("chain_eval_advance_on_end", None)
            else:
                cfg["agent"]["chain_eval_advance_on_end"] = advance
            with self.subTest(advance=advance), self.assertRaisesRegex(RuntimeError, "advance on each stage end"):
                pipeline.check_mode("eval", cfg)
        cfg = copy.deepcopy(self.modes["train"])
        cfg["agent"]["chain_eval_advance_on_end"] = True
        with self.assertRaisesRegex(RuntimeError, "preserve human labels"):
            pipeline.check_mode("train", cfg)

    def test_retained_strict_mode_retry_delay_is_150_vla_ticks(self):
        for cooldown in (None, 0, -1, 149, 150.0, True):
            cfg = copy.deepcopy(self.modes["eval"])
            if cooldown is None:
                cfg["agent"].pop("rl_reentry_cooldown_fail_steps", None)
            else:
                cfg["agent"]["rl_reentry_cooldown_fail_steps"] = cooldown
            with self.subTest(cooldown=cooldown), self.assertRaisesRegex(RuntimeError, "150 control ticks"):
                pipeline.check_mode("eval", cfg)
        # Only optional strict evaluation uses this; training retains human restaging.
        cfg = copy.deepcopy(self.modes["train"])
        cfg["agent"].pop("rl_reentry_cooldown_fail_steps", None)
        pipeline.check_mode("train", cfg)

    def test_optional_strict_mode_retains_post_timeout_confirmation_contract(self):
        for key in ("pre_verifiers", "aux_verifiers", "verifiers"):
            cfg = copy.deepcopy(self.modes["eval"])
            cfg["agent"][key]["confirm_after_timeout"] = False
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "after motion timeout"):
                pipeline.check_mode("eval", cfg)
        cfg = copy.deepcopy(self.modes["eval"])
        cfg["agent"]["chain_verdict_timeout_steps"] = 0
        with self.assertRaisesRegex(RuntimeError, "positive tick count"):
            pipeline.check_mode("eval", cfg)

    def test_optional_strict_mode_verdict_deadline_is_wall_clock_not_control_loop_speed(self):
        for seconds in (None, 0., -1., True, 20., 1200, float("inf"), float("nan"), "30.0"):
            cfg = copy.deepcopy(self.modes["eval"])
            if seconds is None:
                cfg["agent"].pop("chain_verdict_timeout_s", None)
            else:
                cfg["agent"]["chain_verdict_timeout_s"] = seconds
            with self.subTest(seconds=seconds), self.assertRaisesRegex(RuntimeError, "30-second wall-clock"):
                pipeline.check_mode("eval", cfg)
        self.assertNotIn("chain_verdict_timeout_s", self.modes["train"]["agent"])
        pipeline.check_mode("train", self.modes["train"])

    def test_legacy_chain_agent_or_missing_order_gate_is_rejected(self):
        for key, value in (("_target_", "limb.agents.policy_learning.subtask.subtask_rl_agent.SubtaskRLAgent"),
                           ("pre_gates_chain", False), ("aux_first", False),
                           ("aux_success_gates_primary", False)):
            cfg = copy.deepcopy(self.modes["train"])
            cfg["agent"][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                pipeline.check_mode("train", cfg)

    def test_every_stage_routes_replay_and_metrics_to_its_own_learner(self):
        for stage, spec in pipeline.STAGES.items():
            for field, bad in (("push_url", "http://127.0.0.1:9102/extend"),
                               ("episode_log_url", "http://127.0.0.1:9101/episode")):
                cfg = copy.deepcopy(self.modes["train"])
                cfg["agent"][f"{spec['prefix']}collector"][field] = bad
                with self.subTest(stage=stage, field=field), self.assertRaises(RuntimeError):
                    pipeline.check_mode("train", cfg)

    def test_same_shape_rl1_rl2_clients_cannot_be_swapped(self):
        cfg = copy.deepcopy(self.modes["train"])
        a = cfg["agent"]
        a["aux_rl_client"], a["rl_client"] = a["rl_client"], a["aux_rl_client"]
        with self.assertRaises(RuntimeError):
            pipeline.check_mode("train", cfg)

    def test_eval_cannot_collect_or_explore_at_any_stage(self):
        for stage, spec in pipeline.STAGES.items():
            for field, value in (("collector", {"push_url": None, "episode_log_url": None}),
                                 ("rl_client", None)):
                cfg = copy.deepcopy(self.modes["eval"])
                key = f"{spec['prefix']}{field}"
                if field == "collector":
                    cfg["agent"][key] = value
                else:
                    cfg["agent"][key]["deterministic"] = False
                with self.subTest(stage=stage, field=field), self.assertRaises(RuntimeError):
                    pipeline.check_mode("eval", cfg)

    def test_shared_recording_directory_is_rejected(self):
        cfg = copy.deepcopy(self.modes["train"])
        cfg["agent"]["aux_collector"]["out_dir"] = cfg["agent"]["collector"]["out_dir"]
        with self.assertRaises(RuntimeError):
            pipeline.check_mode("train", cfg)

    def test_missing_held_images_cannot_fall_back_to_width_only_entry(self):
        for mode in ("train", "eval"):
            for selector in ("aux_selector", "selector"):
                cfg = copy.deepcopy(self.modes[mode])
                cfg["agent"][selector]["allow_width_fallback"] = True
                with self.subTest(mode=mode, selector=selector), self.assertRaises(RuntimeError):
                    pipeline.check_mode(mode, cfg)

    def test_lego_contracts_cannot_be_applied_to_legacy_earbud_actors(self):
        for component in ("pre_rl_client", "aux_rl_client", "rl_client",
                          "pre_collector", "aux_collector", "collector"):
            for field, value in (("control_side", "right"), ("visual_feature", "mean_pool_v1"),
                                 ("execute_steps", 25)):
                cfg = copy.deepcopy(self.modes["train"])
                cfg["agent"][component][field] = value
                with self.subTest(component=component, field=field), self.assertRaises(RuntimeError):
                    pipeline.check_mode("train", cfg)

    def test_insertion_client_and_collector_require_exact_joint_mask(self):
        for mode in ("train", "eval"):
            components = ("aux_rl_client", "rl_client") + (("aux_collector", "collector") if mode == "train" else ())
            for component in components:
                for mask in (None, [1] * 7, [0] * 6 + [1]):
                    cfg = copy.deepcopy(self.modes[mode])
                    cfg["agent"][component]["action_mask"] = mask
                    with self.subTest(mode=mode, component=component, mask=mask), self.assertRaisesRegex(RuntimeError, "mask|gripper"):
                        pipeline.check_mode(mode, cfg)

    def test_wrong_camera_prompt_or_lego_sft_endpoint_is_rejected(self):
        for mutation in ("camera", "prompt", "port"):
            cfg = copy.deepcopy(self.modes["train"])
            vla = cfg["agent"]["vla"]
            if mutation == "camera":
                vla["obs_transform"]["image_keys"]["cam_left_wrist"] = "right_wrist_camera-images-rgb"
            elif mutation == "prompt":
                cfg["collection"]["task_instruction"] = "sort the legos into containers by color"
            else:
                vla["client"]["port"] = 8111
            with self.subTest(mutation=mutation), self.assertRaises(RuntimeError):
                pipeline.check_mode("train", cfg)

    def test_prediction_horizon_is_not_the_legacy_rl_chunk_length(self):
        for component, field, value in (("agent", "chunk_len", 10),
                                        ("agent", "chunk_len", 50),
                                        ("agent", "rl_execution_horizon", None),
                                        ("agent", "rl_execution_horizon", 25),
                                        ("agent", "rl_execution_horizon", 50),
                                        ("vla", "action_horizon", 10),
                                        ("vla", "async_inference", True),
                                        ("vla", "execution_horizon", 10),
                                        ("vla", "execution_horizon", 25),
                                        ("vla", "execution_horizon", 50)):
            cfg = copy.deepcopy(self.modes["train"])
            obj = cfg["agent"]["vla"] if component == "vla" else cfg["agent"]
            obj[field] = value
            with self.subTest(component=component, field=field), self.assertRaises(RuntimeError):
                pipeline.check_mode("train", cfg)

    def test_earbud_sft_baseline_matches_chain_execution_horizon(self):
        baseline = pipeline.config("collection_eval_SFT.yaml", "earbud_eval_sft.yaml")
        policy = baseline["agent"]["inner_policy"]
        self.assertEqual(policy["action_horizon"], 50)
        self.assertEqual(policy["execution_horizon"], 35)
        self.assertIs(policy["async_inference"], False)
        for cfg in self.modes.values():
            self.assertEqual(cfg["agent"]["vla"]["execution_horizon"], policy["execution_horizon"])
            self.assertEqual(cfg["agent"]["rl_execution_horizon"], 10)

    def test_actor_identity_rejects_same_shape_wrong_stage_or_checkpoint(self):
        actor = actor_health("rl1", "evaluation")
        expected = pipeline.EVAL_CHECKPOINTS["rl1"]
        pipeline.check_actor(actor, "rl1", "evaluation", pipeline.RUN_NAMES["rl1"], expected)
        for key, value in (("skill", pipeline.STAGES["rl2"]["skill"]),
                           ("checkpoint", str(pipeline.EVAL_CHECKPOINTS["rl2"])),
                           ("learner_enabled", True), ("updates", 0)):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                pipeline.check_actor(dict(actor, **{key: value}), "rl1", "evaluation",
                                     pipeline.RUN_NAMES["rl1"], expected)

    def test_training_actor_requires_its_own_run(self):
        actor = dict(actor_health("rl1"), run_name=pipeline.RUN_NAMES["rl2"])
        with self.assertRaisesRegex(RuntimeError, "different run"):
            pipeline.check_actor(actor, "rl1", "training", pipeline.RUN_NAMES["rl1"])

    def test_evaluation_keeps_cycle_events_without_training_collectors(self):
        cfg = copy.deepcopy(self.modes["eval"])
        cfg["agent"]["chain_log_dir"] = None
        with self.assertRaisesRegex(RuntimeError, "event logs"):
            pipeline.check_mode("eval", cfg)

    def test_actor_contract_preserves_bimanual_case_and_both_arm_proprioception(self):
        for stage in pipeline.STAGES:
            actor = actor_health(stage)
            pipeline.check_actor(actor, stage, "training", pipeline.RUN_NAMES[stage])
            for key, value in (("proprio_dim", 7), ("chunk_len", 50),
                               ("execute_steps", 25), ("visual_feature", "mean_pool_v1")):
                with self.subTest(stage=stage, key=key), self.assertRaises(RuntimeError):
                    pipeline.check_actor(dict(actor, **{key: value}), stage, "training",
                                         pipeline.RUN_NAMES[stage])
        with self.assertRaises(RuntimeError):
            pipeline.check_actor(dict(actor_health("rl0"), action_dim=7), "rl0", "training",
                                 pipeline.RUN_NAMES["rl0"])

    def test_insertion_actor_requires_explicit_mask_and_strict_requests(self):
        for stage in ("rl1", "rl2"):
            for mode in ("training", "evaluation"):
                actor = actor_health(stage, mode)
                for key, value in (("action_mask", [1] * 7), ("action_mask", None),
                                   ("require_action_mask", False), ("require_action_mask", None)):
                    with self.subTest(stage=stage, mode=mode, key=key, value=value), self.assertRaisesRegex(RuntimeError, "action.mask"):
                        pipeline.check_actor(dict(actor, **{key: value}), stage, mode, pipeline.RUN_NAMES[stage])

    def test_default_insertion_run_and_eval_checkpoint_use_corrected_lineage(self):
        for stage in ("rl1", "rl2"):
            self.assertEqual(pipeline.RUN_NAMES[stage], f"earbud_chain_{stage}_joints_v1")
            self.assertEqual(pipeline.EVAL_CHECKPOINTS[stage].parent.name, pipeline.RUN_NAMES[stage])
            self.assertEqual(pipeline.EVAL_CHECKPOINTS[stage].name, "learner.pt")
        self.assertEqual(pipeline.RUN_NAMES["rl0"], "earbud_chain_rl0_v1")
        self.assertEqual(pipeline.EVAL_CHECKPOINTS["rl0"].name, "earbud_case_v1_learner.pt")

    def test_sft_metadata_requires_exact_v2_encoder_path_and_contents(self):
        metadata = dict(policy_config=pipeline.SFT_CONFIG, policy_checkpoint=str(pipeline.SFT_CHECKPOINT),
                        image_embedding_contract="rl_token", rl_token_path=str(pipeline.RL_TOKEN),
                        rl_token_sha256=hashlib.sha256(pipeline.RL_TOKEN.read_bytes()).hexdigest())
        pipeline.check_sft_metadata(metadata)
        for key, value in (("policy_config", "pi05_yam_abc_sort_legos"),
                           ("policy_checkpoint", "/tmp/wrong_sft"),
                           ("image_embedding_contract", "mean_pool_v1"),
                           ("rl_token_path", "/tmp/different_encoder.npz"),
                           ("rl_token_sha256", "0" * 64)):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                pipeline.check_sft_metadata(dict(metadata, **{key: value}))

    def _service_reply(self, mode, urls, *, wrong_journal=False, replay_size=10):
        def get(url, *args, **kwargs):
            urls.append(url)
            if url == f"http://127.0.0.1:{pipeline.SFT_PORT}/healthz":
                return b"OK"
            if url.endswith("/openapi.json"):
                return {"paths": {"/segment": {}}}
            for stage, spec in pipeline.STAGES.items():
                if url == f"http://127.0.0.1:{spec['actor_port']}/healthz":
                    return actor_health(stage, mode)
                if url == f"http://127.0.0.1:{spec['replay_port']}/stats":
                    journal = actor_health(stage)["replay_journal"]
                    return {"journal_path": "/tmp/wrong_replay.pkl" if wrong_journal else journal,
                            "size": replay_size, "require_action_mask": stage != "rl0",
                            "action_mask": pipeline.identity(pipeline.LAUNCH_STAGES[stage])["action_mask"]}
            raise AssertionError(f"Unexpected service read: {url}")
        return get

    def test_evaluation_checks_three_frozen_actors_without_reading_replay(self):
        urls = []
        with patch.object(pipeline, "get_service", side_effect=self._service_reply("evaluation", urls)), \
             patch.object(pipeline, "get_sft_metadata", return_value={}), \
             patch.object(pipeline, "check_sft_metadata"):
            pipeline.check_services("evaluation")
        self.assertEqual(len(urls), 5)
        self.assertFalse(any(url.endswith("/stats") or "/infer" in url for url in urls))
        for spec in pipeline.STAGES.values():
            self.assertIn(f"http://127.0.0.1:{spec['actor_port']}/healthz", urls)

    def test_training_replay_identity_is_read_for_each_stage(self):
        urls = []
        with patch.object(pipeline, "get_service", side_effect=self._service_reply("training", urls)), \
             patch.object(pipeline, "get_sft_metadata", return_value={}), \
             patch.object(pipeline, "check_sft_metadata"):
            pipeline.check_services("training")
        self.assertEqual(len(urls), 8)
        for spec in pipeline.STAGES.values():
            self.assertIn(f"http://127.0.0.1:{spec['replay_port']}/stats", urls)

    def test_training_rejects_another_runs_journal(self):
        with patch.object(pipeline, "get_service", side_effect=self._service_reply(
                "training", [], wrong_journal=True)), \
             patch.object(pipeline, "get_sft_metadata", return_value={}), \
             patch.object(pipeline, "check_sft_metadata"):
            with self.assertRaisesRegex(RuntimeError, "replay belongs to a different run"):
                pipeline.check_services("training")

    def test_training_requires_nonempty_loaded_replay(self):
        for size in (0, -1, None, "10", True):
            with self.subTest(size=size), \
                 patch.object(pipeline, "get_service", side_effect=self._service_reply(
                     "training", [], replay_size=size)), \
                 patch.object(pipeline, "get_sft_metadata", return_value={}), \
                 patch.object(pipeline, "check_sft_metadata"):
                with self.assertRaisesRegex(RuntimeError, "nonempty loaded replay"):
                    pipeline.check_services("training")

    def test_insertion_replay_requires_strict_mask_metadata(self):
        for stage in ("rl1", "rl2"):
            for field, value in (("action_mask", [1] * 7), ("action_mask", None),
                                 ("require_action_mask", False), ("require_action_mask", None)):
                target = f"http://127.0.0.1:{pipeline.STAGES[stage]['replay_port']}/stats"
                original = self._service_reply("training", [])
                def reply(url, *a, **kw):
                    data = original(url, *a, **kw)
                    return dict(data, **{field: value}) if url == target else data
                with self.subTest(stage=stage, field=field, value=value), \
                     patch.object(pipeline, "get_service", side_effect=reply), \
                     patch.object(pipeline, "get_sft_metadata", return_value={}), \
                     patch.object(pipeline, "check_sft_metadata"):
                    with self.assertRaisesRegex(RuntimeError, "replay must enforce"):
                        pipeline.check_services("training")

    def test_insertion_replay_sidecar_is_mandatory_and_must_match(self):
        for stage in ("rl1", "rl2"):
            contract = pipeline.replay_contract(self.runs / pipeline.RUN_NAMES[stage] / "replay_journal.pkl")
            valid = contract.read_text()
            for mutation in (None, {**json.loads(valid), "action_mask": [1] * 7}):
                if mutation is None:
                    contract.unlink()
                else:
                    contract.write_text(json.dumps(mutation))
                with self.subTest(stage=stage, mutation=mutation), \
                     patch.object(pipeline, "get_service", side_effect=self._service_reply("training", [])), \
                     patch.object(pipeline, "get_sft_metadata", return_value={}), \
                     patch.object(pipeline, "check_sft_metadata"):
                    with self.assertRaisesRegex(RuntimeError, "matching sidecar"):
                        pipeline.check_services("training")
                contract.write_text(valid)


if __name__ == "__main__":
    unittest.main()

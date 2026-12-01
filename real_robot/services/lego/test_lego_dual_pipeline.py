"""No-motion regressions for dual-arm launch isolation and camera contracts."""
import copy
import unittest
from unittest.mock import patch

from check_lego_dual_pipeline import (
    LEFT_VISUAL_FEATURE, check_actor, check_mode, check_services, check_sft_metadata,
    check_verifier_constructors, merged_modes,
)


class DualPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modes = merged_modes()

    def test_complete_config_recipes(self):
        for mode, cfg in self.modes.items():
            with self.subTest(mode=mode):
                check_mode(mode, cfg)
        # Reproduce 034046 using the actual launch factory, independently of
        # the checker's expected YAML values. Keep automatic close hysteresis.
        for side in ("right", "left"):
            cfg = copy.deepcopy(self.modes["eval"])
            skill = cfg["agent"] if side == "right" else cfg["agent"]["left_skill"]
            skill["verifiers"]["reopen_width"] = .45
            with self.subTest(invalid_rearm_side=side), self.assertRaisesRegex(
                    RuntimeError, "automatic reward requires it above close width"):
                check_verifier_constructors("eval", cfg)

    def test_left_actor_cannot_use_right_route_or_legacy_identity(self):
        for key, value in (("control_side", "right"), ("control_side", None),
                           ("url", "http://127.0.0.1:9101/infer")):
            cfg = copy.deepcopy(self.modes["train"])
            cfg["agent"]["left_skill"]["rl_client"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                check_mode("train", cfg)

    def test_left_replay_and_episode_metrics_cannot_go_to_right(self):
        for key, value in (("push_url", "http://127.0.0.1:9102/extend"),
                           ("episode_log_url", "http://127.0.0.1:9101/episode")):
            cfg = copy.deepcopy(self.modes["train"])
            cfg["agent"]["left_skill"]["collector"][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_mode("train", cfg)

    def test_smoke_neither_infers_residuals_nor_pushes_replay(self):
        for side in ("left", "right"):
            for component, key, value in (("rl_client", "mode", "http"),
                                           ("collector", "push_url", "http://127.0.0.1:9112/extend")):
                cfg = copy.deepcopy(self.modes["smoke"])
                skill = cfg["agent"]["left_skill"] if side == "left" else cfg["agent"]
                skill[component][key] = value
                with self.subTest(side=side, component=component), self.assertRaises(RuntimeError):
                    check_mode("smoke", cfg)

    def test_eval_cannot_keep_a_collector_or_human_reward_lane(self):
        for side in ("left", "right"):
            for field in ("collector", "verifiers"):
                cfg = copy.deepcopy(self.modes["eval"])
                skill = cfg["agent"]["left_skill"] if side == "left" else cfg["agent"]
                if field == "collector":
                    skill[field] = {"push_url": None, "episode_log_url": None}
                else:
                    skill[field]["human_reward_only"] = True
                with self.subTest(side=side, field=field), self.assertRaises(RuntimeError):
                    check_mode("eval", cfg)

    def test_left_geometry_cannot_silently_copy_right_geometry(self):
        for key, value in (("region", [[.17, .43, -.21, .29]]),
                           ("bin_guard_xy", [.37, .04]), ("table_z", .05)):
            cfg = copy.deepcopy(self.modes["smoke"])
            cfg["agent"]["left_skill"]["selector"][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_mode("smoke", cfg)

    def test_primary_left_camera_cannot_be_throttled_or_swapped(self):
        cfg = copy.deepcopy(self.modes["smoke"])
        for skill in (cfg["agent"], cfg["agent"]["left_skill"]):
            for component in ("verifiers", "selector", "reset_policy"):
                skill[component]["detector"]["lane_throttles"]["left_wrist_camera"] = 8.0
        with self.assertRaises(RuntimeError):
            check_mode("smoke", cfg)
        cfg = copy.deepcopy(self.modes["smoke"])
        cfg["agent"]["vla"]["obs_transform"]["image_keys"]["cam_left_wrist"] = "right_wrist_camera-images-rgb"
        with self.assertRaises(RuntimeError):
            check_mode("smoke", cfg)

    def test_same_shape_actor_still_requires_physical_side(self):
        actor = dict(chunk_len=50, action_dim=7, z_dim=2048, proprio_dim=7, hidden=512,
                     action_mask=[0, 0, 0, 0, 0, 0, 1], control_side="left", learner_enabled=True,
                     visual_feature=LEFT_VISUAL_FEATURE, execute_steps=25)
        check_actor(actor, "left", "training")
        for side in (None, "right"):
            bad = dict(actor, control_side=side)
            with self.subTest(side=side), self.assertRaises(RuntimeError):
                check_actor(bad, "left", "training")
        actor.update(learner_enabled=False, updates=5)
        check_actor(actor, "left", "evaluation")

    def test_left_same_dimension_shared_features_are_incompatible(self):
        actor = dict(chunk_len=50, action_dim=7, z_dim=2048, proprio_dim=7, hidden=512,
                     action_mask=[0, 0, 0, 0, 0, 0, 1], control_side="left", learner_enabled=True,
                     execute_steps=25)
        for feature in (None, "shared_z", "wrong_wrist"):
            with self.subTest(feature=feature), self.assertRaises(RuntimeError):
                check_actor(dict(actor, visual_feature=feature), "left", "training")
        for component in ("rl_client", "collector"):
            cfg = copy.deepcopy(self.modes["train"])
            cfg["agent"]["left_skill"][component]["visual_feature"] = None
            with self.subTest(component=component), self.assertRaises(RuntimeError):
                check_mode("train", cfg)

    def test_sft_handshake_requires_configured_left_extractor(self):
        check_sft_metadata({"image_embedding_left_contract": LEFT_VISUAL_FEATURE})
        for metadata in ({}, None, {"image_embedding_left_contract": "shared_z"}):
            with self.subTest(metadata=metadata), self.assertRaises(RuntimeError):
                check_sft_metadata(metadata)

    def test_dual_prediction_and_execution_lengths_cannot_be_confused(self):
        for location, field, value in (("agent", "chunk_len", 25),
                                        ("agent", "rl_execution_horizon", 50),
                                        ("vla", "execution_horizon", 50)):
            cfg = copy.deepcopy(self.modes["train"])
            obj = cfg["agent"]["vla"] if location == "vla" else cfg["agent"]
            obj[field] = value
            with self.subTest(location=location, field=field), self.assertRaises(RuntimeError):
                check_mode("train", cfg)
        for component in ("rl_client", "collector"):
            cfg = copy.deepcopy(self.modes["train"])
            cfg["agent"]["left_skill"][component]["execute_steps"] = None
            with self.subTest(component=component), self.assertRaises(RuntimeError):
                check_mode("train", cfg)

    def test_smoke_service_check_does_not_require_learners(self):
        urls = []
        def get(url, *args, **kwargs):
            urls.append(url)
            if url.endswith("/healthz"):
                return b"OK"
            return {"paths": {"/segment": {}}}
        with patch("check_lego_dual_pipeline.get_service", side_effect=get), \
             patch("check_lego_dual_pipeline.get_sft_metadata", return_value={
                 "image_embedding_left_contract": LEFT_VISUAL_FEATURE}):
            check_services("smoke")
        self.assertEqual(urls, ["http://127.0.0.1:8111/healthz", "http://127.0.0.1:8114/openapi.json"])


if __name__ == "__main__":
    unittest.main()

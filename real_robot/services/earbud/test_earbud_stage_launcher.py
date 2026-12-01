"""CPU-only launcher checks; never import the learner or contact robot services."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import serve_earbud_stage as launcher


def write_checkpoint(path, mask=launcher.INSERTION_MASK, updates=1):
    metadata = {"updates": updates, "actor": {}}
    if mask is not None:
        metadata["action_mask"] = mask
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("checkpoint/data.pkl", pickle.dumps(metadata))


class EarbudStageLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.seed = self.root / "seed.pt"
        write_checkpoint(self.seed)
        self.seed_bytes = self.seed.read_bytes()
        self.runs = self.root / "runs"
        self.historical_runs = self.root / "historical_runs"
        self.default_replays = {}
        historical_names = {"rl0": "earbud_case_v1", "rl1": launcher.DEFAULT_RUN_NAMES["rl1"],
                            "rl2": launcher.DEFAULT_RUN_NAMES["rl2"]}
        for name, run_name in historical_names.items():
            journal = self.historical_runs / run_name / "replay_journal.pkl"
            journal.parent.mkdir(parents=True)
            journal.write_bytes(f"historical {name} replay".encode())
            self.default_replays[name] = journal
            if name != "rl0":
                checkpoint = journal.with_name("learner.pt")
                write_checkpoint(checkpoint)
                contract = launcher.replay_contract(journal)
                contract.write_text(json.dumps(launcher.identity(launcher.STAGES[name])))
                manifest = {"schema_version": 1, "stage": name, "skill": launcher.STAGES[name].skill,
                            "run_name": run_name, "identity": launcher.identity(launcher.STAGES[name]),
                            "checkpoint": checkpoint.name, "replay_journal": journal.name,
                            "seed_checkpoint": str(self.seed), "seed_replay": str(journal),
                            "seed_replay_contract": str(contract),
                            "seed_sha256": {checkpoint.name: launcher.sha256(checkpoint)}}
                (journal.parent / launcher.MANIFEST_NAME).write_text(json.dumps(manifest))
        patcher = patch.object(launcher, "RUNS_ROOT", self.historical_runs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def args(self, stage="rl1", mode="train", *extra):
        run = ["--run-name", f"test_{stage}"] if mode == "train" and "--run-name" not in extra else []
        return launcher.parser().parse_args(["--stage", stage, "--mode", mode, *run, *extra])

    def plan(self, stage="rl1", *extra):
        args = self.args(stage, "train", "--seed-checkpoint", str(self.seed), *extra)
        return launcher.build_plan(args, run_root=self.runs)

    def seed_replay(self, stage="rl1", contract=True):
        replay = self.root / "old_replay.pkl"
        replay.write_bytes(b"historical replay")
        if contract:
            launcher.replay_contract(replay).write_text(json.dumps(launcher.identity(launcher.STAGES[stage])))
        return replay

    def test_three_stage_routes_dimensions_and_legacy_identity(self):
        for name, stage in launcher.STAGES.items():
            with self.subTest(stage=name):
                plan = self.plan(name)
                cmd = plan.command
                self.assertEqual(cmd[0], sys.executable)
                for flag, value in (("--port", stage.actor_port), ("--skill", stage.skill),
                                    ("--action-dim", stage.action_dim), ("--chunk-len", 25),
                                    ("--proprio-dim", 14), ("--z-dim", 2048), ("--hidden", 512)):
                    self.assertEqual(cmd[cmd.index(flag) + 1], str(value))
                self.assertIn(f"http://127.0.0.1:{stage.replay_port}", cmd)
                for flag in ("--control-side", "--visual-feature", "--execute-steps"):
                    self.assertNotIn(flag, cmd)
                if name == "rl0":
                    self.assertNotIn("--action-mask", cmd)
                    self.assertNotIn("--require-action-mask", cmd)
                else:
                    self.assertEqual(cmd[cmd.index("--action-mask") + 1], "1,1,1,1,1,1,0")
                    self.assertIn("--require-action-mask", cmd)
                self.assertIn("--wait-for-new-data", cmd)
                self.assertEqual(plan.run_dir.name, f"test_{name}")
                self.assertFalse(self.runs.exists())

    def test_historical_rl0_and_corrected_insertion_defaults(self):
        with patch.object(launcher, "ROOT", self.root):
            for name, stage in launcher.STAGES.items():
                historical = self.root / "checkpoints" / stage.skill / stage.checkpoint_name
                historical.parent.mkdir(parents=True)
                historical.write_bytes(b"historical")
                plan = launcher.build_plan(self.args(name), run_root=self.runs)
                expected_seed = historical if name == "rl0" else self.default_replays[name].with_name("learner.pt")
                self.assertEqual(plan.copies[:2], ((expected_seed, plan.run_dir / "learner.pt"),
                                                  (self.default_replays[name], plan.run_dir / "replay_journal.pkl")))
                launcher.prepare_run(plan)
                for source, copied in plan.copies:
                    self.assertEqual(copied.read_bytes(), source.read_bytes())
                    self.assertNotEqual(copied.stat().st_ino, source.stat().st_ino)
                self.assertEqual(plan.manifest["seed_checkpoint"], str(expected_seed))
                self.assertEqual(plan.manifest["seed_replay"], str(self.default_replays[name]))
                evaluation = launcher.build_plan(self.args(name, "eval"), run_root=self.runs)
                self.assertIn(str(expected_seed), evaluation.command)

    def test_custom_checkpoint_keeps_default_replay_for_each_stage(self):
        for name in launcher.STAGES:
            with self.subTest(stage=name):
                plan = self.plan(name)
                self.assertEqual(plan.copies[:2], ((self.seed, plan.run_dir / "learner.pt"),
                                                  (self.default_replays[name], plan.run_dir / "replay_journal.pkl")))

    def test_historical_stage_warmup_defaults(self):
        for name, warmup in (("rl0", 10), ("rl1", 25), ("rl2", 25)):
            with self.subTest(stage=name):
                command = self.plan(name).command
                self.assertEqual(command[command.index("--warmup-episodes") + 1], str(warmup))

    def test_explicit_stage_warmup_overrides_include_zero(self):
        for name in launcher.STAGES:
            for warmup in (0, 7, 40):
                with self.subTest(stage=name, warmup=warmup):
                    command = self.plan(name, "--warmup-episodes", str(warmup)).command
                    self.assertEqual(command[command.index("--warmup-episodes") + 1], str(warmup))

    def test_negative_stage_warmup_is_rejected_before_writes(self):
        for name in launcher.STAGES:
            with self.subTest(stage=name), self.assertRaisesRegex(ValueError, "warmup counts nonnegative"):
                self.plan(name, "--warmup-episodes", "-1")
        self.assertFalse(self.runs.exists())

    def test_new_run_copies_sources_and_contract_then_resumes(self):
        replay = self.seed_replay()
        plan = self.plan("rl1", "--seed-replay", str(replay))
        launcher.prepare_run(plan)
        checkpoint, copied_journal = plan.run_dir / "learner.pt", plan.run_dir / "replay_journal.pkl"
        self.assertEqual(checkpoint.read_bytes(), self.seed.read_bytes())
        self.assertNotEqual(checkpoint.stat().st_ino, self.seed.stat().st_ino)
        self.assertEqual(copied_journal.read_bytes(), replay.read_bytes())
        self.assertEqual(launcher.replay_contract(copied_journal).read_bytes(),
                         launcher.replay_contract(replay).read_bytes())
        manifest = json.loads((plan.run_dir / launcher.MANIFEST_NAME).read_text())
        self.assertEqual(manifest["seed_sha256"]["learner.pt"], launcher.sha256(self.seed))
        write_checkpoint(checkpoint, updates=2)
        resumed = launcher.build_plan(self.args(), run_root=self.runs)
        self.assertTrue(resumed.resume)
        self.assertEqual(resumed.copies, ())
        before = checkpoint.read_bytes()
        launcher.prepare_run(resumed)
        self.assertEqual(checkpoint.read_bytes(), before)
        self.assertEqual(self.seed.read_bytes(), self.seed_bytes)

    def test_legacy_seed_replay_is_not_relabelled(self):
        replay = self.seed_replay("rl0", contract=False)
        plan = self.plan("rl0", "--seed-replay", str(replay))
        launcher.prepare_run(plan)
        self.assertFalse(launcher.replay_contract(plan.run_dir / "replay_journal.pkl").exists())
        self.assertIsNone(plan.manifest["seed_replay_contract"])
        self.assertTrue(launcher.build_plan(self.args("rl0"), run_root=self.runs).resume)

    def test_train_dry_run_has_no_writes_or_service_import(self):
        output = io.StringIO()
        before_modules = set(sys.modules)
        with patch.object(launcher.os, "execv") as execute:
            with contextlib.redirect_stdout(output):
                launcher.main(["--stage", "rl1", "--mode", "train", "--seed-checkpoint",
                               str(self.seed), "--run-name", "dry_run_test", "--dry-run"])
            execute.assert_not_called()
        self.assertFalse(self.runs.exists())
        self.assertFalse((self.historical_runs / "dry_run_test").exists())
        self.assertIn(f"COPY {self.seed} ->", output.getvalue())
        self.assertIn(f"COPY {self.default_replays['rl1']} ->", output.getvalue())
        self.assertNotIn("parts_rl_service", set(sys.modules) - before_modules)
        self.assertNotIn("torch", set(sys.modules) - before_modules)

    def test_eval_never_prepares_run_or_replay(self):
        before = self.seed.read_bytes()
        args = self.args("rl0", "eval", "--checkpoint", str(self.seed))
        plan = launcher.build_plan(args, run_root=self.runs)
        self.assertIsNone(plan.run_dir)
        self.assertEqual(plan.copies, ())
        launcher.prepare_run(plan)
        self.assertFalse(self.runs.exists())
        for flag in ("--no-learner", "--no-with-replay", "--no-wandb"):
            self.assertIn(flag, plan.command)
        for flag in ("--replay-journal", "--run-name", "--with-replay", "--snapshot-dir"):
            self.assertNotIn(flag, plan.command)
        with patch.object(launcher.os, "execv") as execute, contextlib.redirect_stdout(io.StringIO()):
            launcher.main(["--stage", "rl0", "--mode", "eval", "--checkpoint", str(self.seed)])
        execute.assert_called_once_with(sys.executable, list(plan.command))
        self.assertEqual(self.seed.read_bytes(), before)

    def test_missing_checkpoint_fails_even_for_dry_run(self):
        for mode, flag in (("train", "--seed-checkpoint"), ("eval", "--checkpoint")):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "nonempty file"):
                launcher.build_plan(self.args("rl1", mode, flag, str(self.root / "missing.pt")), run_root=self.runs)

    def test_missing_or_empty_default_replay_fails_before_writes(self):
        for name, replay in self.default_replays.items():
            for state in ("empty", "missing"):
                with self.subTest(stage=name, state=state):
                    if state == "empty":
                        replay.write_bytes(b"")
                    else:
                        replay.unlink()
                    with self.assertRaisesRegex(ValueError, "Seed replay.*nonempty file"):
                        self.plan(name)
                    self.assertFalse(self.runs.exists())

    def test_missing_or_empty_explicit_replay_never_falls_back(self):
        replay = self.root / "explicit.pkl"
        for state in ("missing", "empty"):
            with self.subTest(state=state):
                if state == "empty":
                    replay.write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "Seed replay.*nonempty file"):
                    self.plan("rl1", "--seed-replay", str(replay))
                self.assertTrue(self.default_replays["rl1"].is_file())
                self.assertFalse(self.runs.exists())

    def test_eval_does_not_require_default_replay(self):
        for replay in self.default_replays.values():
            replay.unlink()
        for name in launcher.STAGES:
            with self.subTest(stage=name):
                plan = launcher.build_plan(self.args(name, "eval", "--checkpoint", str(self.seed)),
                                           run_root=self.runs)
                self.assertEqual(plan.copies, ())
                self.assertIsNone(plan.run_dir)

    def test_mode_seed_options_and_unsafe_run_names_are_rejected(self):
        for extra in (("--seed-replay", str(self.seed)), ("--seed-checkpoint", str(self.seed)),
                      ("--run-name", "foo"), ("--replay-port", "9000")):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "Evaluation does not accept"):
                launcher.build_plan(self.args("rl1", "eval", "--checkpoint", str(self.seed), *extra))
        with self.assertRaisesRegex(ValueError, "eval only"):
            launcher.build_plan(self.args("rl1", "train", "--checkpoint", str(self.seed)))
        for name in ("../foreign", "/tmp/foreign", ".", ".."):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "simple directory name"):
                self.plan("rl1", "--run-name", name)

    def test_partial_and_foreign_runs_refused_without_overwrites(self):
        run_dir = self.runs / "test_rl1"
        run_dir.mkdir(parents=True)
        foreign = run_dir / "learner.pt"
        foreign.write_bytes(b"established data")
        with self.assertRaisesRegex(ValueError, "partial or foreign"):
            launcher.build_plan(self.args(), run_root=self.runs)
        self.assertEqual(foreign.read_bytes(), b"established data")
        self.assertFalse((run_dir / launcher.MANIFEST_NAME).exists())

    def test_resume_cannot_reseed_or_switch_stage(self):
        plan = self.plan("rl1", "--run-name", "owned")
        launcher.prepare_run(plan)
        with self.assertRaisesRegex(ValueError, "seed options require a new"):
            self.plan("rl1", "--run-name", "owned")
        with self.assertRaisesRegex(ValueError, "partial or foreign"):
            launcher.build_plan(self.args("rl2", "train", "--run-name", "owned"), run_root=self.runs)

    def test_resume_missing_or_empty_journal_is_refused_even_before_updates(self):
        for updated in (False, True):
            for state in ("missing", "empty"):
                with self.subTest(updated=updated, state=state):
                    run_name = f"own-{updated}-{state}"
                    plan = self.plan("rl1", "--run-name", run_name)
                    launcher.prepare_run(plan)
                    checkpoint = plan.run_dir / "learner.pt"
                    if updated:
                        write_checkpoint(checkpoint, updates=2)
                    journal = plan.run_dir / "replay_journal.pkl"
                    if state == "missing":
                        journal.unlink()
                    else:
                        journal.write_bytes(b"")
                    before = checkpoint.read_bytes()
                    with self.assertRaisesRegex(ValueError, "partial or foreign"):
                        launcher.build_plan(self.args("rl1", "train", "--run-name", run_name),
                                            run_root=self.runs)
                    self.assertEqual(checkpoint.read_bytes(), before)
                    self.assertEqual(journal.exists(), state == "empty")
                    if journal.exists():
                        self.assertEqual(journal.stat().st_size, 0)

    def test_existing_unseeded_run_without_journal_is_refused(self):
        plan = self.plan()
        launcher.prepare_run(plan)
        journal = plan.run_dir / "replay_journal.pkl"
        journal.unlink()
        manifest_path = plan.run_dir / launcher.MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text())
        manifest["seed_replay"] = None
        manifest["seed_replay_contract"] = None
        manifest["seed_sha256"].pop(journal.name)
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "partial or foreign"):
            launcher.build_plan(self.args(), run_root=self.runs)
        self.assertFalse(journal.exists())
        self.assertEqual((plan.run_dir / "learner.pt").read_bytes(), self.seed.read_bytes())

    def test_resume_keeps_own_files_when_default_sources_are_unavailable(self):
        for name in launcher.STAGES:
            with self.subTest(stage=name):
                plan = self.plan(name)
                launcher.prepare_run(plan)
                checkpoint, journal = plan.run_dir / "learner.pt", plan.run_dir / "replay_journal.pkl"
                write_checkpoint(checkpoint, updates=2)
                updated_checkpoint = checkpoint.read_bytes()
                journal.write_bytes(b"updated own replay")
                self.default_replays[name].unlink()
                resumed = launcher.build_plan(self.args(name), run_root=self.runs)
                self.assertTrue(resumed.resume)
                self.assertEqual(resumed.copies, ())
                self.assertEqual(resumed.command[resumed.command.index("--ckpt") + 1], str(checkpoint))
                self.assertEqual(resumed.command[resumed.command.index("--replay-journal") + 1], str(journal))
                launcher.prepare_run(resumed)
                self.assertEqual(checkpoint.read_bytes(), updated_checkpoint)
                self.assertEqual(journal.read_bytes(), b"updated own replay")

    def test_seed_contract_mismatch_fails_before_writes(self):
        replay = self.seed_replay("rl0")
        with self.assertRaisesRegex(ValueError, "Invalid earbud replay contract"):
            self.plan("rl1", "--seed-replay", str(replay))
        self.assertFalse(self.runs.exists())
        contract = launcher.identity(launcher.STAGES["rl1"])
        contract["visual_feature"] = "lego_left_wrist80_head20_v1"
        launcher.replay_contract(replay).write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, "explicit side/feature/execution"):
            self.plan("rl1", "--seed-replay", str(replay))

    def test_resume_rejects_checkpoint_alias_and_missing_seed_contract(self):
        replay = self.seed_replay()
        plan = self.plan("rl1", "--seed-replay", str(replay))
        launcher.prepare_run(plan)
        output_contract = launcher.replay_contract(plan.run_dir / "replay_journal.pkl")
        output_contract.unlink()
        with self.assertRaisesRegex(ValueError, "seeded replay contract is missing"):
            launcher.build_plan(self.args(), run_root=self.runs)
        output_contract.write_text(launcher.replay_contract(replay).read_text())
        checkpoint = plan.run_dir / "learner.pt"
        checkpoint.unlink()
        checkpoint.symlink_to(self.seed)
        with self.assertRaisesRegex(ValueError, "independent regular file"):
            launcher.build_plan(self.args(), run_root=self.runs)

    def test_concurrent_new_run_never_overwrites_existing_directory(self):
        plan = self.plan()
        plan.run_dir.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            launcher.prepare_run(plan)
        self.assertEqual(list(plan.run_dir.iterdir()), [])

    def test_corrected_insertion_default_is_resumed_and_evaluated(self):
        for name in ("rl1", "rl2"):
            default = launcher.DEFAULT_RUN_NAMES[name]
            self.assertEqual(default, f"earbud_chain_{name}_joints_v1")
            args = launcher.parser().parse_args(["--stage", name, "--mode", "train"])
            plan = launcher.build_plan(args)
            self.assertTrue(plan.resume)
            self.assertEqual(plan.run_dir, self.historical_runs / default)
            evaluation = launcher.build_plan(self.args(name, "eval"))
            self.assertIn(str(plan.run_dir / "learner.pt"), evaluation.command)
            self.assertIn("--require-action-mask", evaluation.command)

    def test_missing_corrected_default_requires_migration_without_legacy_fallback(self):
        with patch.object(launcher, "RUNS_ROOT", self.root / "unprepared"):
            for name in ("rl1", "rl2"):
                for mode in ("train", "eval"):
                    with self.subTest(stage=name, mode=mode), self.assertRaisesRegex(ValueError, launcher.MIGRATION):
                        args = launcher.parser().parse_args(["--stage", name, "--mode", mode])
                        launcher.build_plan(args)
                with self.assertRaisesRegex(ValueError, launcher.MIGRATION):
                    launcher.build_plan(self.args(name), run_root=self.runs)
            self.assertFalse(self.runs.exists())
            self.assertFalse((self.root / "unprepared").exists())

    def test_insertion_rejects_unmasked_checkpoint_in_training_and_evaluation(self):
        for mask in (None, [1.0] * 7, [0.0] * 6 + [1.0]):
            write_checkpoint(self.seed, mask=mask)
            for name in ("rl1", "rl2"):
                with self.subTest(mask=mask, stage=name):
                    with self.assertRaisesRegex(ValueError, "checkpoint must explicitly store action_mask"):
                        self.plan(name)
                    with self.assertRaisesRegex(ValueError, "checkpoint must explicitly store action_mask"):
                        launcher.build_plan(self.args(name, "eval", "--checkpoint", str(self.seed)))
        self.assertFalse(self.runs.exists())

    def test_insertion_requires_sidecar_for_seed_and_resume_even_without_manifest_hint(self):
        replay = self.seed_replay(contract=False)
        with self.assertRaisesRegex(ValueError, "Insertion replay requires its action-mask contract"):
            self.plan("rl1", "--seed-replay", str(replay))
        plan = self.plan()
        launcher.prepare_run(plan)
        launcher.replay_contract(plan.run_dir / "replay_journal.pkl").unlink()
        manifest_path = plan.run_dir / launcher.MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text())
        manifest["seed_replay_contract"] = None
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "seeded replay contract is missing"):
            launcher.build_plan(self.args(), run_root=self.runs)

    def test_original_all_coordinate_insertion_manifest_cannot_resume(self):
        plan = self.plan("rl1", "--run-name", "earbud_chain_rl1_v1")
        launcher.prepare_run(plan)
        manifest_path = plan.run_dir / launcher.MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text())
        manifest["identity"]["action_mask"] = [1.0] * 7
        manifest_path.write_text(json.dumps(manifest))
        before = manifest_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "partial or foreign"):
            launcher.build_plan(self.args("rl1", "train", "--run-name", plan.run_dir.name), run_root=self.runs)
        self.assertEqual(manifest_path.read_bytes(), before)

    @unittest.skipUnless(importlib.util.find_spec("omegaconf"), "Run integration with limb/.venv/bin/python")
    def test_generated_commands_match_checker_and_merged_robot_routes(self):
        import check_earbud_pipeline as pipeline

        modes = pipeline.merged_modes()
        for mode in ("train", "eval"):
            pipeline.check_mode(mode, modes[mode])
            replies = {f"http://127.0.0.1:{pipeline.SFT_PORT}/healthz": b"OK",
                       "http://127.0.0.1:8114/openapi.json": {"paths": {"/segment": {}}}}
            checkpoints = {}
            runs = {}
            for name, stage in launcher.STAGES.items():
                with self.subTest(mode=mode, stage=name):
                    checkpoint_option = "--seed-checkpoint" if mode == "train" else "--checkpoint"
                    plan = launcher.build_plan(self.args(name, mode, checkpoint_option, str(self.seed)),
                                               run_root=self.runs)
                    # Reproduce only argparse's scalar/boolean handling for health
                    # metadata. The actual learner (and torch) is never imported.
                    values = {}
                    flags = iter(plan.command[2:])
                    booleans = {"--no-learner", "--no-with-replay", "--no-wandb",
                                "--with-replay", "--wait-for-new-data", "--require-action-mask"}
                    for flag in flags:
                        values[flag] = True if flag in booleans else next(flags)
                    health = {key: int(values["--" + key.replace("_", "-")]) for key in
                              ("chunk_len", "action_dim", "z_dim", "proprio_dim", "hidden")}
                    health.update(skill=values["--skill"], run_name=values.get("--run-name"),
                                  checkpoint=values["--ckpt"], updates=1,
                                  action_mask=[float(v) for v in values["--action-mask"].split(",")]
                                  if "--action-mask" in values else [1.0] * health["action_dim"],
                                  require_action_mask=values.get("--require-action-mask", False),
                                  control_side=None, visual_feature=None, execute_steps=None,
                                  replay_journal=values.get("--replay-journal", ""),
                                  learner_enabled=not values.get("--no-learner", False))
                    expected_run = values.get("--run-name")
                    pipeline.check_actor(health, name, "training" if mode == "train" else "evaluation",
                                         expected_run, values["--ckpt"])
                    spec = pipeline.STAGES[name]
                    checkpoints[name] = values["--ckpt"]
                    runs[name] = expected_run or f"test_{name}"
                    replies[f"http://127.0.0.1:{values['--port']}/healthz"] = health
                    client = modes[mode]["agent"][spec["prefix"] + "rl_client"]
                    self.assertEqual(client["url"], f"http://127.0.0.1:{values['--port']}/infer")
                    self.assertEqual(client["action_dim"], health["action_dim"])
                    self.assertEqual(stage.skill, spec["skill"])
                    self.assertEqual(client["deterministic"], mode == "eval")
                    collector = modes[mode]["agent"][spec["prefix"] + "collector"]
                    if mode == "train":
                        launcher.prepare_run(plan)
                        self.assertEqual(collector["push_url"], values["--replay-url"] + "/extend")
                        self.assertEqual(Path(values["--ckpt"]).parent, Path(values["--replay-journal"]).parent)
                        replies[values["--replay-url"] + "/stats"] = {
                            "journal_path": values["--replay-journal"], "size": 10,
                            "action_mask": health["action_mask"],
                            "require_action_mask": health["require_action_mask"]}
                    else:
                        self.assertIsNone(collector)
                        self.assertNotIn("--run-name", values)
                        self.assertNotIn("--replay-journal", values)
            with patch.object(pipeline, "RUNS_ROOT", self.runs), \
                 patch.object(pipeline, "get_service", side_effect=lambda url, *a, **kw: replies[url]) as read, \
                 patch.object(pipeline, "get_sft_metadata", return_value={}), \
                 patch.object(pipeline, "check_sft_metadata"):
                pipeline.check_services("training" if mode == "train" else "evaluation",
                                        run_names=runs, checkpoints=checkpoints)
                self.assertEqual(read.call_count, 8 if mode == "train" else 5)


if __name__ == "__main__":
    unittest.main()

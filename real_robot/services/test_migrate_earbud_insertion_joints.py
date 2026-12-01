"""Offline insertion action correction: no services, CUDA, or real artifacts."""
import copy
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import migrate_earbud_insertion_joints as migration


def rows():
    result = []
    # Repeated episode IDs across runs are legal; only within-episode continuity
    # matters. The first episode is successful, the second is a short failure.
    for step, done, success in ((0, False, 1), (1, True, 1), (0, True, 0)):
        action = np.full((25, 7), .125, dtype=np.float32)
        action[:, 6] = -.375
        rewards = np.zeros(25, dtype=np.float32)
        if done and success:
            rewards[-1] = 1
        row = dict(z_rl=np.ones(2048, np.float32), next_z_rl=np.zeros(2048, np.float32),
                   proprio=np.arange(14, dtype=np.float32), next_proprio=np.ones(14, np.float32),
                   ref_chunk=np.full((25, 7), .8, np.float32),
                   next_ref_chunk=np.full((25, 7), .9, np.float32),
                   action_chunk=action, rewards=rewards, done=done, success=success,
                   episode_id=17, step_id=step, source=1, collection_phase="online_rl",
                   reward_source="human", arbitrary_extra={"preserved": [1, "yes"]})
        if not success:
            row["valid_steps"] = np.int32(10)
            action[10:] = 0
        result.append(row)
    return result


def read_rows(path):
    result = []
    with path.open("rb") as stream:
        while stream.peek(1):
            result.append(pickle.load(stream))
    return result


class InsertionMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.state = {name: (migration.ChunkActor if name.startswith("actor") else migration.QNet)(
            2048, 14, 25, 7, hidden=512).state_dict() for name in migration.NETWORKS}
        cls.state.update(updates=3210, param_version=1605, action_mask=[1.] * 7,
                         control_side=None, visual_feature=None, execute_steps=None)
        output = io.BytesIO()
        torch.save(cls.state, output)
        cls.checkpoint_bytes = output.getvalue()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.checkpoint, self.replay = self.base / "source.pt", self.base / "source.pkl"
        self.destination = self.base / "new_parent" / "earbud_chain_rl2_joints_v1"
        self.checkpoint.write_bytes(self.checkpoint_bytes)
        self.original_rows = rows()
        self.write_rows(self.original_rows)

    def write_rows(self, values):
        self.replay.write_bytes(b"".join(pickle.dumps(row) for row in values))

    def migrate(self, **kwargs):
        return migration.migrate_insertion(self.checkpoint, self.replay, self.destination,
                                           stage="rl2", **kwargs)

    def test_preserves_all_weights_joint_actions_labels_and_unknown_execution_lengths(self):
        source_bytes = self.replay.read_bytes()
        report = self.migrate()
        self.assertEqual(self.checkpoint.read_bytes(), self.checkpoint_bytes)
        self.assertEqual(self.replay.read_bytes(), source_bytes)
        self.assertEqual(report["replay"]["complete_episodes"], 2)
        self.assertEqual(report["replay"]["success_episodes"], 1)
        self.assertEqual(report["replay"]["failure_episodes"], 1)
        self.assertEqual(report["replay"]["nonzero_gripper_windows"], 3)
        self.assertEqual(report["replay"]["nonzero_gripper_entries"], 60)
        self.assertEqual(report["replay"]["legacy_unknown_valid_steps_windows"], 2)
        self.assertEqual(report["replay"]["explicit_valid_steps_windows"], 1)
        result = torch.load(self.destination / "learner.pt", map_location="cpu", weights_only=False)
        for name in migration.NETWORKS:
            for key, value in self.state[name].items():
                self.assertTrue(torch.equal(result[name][key], value), (name, key))
        self.assertEqual(result["updates"], 3210)
        self.assertEqual(result["param_version"], 1605)
        self.assertEqual(result["action_mask"], migration.JOINT_MASK)
        migrated = read_rows(self.destination / "replay_journal.pkl")
        for original, changed in zip(self.original_rows, migrated):
            self.assertEqual(set(changed), set(original) | {"action_mask"})
            for key, value in original.items():
                if key == "action_chunk":
                    np.testing.assert_array_equal(changed[key][:, :6], value[:, :6])
                    self.assertEqual(np.count_nonzero(changed[key][:, 6]), 0)
                elif isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(changed[key], value)
                else:
                    self.assertEqual(changed[key], value)
            self.assertEqual(changed["action_mask"], migration.JOINT_MASK)
        self.assertEqual(json.loads((self.destination / "replay_journal.pkl.contract.json").read_text()),
                         migration.identity())
        self.assertEqual(json.loads((self.destination / "migration.json").read_text()), report)
        stage = json.loads((self.destination / "earbud_stage.json").read_text())
        self.assertEqual(stage["stage"], "rl2")
        self.assertEqual(stage["skill"], "earbud_insert2_right")
        self.assertEqual(stage["identity"], migration.identity())
        self.assertEqual(stage["seed_sha256"]["learner.pt"], migration._sha(self.checkpoint_bytes))
        self.assertEqual(stage["seed_sha256"]["replay_journal.pkl"], migration._sha(source_bytes))
        for name, original in (("learner.pt", self.checkpoint), ("replay_journal.pkl", self.replay)):
            self.assertFalse((self.destination / name).samefile(original))
            self.assertEqual((self.destination / name).stat().st_nlink, 1)
            entry = report["destination"][str(self.destination / name)]
            self.assertEqual(entry["sha256"], migration._sha((self.destination / name).read_bytes()))

    def test_dry_run_validates_without_creating_parent_or_artifacts(self):
        report = self.migrate(dry_run=True)
        self.assertEqual(report["checkpoint"]["hidden"], 512)
        self.assertFalse(self.destination.parent.exists())

    def test_rl1_uses_the_same_action_fix_and_correct_launcher_stage(self):
        output = self.base / "earbud_chain_rl1_joints_v1"
        report = migration.migrate_insertion(self.checkpoint, self.replay, output, stage="rl1")
        manifest = json.loads((output / "earbud_stage.json").read_text())
        self.assertEqual(report["stage"], "rl1")
        self.assertEqual(manifest["stage"], "rl1")
        self.assertEqual(manifest["skill"], "earbud_insert_right")
        self.assertEqual(manifest["run_name"], output.name)
        self.assertEqual(manifest["identity"], migration.identity())
        self.assertEqual(manifest["seed_checkpoint"], str(self.checkpoint))
        self.assertEqual(manifest["seed_replay"], str(self.replay))
        self.assertIsNone(manifest["seed_replay_contract"])
        with self.assertRaisesRegex(ValueError, "stage"):
            migration.migrate_insertion(self.checkpoint, self.replay, self.destination, stage="rl0")

    def test_legacy_repeated_step_ids_preserve_distinct_windows(self):
        values = rows()
        values[1]["step_id"] = 0
        self.write_rows(values)
        report = self.migrate()
        changed = read_rows(self.destination / "replay_journal.pkl")
        self.assertEqual(report["replay"]["repeated_step_id_windows"], 1)
        self.assertEqual([r["step_id"] for r in changed], [0, 0, 0])
        self.assertEqual(report["replay"]["windows"], 3)

    def test_source_stage_manifest_rejects_cross_stage_and_foreign_owned_files(self):
        self.migrate()
        second_output = self.base / "another"
        checkpoint, replay = self.destination / "learner.pt", self.destination / "replay_journal.pkl"
        with self.assertRaisesRegex(ValueError, "stage or skill"):
            migration.migrate_insertion(checkpoint, replay, second_output, stage="rl1")
        manifest_path = self.destination / "earbud_stage.json"
        original = json.loads(manifest_path.read_text())
        for changes in ({"skill": "earbud_insert_right"}, {"checkpoint": "foreign.pt"},
                        {"replay_journal": "foreign.pkl"},
                        {"identity": migration.identity(migration.LEGACY_MASK)}):
            with self.subTest(changes=changes):
                manifest_path.write_text(json.dumps({**original, **changes}))
                with self.assertRaisesRegex(ValueError, "source stage manifest"):
                    migration.migrate_insertion(checkpoint, replay, second_output, stage="rl2")
                self.assertFalse(second_output.exists())
        manifest_path.write_text(json.dumps(original))
        migration.migrate_insertion(checkpoint, replay, second_output, stage="rl2")

    def test_existing_destination_symlink_and_source_hardlink_are_refused(self):
        self.destination.parent.mkdir()
        self.destination.mkdir()
        with self.assertRaises(FileExistsError):
            self.migrate()
        self.assertEqual(list(self.destination.iterdir()), [])
        self.destination.rmdir()
        self.destination.symlink_to(self.base / "missing")
        with self.assertRaises(FileExistsError):
            self.migrate()
        self.destination.unlink()
        self.replay.unlink()
        self.replay.hardlink_to(self.checkpoint)
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.migrate()
        self.assertFalse(self.destination.exists())

    def test_invalid_or_incomplete_replay_never_creates_output(self):
        variants = []
        def case(label, mutate):
            candidate = rows()
            mutate(candidate)
            variants.append((label, candidate))
        case("incomplete", lambda r: r.pop())
        # Drop the successful terminal transition, leaving a partial episode.
        variants[0] = ("incomplete", [rows()[0]])
        case("nonfinite", lambda r: r[0]["z_rl"].__setitem__(0, np.nan))
        case("wrong shape", lambda r: r[0].update(proprio=np.zeros(7)))
        case("range", lambda r: r[0]["action_chunk"].__setitem__((0, 0), 1.1))
        case("labels", lambda r: r[1].update(success=0))
        case("reward", lambda r: r[0]["rewards"].__setitem__(0, 1))
        case("terminal reward", lambda r: r[1]["rewards"].fill(0))
        case("id", lambda r: r[1].update(episode_id=99))
        case("step", lambda r: r[1].update(step_id=2))
        case("side", lambda r: r[0].update(control_side="right"))
        case("feature", lambda r: r[0].update(visual_feature="lego_left_wrist80_head20_v1"))
        case("execute", lambda r: r[0].update(execute_steps=10))
        case("mask", lambda r: r[0].update(action_mask=migration.JOINT_MASK))
        case("padding", lambda r: r[2]["action_chunk"].__setitem__((11, 0), .2))
        case("unknown null", lambda r: r[0].update(valid_steps=None))
        case("nonterminal short", lambda r: r[0].update(valid_steps=10))
        for label, candidate in variants:
            with self.subTest(label=label):
                self.write_rows(candidate)
                with self.assertRaises(ValueError):
                    self.migrate(dry_run=True)
                self.assertFalse(self.destination.parent.exists())
        self.write_rows(rows())
        with self.replay.open("ab") as stream:
            stream.write(pickle.dumps(rows()[0])[:-7])
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.migrate()
        self.assertFalse(self.destination.parent.exists())

    def test_bad_checkpoint_network_counter_and_identity_are_refused(self):
        for label in ("late_network", "missing_network", "counter", "feature", "mask", "hidden"):
            with self.subTest(label=label):
                state = copy.deepcopy(self.state)
                if label == "late_network":
                    state["q2_t"]["trunk.4.bias"][0] = float("nan")
                elif label == "missing_network":
                    del state["actor_t"]
                elif label == "counter":
                    state["updates"] = -1
                elif label == "feature":
                    state["visual_feature"] = "foreign"
                elif label == "mask":
                    state["action_mask"] = [0.] * 6 + [1.]
                else:
                    state["q1"]["trunk.0.weight"] = state["q1"]["trunk.0.weight"][:8]
                torch.save(state, self.checkpoint)
                with self.assertRaises(ValueError):
                    self.migrate()
                self.assertFalse(self.destination.parent.exists())

    def test_contract_and_already_migrated_sources_require_explicit_consistent_masks(self):
        sidecar = self.replay.with_name(self.replay.name + ".contract.json")
        sidecar.write_text(json.dumps(migration.identity(migration.LEGACY_MASK)))
        self.migrate(dry_run=True)
        sidecar.write_text(json.dumps(migration.identity()))
        with self.assertRaisesRegex(ValueError, "contract"):
            self.migrate()
        sidecar.unlink()
        state = dict(self.state, action_mask=migration.JOINT_MASK)
        torch.save(state, self.checkpoint)
        with self.assertRaisesRegex(ValueError, "explicit replay contract"):
            self.migrate()
        sidecar.write_text(json.dumps(migration.identity()))
        with self.assertRaisesRegex(ValueError, "explicit action_mask"):
            self.migrate()
        values = rows()
        for row in values:
            row["action_mask"] = list(migration.JOINT_MASK)
        self.write_rows(values)
        with self.assertRaisesRegex(ValueError, "nonzero gripper"):
            self.migrate()
        for row in values:
            row["action_chunk"][:, 6] = 0
        self.write_rows(values)
        report = self.migrate()
        self.assertEqual(report["replay"]["nonzero_gripper_entries"], 0)

    def test_changed_source_and_racing_destination_abort_publication(self):
        original_checkpoint = migration._checkpoint
        def changed_source(data):
            result = original_checkpoint(data)
            with self.replay.open("ab") as stream:
                stream.write(b"changed")
            return result
        with mock.patch.object(migration, "_checkpoint", side_effect=changed_source):
            with self.assertRaisesRegex(RuntimeError, "Source changed"):
                self.migrate()
        self.assertFalse(self.destination.parent.exists())
        self.write_rows(rows())
        original_publish = migration._publish_exclusive
        def conflict(staging, destination):
            destination.mkdir()
            return original_publish(staging, destination)
        with mock.patch.object(migration, "_publish_exclusive", side_effect=conflict):
            with self.assertRaises(FileExistsError):
                self.migrate()
        self.assertEqual(list(self.destination.iterdir()), [])
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])


if __name__ == "__main__":
    unittest.main()

"""One CPU/loopback integration check for arm7 versus gripper-only wire isolation."""
import contextlib
import http.client
import json
import pathlib
import pickle
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

import serve_replay
import subrl_rl_service

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "limb"))
from limb.agents.policy_learning.subtask.rl_policy_client import RLPolicyClient
from limb.agents.policy_learning.subtask.rollout_collector import RolloutCollector
from limb.vendor.openpi_client import msgpack_numpy

ARM7 = [1] * 7
GRIPPER = [0] * 6 + [1]
Z_DIM, CHUNK, EXECUTE = 4, 50, 25


@contextlib.contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield server.server_address
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


def request(address, path, payload):
    connection = http.client.HTTPConnection(*address, timeout=2)
    try:
        connection.request("POST", path, body=msgpack_numpy.Packer().pack(payload),
                           headers={"Content-Type": "application/octet-stream"})
        response = connection.getresponse()
        raw = response.read()
        if response.getheader("Content-Type") == "application/octet-stream":
            data = msgpack_numpy.unpackb(raw)
        elif response.getheader("Content-Type") == "application/json":
            data = json.loads(raw)
        else:
            data = raw.decode()
        return response.status, data
    finally:
        connection.close()


def replay_for(journal, side, feature, mask, strict):
    journal.with_name(journal.name + ".contract.json").write_text(json.dumps(dict(
        schema_version=1, control_side=side, visual_feature=feature, execute_steps=EXECUTE,
        z_dim=Z_DIM, proprio_dim=7, chunk_len=CHUNK, action_dim=7, action_mask=mask)))
    return serve_replay.create_replay_manager(
        capacity=10, journal=journal, control_side=side, visual_feature=feature,
        execute_steps=EXECUTE, action_mask=mask, require_action_mask=strict)


def actor_for(side, feature, mask, strict):
    # Exactly representable in the replay's float16 storage as well as float32.
    output = np.full((CHUNK, 7), .25, np.float32) * np.asarray(mask, np.float32)
    learner = SimpleNamespace(control_side=side, visual_feature=feature, execute_steps=EXECUTE,
                              action_mask=mask, param_version=1, updates=1,
                              infer=Mock(return_value=output))
    args = SimpleNamespace(require_action_mask=strict, no_learner=False)
    handler = subrl_rl_service.make_actor_handler(learner, args)
    return learner, output, ThreadingHTTPServer(("127.0.0.1", 0), handler)


class Arm7WireTests(unittest.TestCase):
    def test_full7_and_legacy_gripper_wire_isolation_for_both_arms(self):
        for side, feature in (("right", None), ("left", "lego_left_wrist80_head20_v1")):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
                root = pathlib.Path(tmp)
                identity = dict(control_side=side, visual_feature=feature, execute_steps=EXECUTE)
                feats = dict(z_rl=np.zeros(Z_DIM, np.float32), proprio=np.zeros(7, np.float32),
                             ref_chunk=np.zeros((CHUNK, 7), np.float32),
                             action_chunk=np.full((CHUNK, 7), .25, np.float32), valid_steps=EXECUTE)
                rewards = np.zeros(CHUNK, np.float32)
                rewards[EXECUTE - 1] = 1.
                row = dict(**feats, rewards=rewards, done=True,
                           next_z_rl=feats["z_rl"], next_proprio=feats["proprio"],
                           next_ref_chunk=feats["ref_chunk"], source=1, success=1, episode_id=0)
                journal = root / "arm7.pkl"
                replay = replay_for(journal, side, feature, ARM7, True)
                replay_address = stack.enter_context(running(serve_replay.create_replay_server(replay, port=0)))
                learner, expected, actor_server = actor_for(side, feature, ARM7, True)
                actor_address = stack.enter_context(running(actor_server))
                actor_url = f"http://{actor_address[0]}:{actor_address[1]}/infer"
                replay_url = f"http://{replay_address[0]}:{replay_address[1]}/extend"
                infer_payload = dict(**identity, z_rl=feats["z_rl"], proprio=feats["proprio"],
                                     ref_chunk=feats["ref_chunk"], deterministic=True)

                # Reject an old or missing identity before the actor is called.
                for mask in (None, GRIPPER):
                    payload = {**infer_payload, **({"action_mask": mask} if mask is not None else {})}
                    self.assertEqual(request(actor_address, "/infer", payload)[0], 400)
                learner.infer.assert_not_called()
                client = RLPolicyClient(mode="http", url=actor_url, deterministic=True,
                                        action_mask=ARM7, **identity)
                np.testing.assert_array_equal(client.infer_rlt(
                    feats["z_rl"], feats["proprio"], feats["ref_chunk"]), expected)
                self.assertEqual(learner.infer.call_count, 1)

                # Envelope failures and late row mismatches must not partially append.
                for mask in (None, GRIPPER):
                    payload = dict(**identity, transitions=[row])
                    if mask is not None:
                        payload["action_mask"] = mask
                    self.assertEqual(request(replay_address, "/extend", payload)[0], 400)
                    self.assertEqual(replay.stats()["adds_total"], 0)
                    self.assertEqual(replay.stats()["size"], 0)
                    self.assertFalse(journal.exists())
                self.assertEqual(request(replay_address, "/extend", dict(
                    **identity, action_mask=ARM7,
                    transitions=[{**row, "action_mask": ARM7}, {**row, "action_mask": GRIPPER}]))[0], 400)
                self.assertEqual(replay.stats()["adds_total"], 0)
                self.assertFalse(journal.exists())

                # Exercise the real collector's row and envelope stamping over HTTP.
                collector = RolloutCollector(out_dir=str(root / "collector_arm7"), push_url=replay_url,
                                             episode_log_url=None, action_mask=ARM7, **identity)
                collector.start_episode(0)
                collector.record_rl_transition(feats, rewards, True, feats, episode_success=True)
                collector.end_episode(post_log=False)
                self.assertEqual(collector.pushed_total, 1)
                self.assertEqual(replay.stats()["adds_total"], 1)
                with journal.open("rb") as stream:
                    recorded = pickle.load(stream)
                    self.assertEqual(recorded["action_mask"], ARM7)
                    self.assertEqual(recorded["control_side"], side)
                    np.testing.assert_array_equal(recorded["action_chunk"], feats["action_chunk"])
                status, batch = request(replay_address, "/sample", dict(
                    **identity, action_mask=ARM7, batch_size=1))
                self.assertEqual(status, 200)
                self.assertEqual(batch["control_side"], side)
                self.assertEqual(batch["visual_feature"], feature)
                self.assertEqual(batch["execute_steps"], EXECUTE)
                np.testing.assert_array_equal(batch["action_chunk"][0], feats["action_chunk"])
                self.assertEqual(request(replay_address, "/sample", dict(**identity, batch_size=1))[0], 400)

                # Existing gripper-only producers omit mask metadata. They still
                # work with their matching optional-mask stack, while explicit
                # arm7 traffic cannot enter either old actor or old replay.
                old_journal = root / "gripper.pkl"
                old_replay = replay_for(old_journal, side, feature, GRIPPER, False)
                old_replay_address = stack.enter_context(running(
                    serve_replay.create_replay_server(old_replay, port=0)))
                old_learner, old_expected, old_server = actor_for(side, feature, GRIPPER, False)
                old_actor_address = stack.enter_context(running(old_server))
                legacy_client = RLPolicyClient(
                    mode="http", deterministic=True, **identity,
                    url=f"http://{old_actor_address[0]}:{old_actor_address[1]}/infer")
                np.testing.assert_array_equal(legacy_client.infer_rlt(
                    feats["z_rl"], feats["proprio"], feats["ref_chunk"]), old_expected)
                self.assertEqual(old_learner.infer.call_count, 1)
                self.assertEqual(request(old_actor_address, "/infer", {
                    **infer_payload, "action_mask": ARM7})[0], 400)
                self.assertEqual(old_learner.infer.call_count, 1)
                old_collector = RolloutCollector(
                    out_dir=str(root / "collector_gripper"), episode_log_url=None, **identity,
                    push_url=f"http://{old_replay_address[0]}:{old_replay_address[1]}/extend")
                old_collector.start_episode(0)
                old_feats = {**feats, "action_chunk": old_expected}
                old_collector.record_rl_transition(old_feats, rewards, True, old_feats, episode_success=True)
                old_collector.end_episode(post_log=False)
                self.assertEqual(old_collector.pushed_total, 1)
                before = old_journal.read_bytes()
                self.assertEqual(request(old_replay_address, "/extend", dict(
                    **identity, action_mask=ARM7, transitions=[row]))[0], 400)
                self.assertEqual(old_replay.stats()["adds_total"], 1)
                self.assertEqual(old_journal.read_bytes(), before)
                self.assertEqual(request(old_replay_address, "/sample", dict(
                    **identity, batch_size=1))[0], 200)


if __name__ == "__main__":
    unittest.main()

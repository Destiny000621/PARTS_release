"""Earbud preflight must distinguish two same-shaped insertion actors."""
import json
import unittest
from unittest.mock import Mock, patch

import pathlib as _pathlib
import sys as _sys
_SERVICES_DIR = _pathlib.Path(__file__).resolve().parents[1]  # shared PARTS services
if str(_SERVICES_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SERVICES_DIR))

import parts_rl_service as service
from test_parts_control_side import invoke
from test_parts_service import args


class EarbudServiceMetadataTests(unittest.TestCase):
    def test_health_identifies_stage_and_artifacts_without_inference(self):
        a = args(skill="earbud_insert2_right", run_name="earbud_chain_rl2_v1",
                 ckpt="/tmp/rl2/learner.pt", replay_journal="/tmp/rl2/replay_journal.pkl",
                 no_learner=True)
        learner = service.PARTSLearner(a)
        result = invoke(service.make_actor_handler(learner, a), "/healthz", method="GET")
        health = json.loads(result.wfile.getvalue())
        self.assertEqual(result.status, 200)
        for key, value in dict(skill=a.skill, run_name=a.run_name, checkpoint=a.ckpt,
                               replay_journal=a.replay_journal, learner_enabled=False).items():
            self.assertEqual(health[key], value)
        self.assertEqual(learner.updates, 0)

    def test_eval_rejects_episode_posts_without_metrics_or_snapshots(self):
        a = args(no_learner=True)
        learner = service.PARTSLearner(a)
        tracking = Mock()
        handler = service.make_actor_handler(learner, a, tracking)
        with patch.object(service, "write_snapshot") as snapshot:
            for _ in range(25):
                result = invoke(handler, "/episode", b'{"reward": 1}')
                self.assertEqual(result.status, 403)
            snapshot.assert_not_called()
        tracking.log.assert_not_called()
        self.assertFalse(hasattr(learner, "episodes_posted"))


if __name__ == "__main__":
    unittest.main()

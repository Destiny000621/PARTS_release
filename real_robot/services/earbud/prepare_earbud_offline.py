"""Freeze trusted earbud runs and retain all successes plus 20% of failures.

Capture checkpoint files atomically and read a bounded, rechecked journal prefix.
Source services may append episodes while capture runs. No source file is changed,
and trailing unfinished episodes are counted but excluded from the frozen source.
Network weights and every selected transition field except episode_id are retained.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

_SERVICES_DIR = Path(__file__).resolve().parents[1]  # shared PARTS services
if str(_SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICES_DIR))

from migrate_earbud_insertion_joints import _publish_exclusive, _read_stable
from parts_offline_buffer import cmd_build, ep_success, load_episodes
from parts_rl_service import ChunkActor, QNet
from parts_side_contract import parse_valid_steps, parse_wire_action_mask

STAGES = {
    "rl0": ("earbud_chain_rl0_v1", "earbud_case_bimanual", 14, [1.] * 14),
    "rl1": ("earbud_chain_rl1_joints_v1", "earbud_insert_right", 7, [1.] * 6 + [0.]),
    "rl2": ("earbud_chain_rl2_joints_v1", "earbud_insert2_right", 7, [1.] * 6 + [0.]),
}
NETWORKS = ("actor", "actor_t", "q1", "q2", "q1_t", "q2_t")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def expected_identity(stage):
    _, _, action_dim, mask = STAGES[stage]
    return dict(schema_version=1, z_dim=2048, proprio_dim=14, chunk_len=25,
                action_dim=action_dim, action_mask=mask)


def check_identity(value, stage, label):
    for key in ("control_side", "visual_feature", "execute_steps"):
        if value.get(key) is not None:
            raise ValueError(f"{label}: unexpected {key}")
    for key, wanted in expected_identity(stage).items():
        if value.get(key) != wanted:
            raise ValueError(f"{label}: {key} must equal {wanted}")


def check_checkpoint(data, stage):
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a mapping")
    _, _, action_dim, mask = STAGES[stage]
    actual_mask = parse_wire_action_mask(checkpoint.get("action_mask"))
    if actual_mask is None and stage == "rl0":
        actual_mask = tuple(mask)
    if actual_mask != tuple(mask):
        raise ValueError(f"{stage}: checkpoint action mask mismatch")
    for key in ("control_side", "visual_feature", "execute_steps"):
        if checkpoint.get(key) is not None:
            raise ValueError(f"Checkpoint: unexpected {key}")
    for key in ("updates", "param_version"):
        if type(checkpoint.get(key)) is not int or checkpoint[key] < 0:
            raise ValueError(f"Checkpoint: invalid {key}")
    for network in NETWORKS:
        cls = ChunkActor if network.startswith("actor") else QNet
        with torch.device("meta"):
            expected = cls(2048, 14, 25, action_dim, hidden=512).state_dict()
        actual = checkpoint.get(network)
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Checkpoint: incompatible {network} schema")
        for key, wanted in expected.items():
            item = actual[key]
            if (not isinstance(item, torch.Tensor) or item.shape != wanted.shape
                    or not item.is_floating_point() or not torch.isfinite(item).all()):
                raise ValueError(f"Checkpoint: invalid {network}.{key}")
    return {key: checkpoint[key] for key in ("updates", "param_version")}


def scalar(row, key):
    value = np.asarray(row.get(key))
    if value.shape != ():
        raise ValueError(f"{key} must be scalar")
    return value.item()


def validate_prefix(data, stage):
    """Validate every captured row; return exact bytes through last done=True."""
    _, _, action_dim, mask = STAGES[stage]
    shapes = dict(z_rl=(2048,), next_z_rl=(2048,), proprio=(14,), next_proprio=(14,),
                  ref_chunk=(25, action_dim), next_ref_chunk=(25, action_dim),
                  action_chunk=(25, action_dim), rewards=(25,))
    stream = io.BytesIO(data)
    complete_end = 0
    episodes, current = [], []
    total = explicit_valid = repeated_steps = 0
    previous_step = episode_id = success_label = None
    while stream.tell() < len(data):
        try:
            row = pickle.load(stream)
        except Exception as exc:
            raise ValueError(f"Replay row {total}: truncated or invalid pickle") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Replay row {total}: expected mapping")
        for key, shape in shapes.items():
            value = np.asarray(row.get(key))
            if value.shape != shape or not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
                raise ValueError(f"Replay row {total}: invalid {key}")
        for key in ("control_side", "visual_feature", "execute_steps"):
            if row.get(key) is not None:
                raise ValueError(f"Replay row {total}: unexpected {key}")
        row_mask = parse_wire_action_mask(row.get("action_mask"))
        if row_mask is None and stage == "rl0":
            row_mask = tuple(mask)
        if row_mask != tuple(mask):
            raise ValueError(f"Replay row {total}: mask mismatch")
        action, reward = np.asarray(row["action_chunk"]), np.asarray(row["rewards"])
        if np.any(np.abs(action) > 1.000001) or np.any(action[:, np.asarray(mask) == 0]):
            raise ValueError(f"Replay row {total}: invalid normalized or inactive actions")
        done, success = scalar(row, "done"), scalar(row, "success")
        if done not in (False, True) or success not in (0, 1) or not np.isin(reward, [0, 1]).all():
            raise ValueError(f"Replay row {total}: invalid labels/rewards")
        row_id, step_id = scalar(row, "episode_id"), scalar(row, "step_id")
        if type(row_id) is not int or row_id < 0 or type(step_id) is not int or step_id < 0:
            raise ValueError(f"Replay row {total}: invalid IDs")
        if not current:
            episode_id, success_label = row_id, success
        if row_id != episode_id or success != success_label:
            raise ValueError(f"Replay row {total}: inconsistent episode metadata")
        if (not current and step_id != 0) or (current and step_id not in (previous_step, previous_step + 1)):
            raise ValueError(f"Replay row {total}: invalid step sequence")
        repeated_steps += int(bool(current) and step_id == previous_step)
        previous_step = step_id
        if (not done and np.any(reward)) or (done and int(reward.sum()) != success):
            raise ValueError(f"Replay row {total}: reward/terminal mismatch")
        if "valid_steps" in row:
            count = parse_valid_steps(row["valid_steps"], 25, done=done)
            if row["valid_steps"] is None or np.any(action[count:]) or np.any(reward[count:]):
                raise ValueError(f"Replay row {total}: invalid padded tail")
            explicit_valid += 1
        current.append(row)
        total += 1
        if done:
            episodes.append(current)
            current = []
            complete_end = stream.tell()
    if not episodes:
        raise ValueError("No complete replay episodes")
    successes = sum(ep_success(ep) for ep in episodes)
    return data[:complete_end], episodes, dict(
        captured_rows=total, complete_rows=total - len(current),
        complete_episodes=len(episodes), success_episodes=successes,
        failure_episodes=len(episodes) - successes, trailing_nonterminal_rows=len(current),
        trailing_bytes_excluded=len(data) - complete_end,
        captured_explicit_valid_steps_rows=explicit_valid,
        captured_repeated_step_id_rows=repeated_steps)


def read_journal_prefix(path):
    """Bound capture at open-time EOF and reject replacements/in-place changes."""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        data = stream.read(before.st_size)
        stream.seek(0)
        repeat = stream.read(before.st_size)
        after = os.fstat(stream.fileno())
    live = path.stat()
    if (len(data) != before.st_size or data != repeat or after.st_size < before.st_size
            or (before.st_dev, before.st_ino) != (live.st_dev, live.st_ino)):
        raise RuntimeError(f"Journal changed within captured prefix: {path}")
    return data, dict(captured_bytes=before.st_size, observed_bytes_after=after.st_size,
                      source_device=before.st_dev, source_inode=before.st_ino,
                      source_mtime_ns_at_capture=before.st_mtime_ns)


def verify_selection(source_episodes, selected_path, seed):
    selected, trailing = load_episodes(selected_path)
    success = [i for i, ep in enumerate(source_episodes) if ep_success(ep)]
    failure = [i for i, ep in enumerate(source_episodes) if not ep_success(ep)]
    rng = random.Random(seed)
    failures = sorted(rng.sample(failure, round(.2 * len(failure))))
    order = success + failures
    rng.shuffle(order)
    if trailing or len(selected) != len(order):
        raise ValueError("Reweighted episode count changed")
    for new_id, source_id in enumerate(order):
        original, output = source_episodes[source_id], selected[new_id]
        if len(original) != len(output):
            raise ValueError("Selected episode has changed row count")
        for before, after in zip(original, output):
            if before.keys() != after.keys():
                raise ValueError("Selected transition fields changed")
            for key in before:
                wanted = np.asarray(new_id, dtype=np.int64) if key == "episode_id" else before[key]
                if not np.array_equal(np.asarray(wanted), np.asarray(after[key])):
                    raise ValueError(f"Selected transition {key} changed")
    return dict(source_episode_indices_in_output_order=order,
                selected_failure_source_indices=failures, retained_success_source_indices=success,
                output_episodes=len(order), output_rows=sum(map(len, selected)),
                success_episodes=len(success), failure_episodes=len(failures))


def prepare_stage(source_dir, destination, *, stage, seed=0):
    """Publish one exclusive source + reweighted pair without launching training."""
    torch.set_num_threads(2)
    source_dir, destination = Path(source_dir).resolve(), Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing existing destination: {destination}")
    started = now()
    checkpoint, _ = _read_stable(source_dir / "learner.pt")
    counters = check_checkpoint(checkpoint, stage)
    metadata = {}
    for name in ("earbud_stage.json", "replay_journal.pkl.contract.json", "migration.json"):
        path = source_dir / name
        if path.exists():
            metadata[name], _ = _read_stable(path)
    manifest = json.loads(metadata["earbud_stage.json"])
    if manifest.get("stage") != stage or manifest.get("skill") != STAGES[stage][1]:
        raise ValueError("Source stage manifest mismatch")
    check_identity(manifest["identity"], stage, "Stage manifest")
    contract_name = "replay_journal.pkl.contract.json"
    if stage != "rl0" and contract_name not in metadata:
        raise ValueError("Insertion replay requires its action-mask sidecar")
    if contract_name in metadata:
        check_identity(json.loads(metadata[contract_name]), stage, "Replay contract")
    captured, journal_capture = read_journal_prefix(source_dir / "replay_journal.pkl")
    replay, episodes, counts = validate_prefix(captured, stage)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".prepare_earbud_", dir=destination.parent))
    try:
        frozen, weighted = staging / "source", staging / "reweighted"
        frozen.mkdir()
        weighted.mkdir()
        files = {"learner.pt": checkpoint, "replay_journal.pkl": replay, **metadata}
        for name, data in files.items():
            (frozen / name).write_bytes(data)
        buffer_log = io.StringIO()
        args = SimpleNamespace(src=frozen / "replay_journal.pkl", dst=weighted / "replay_journal.pkl",
                               n_failures=None, failure_frac=.2, min_failure_len=1,
                               dup_success=1, success_frac=.8, seed=seed, dry_run=False, tag=None)
        with redirect_stdout(buffer_log):
            cmd_build(args)
        selection = verify_selection(episodes, weighted / "replay_journal.pkl", seed)
        validate_prefix((weighted / "replay_journal.pkl").read_bytes(), stage)
        # Builder ran in an unpublished staging path; persist its final provenance.
        buffer_manifest = json.loads((weighted / "manifest.json").read_text())
        buffer_manifest["source"] = str(destination / "source" / "replay_journal.pkl")
        (weighted / "manifest.json").write_text(json.dumps(buffer_manifest, indent=2) + "\n")
        (weighted / "build.log").write_text(buffer_log.getvalue().replace(str(staging), str(destination)))
        report = dict(schema_version=1, stage=stage, started_utc=started, completed_utc=now(),
                      source_run=str(source_dir), checkpoint=counters,
                      capture_policy="saved checkpoint + bounded, rechecked complete journal prefix; active appends allowed",
                      source_checkpoint_may_lag_live_actor=True,
                      reweight=dict(failure_fraction=.2, min_failure_len=1, duplicate_success=1, seed=seed),
                      journal_capture={**journal_capture, "captured_sha256": digest(captured)},
                      source_counts=counts, selection=selection,
                      frozen_sha256={name: digest(data) for name, data in files.items()},
                      reweighted_sha256=digest((weighted / "replay_journal.pkl").read_bytes()))
        (staging / "capture.json").write_text(json.dumps(report, indent=2) + "\n")
        _publish_exclusive(staging, destination)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    source = args.source_dir or Path.home() / "subrl_runs" / STAGES[args.stage][0]
    print(json.dumps(prepare_stage(source, args.output_dir, stage=args.stage, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()

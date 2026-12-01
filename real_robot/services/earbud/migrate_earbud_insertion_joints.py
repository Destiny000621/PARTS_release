"""Copy trusted earbud insertion files into an explicitly joint-only continuation.

The six network state dictionaries and counters remain unchanged. Only replay
gripper residuals and checkpoint/replay action-mask metadata change. Stop source
writers or pass immutable snapshots; changing sources abort publication. This
utility never launches a service, loads CUDA, or rewrites source artifacts.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import tempfile

import numpy as np
import torch

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):  # task folder, shared services
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from parts_rl_service import ChunkActor, QNet
from parts_side_contract import parse_valid_steps, parse_wire_action_mask

JOINT_MASK = [1.0] * 6 + [0.0]
LEGACY_MASK = [1.0] * 7
NETWORKS = ("actor", "actor_t", "q1", "q2", "q1_t", "q2_t")
DIMS = dict(z_dim=2048, proprio_dim=14, chunk_len=25, action_dim=7)
UNSET_IDENTITY = ("control_side", "visual_feature", "execute_steps")


def identity(mask=JOINT_MASK):
    return {"schema_version": 1, **DIMS, "action_mask": list(mask)}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _fingerprint(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _read_stable(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Source must be a nonempty regular file: {path}")
    before = _fingerprint(path)
    data = path.read_bytes()
    if _fingerprint(path) != before or len(data) != before[2]:
        raise RuntimeError(f"Source changed while reading: {path}")
    return data, before


def _source_mask(value, label):
    mask = parse_wire_action_mask(value)
    if mask is None:
        mask = tuple(LEGACY_MASK)
    if mask not in (tuple(LEGACY_MASK), tuple(JOINT_MASK)):
        raise ValueError(f"{label}: expected legacy all-ones or joint-only insertion action_mask")
    return list(mask)


def _unset_identity(value, label):
    if any(value.get(key) is not None for key in UNSET_IDENTITY):
        raise ValueError(f"{label}: earbud insertion requires unset side/feature/execution identity")


def _checkpoint(data):
    # Sources are trusted local checkpoints, not arbitrary downloaded pickles.
    try:
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError("Cannot read checkpoint") from exc
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must be a dictionary")
    _unset_identity(state, "Checkpoint")
    mask = _source_mask(state.get("action_mask"), "Checkpoint")
    for name, expected in DIMS.items():
        if name in state and state[name] != expected:
            raise ValueError(f"Checkpoint {name} must equal {expected}")
    for name in ("updates", "param_version"):
        if type(state.get(name)) is not int or state[name] < 0:
            raise ValueError(f"Checkpoint {name} must be a nonnegative integer")
    for name in NETWORKS:
        cls = ChunkActor if name.startswith("actor") else QNet
        # Meta device builds only the expected schema, without allocating weights
        # or advancing the CPU RNG while inspecting a checkpoint.
        with torch.device("meta"):
            expected = cls(2048, 14, 25, 7, hidden=512).state_dict()
        incoming = state.get(name)
        if not isinstance(incoming, dict) or incoming.keys() != expected.keys():
            raise ValueError(f"Checkpoint {name}: incompatible network keys")
        for key, wanted in expected.items():
            actual = incoming[key]
            if (not isinstance(actual, torch.Tensor) or actual.shape != wanted.shape
                    or not actual.is_floating_point() or not torch.isfinite(actual).all()):
                raise ValueError(f"Checkpoint {name}.{key}: incompatible shape or nonfinite weights")
    converted = dict(state)
    converted["action_mask"] = list(JOINT_MASK)
    output = io.BytesIO()
    torch.save(converted, output)
    return output.getvalue(), mask, {
        **DIMS, "hidden": 512, "updates": state["updates"],
        "param_version": state["param_version"], "device": "cpu",
        "networks_preserved": list(NETWORKS),
    }


def _scalar(value, label):
    arr = np.asarray(value)
    if arr.shape != ():
        raise ValueError(f"{label} must be scalar")
    return arr.item()


def _integer(value, label):
    result = _scalar(value, label)
    if type(result) is not int or result < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return result


def _journal(data, mask):
    source, output = io.BytesIO(data), io.BytesIO()
    shapes = dict(z_rl=(2048,), next_z_rl=(2048,), proprio=(14,), next_proprio=(14,),
                  ref_chunk=(25, 7), next_ref_chunk=(25, 7), action_chunk=(25, 7), rewards=(25,))
    counts = dict(windows=0, complete_episodes=0, success_episodes=0, failure_episodes=0,
                  success_windows=0, failure_windows=0, nonzero_gripper_windows=0,
                  nonzero_gripper_entries=0, explicit_source_action_mask_windows=0,
                  explicit_valid_steps_windows=0, legacy_unknown_valid_steps_windows=0,
                  repeated_step_id_windows=0)
    pending = 0
    episode_id = episode_success = None
    previous_step = None
    while source.tell() < len(data):
        index = counts["windows"]
        try:
            row = pickle.load(source)
        except Exception as exc:
            raise ValueError(f"Replay row {index}: truncated or invalid pickle record") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Replay row {index}: expected a transition dictionary")
        _unset_identity(row, f"Replay row {index}")
        for key, shape in shapes.items():
            arr = np.asarray(row.get(key))
            try:
                valid = arr.shape == shape and np.isfinite(arr).all()
            except TypeError:
                valid = False
            if not valid:
                raise ValueError(f"Replay row {index}: invalid {key} shape or values")
        if row.get("action_mask") is not None:
            if list(parse_wire_action_mask(row["action_mask"])) != mask:
                raise ValueError(f"Replay row {index}: action_mask disagrees with checkpoint")
            counts["explicit_source_action_mask_windows"] += 1
        elif mask == JOINT_MASK:
            raise ValueError(f"Replay row {index}: joint-only source requires explicit action_mask")
        action, reward = np.asarray(row["action_chunk"]), np.asarray(row["rewards"])
        if np.any(np.abs(action) > 1.000001):
            raise ValueError(f"Replay row {index}: residual outside normalized [-1, 1]")
        if not np.isin(reward, [0, 1]).all():
            raise ValueError(f"Replay row {index}: rewards must be binary")
        done, success = _scalar(row.get("done"), "done"), _scalar(row.get("success"), "success")
        if done not in (False, True) or success not in (0, 1):
            raise ValueError(f"Replay row {index}: invalid done or missing binary success label")
        row_id = _integer(row.get("episode_id"), "episode_id")
        step_id = _integer(row.get("step_id"), "step_id")
        if not pending:
            episode_id, episode_success = row_id, success
        # Legacy RL1 journals sometimes advance observations while retaining the
        # same step ID. IDs are metadata, not a count of stored windows. Preserve
        # these rows and still reject missing starts, regressions, and gaps.
        valid_step = step_id == 0 if not pending else step_id in (previous_step, previous_step + 1)
        if row_id != episode_id or success != episode_success or not valid_step:
            raise ValueError(f"Replay row {index}: inconsistent episode IDs, labels, or step sequence")
        if pending and step_id == previous_step:
            counts["repeated_step_id_windows"] += 1
        previous_step = step_id
        if np.any(reward) and not done:
            raise ValueError(f"Replay row {index}: nonterminal reward")
        if done and int(np.sum(reward)) != success:
            raise ValueError(f"Replay row {index}: terminal reward disagrees with success")
        if "valid_steps" in row:
            if row["valid_steps"] is None:
                raise ValueError(f"Replay row {index}: explicit valid_steps cannot be null")
            valid_steps = parse_valid_steps(row["valid_steps"], 25, done=done)
            if np.any(action[valid_steps:]) or np.any(reward[valid_steps:]):
                raise ValueError(f"Replay row {index}: nonzero padded actions or rewards")
            counts["explicit_valid_steps_windows"] += 1
        else:
            # A zero-valued tail does not prove historical execution length.
            counts["legacy_unknown_valid_steps_windows"] += 1
        nonzero_grip = int(np.count_nonzero(action[:, 6]))
        if mask == JOINT_MASK and nonzero_grip:
            raise ValueError(f"Replay row {index}: joint-only source contains nonzero gripper actions")
        counts["nonzero_gripper_windows"] += int(nonzero_grip > 0)
        counts["nonzero_gripper_entries"] += nonzero_grip
        converted = dict(row)
        corrected = action.copy()
        corrected[:, 6] = 0
        converted["action_chunk"] = corrected
        converted["action_mask"] = list(JOINT_MASK)
        pickle.dump(converted, output, protocol=pickle.HIGHEST_PROTOCOL)
        pending += 1
        counts["windows"] += 1
        if done:
            counts["complete_episodes"] += 1
            kind = "success" if success else "failure"
            counts[kind + "_episodes"] += 1
            counts[kind + "_windows"] += pending
            pending = 0
    if not counts["windows"]:
        raise ValueError("Replay must contain complete labeled episodes")
    if pending:
        raise ValueError(f"Replay ends with {pending} nonterminal rows; wait for episode completion")
    return output.getvalue(), counts


def _publish_exclusive(staging, destination):
    """Linux's no-replace rename atomically publishes the entire new directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise RuntimeError("Atomic exclusive directory publication requires Linux renameat2")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staging), -100, os.fsencode(destination), 1) != 0:
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(f"Refusing existing output directory: {destination}")
        raise OSError(code, os.strerror(code), str(destination))


def migrate_insertion(checkpoint, replay, output_dir, *, stage, dry_run=False):
    """Validate and copy one complete source pair; dry runs never write files."""
    torch.set_num_threads(2)
    skills = {"rl1": "earbud_insert_right", "rl2": "earbud_insert2_right"}
    if stage not in skills:
        raise ValueError("stage must be rl1 or rl2")
    checkpoint, replay = (Path(p).expanduser().resolve() for p in (checkpoint, replay))
    destination = Path(output_dir).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing existing output directory: {destination}")
    destination = destination.resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", destination.name):
        raise ValueError("Output directory name must be a launcher-compatible simple run name")
    source_contract = replay.with_name(replay.name + ".contract.json")
    optional_inputs = {source_contract, checkpoint.parent / "earbud_stage.json",
                       replay.parent / "earbud_stage.json"}
    inputs = [checkpoint, replay] + sorted(path for path in optional_inputs
                                          if path.exists() or path.is_symlink())
    for i, path in enumerate(inputs):
        if any(path.exists() and other.exists() and os.path.samefile(path, other) for other in inputs[:i]):
            raise ValueError("Source checkpoint, replay and contract must be distinct files")
    raw = {path: _read_stable(path) for path in inputs}
    checkpoint_bytes, mask, checkpoint_report = _checkpoint(raw[checkpoint][0])
    for path in (path for path in inputs if path.name == "earbud_stage.json"):
        try:
            stage_manifest = json.loads(raw[path][0])
            if (stage_manifest["schema_version"] != 1 or stage_manifest["stage"] != stage
                    or stage_manifest["skill"] != skills[stage]):
                raise ValueError("stage or skill disagrees with --stage")
            expected_files = ((checkpoint, "checkpoint", "learner.pt"),
                              (replay, "replay_journal", "replay_journal.pkl"))
            for source, key, canonical in expected_files:
                if stage_manifest[key] != canonical or (source.parent == path.parent and source.name != canonical):
                    raise ValueError("owned checkpoint or replay filename disagrees with source")
            source_identity = stage_manifest["identity"]
            _unset_identity(source_identity, "Source stage manifest")
            if {key: source_identity[key] for key in identity(mask)} != identity(mask):
                raise ValueError("action identity disagrees with checkpoint")
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid source stage manifest {path}: {exc}") from exc
    if source_contract in raw:
        try:
            contract = json.loads(raw[source_contract][0])
            _unset_identity(contract, "Replay contract")
            if {key: contract[key] for key in identity(mask)} != identity(mask):
                raise ValueError("Replay contract dimensions/action_mask disagree with checkpoint")
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid source replay contract: {exc}") from exc
    elif mask == JOINT_MASK:
        raise ValueError("Joint-only source requires its explicit replay contract")
    replay_bytes, counts = _journal(raw[replay][0], mask)
    payloads = {
        "learner.pt": checkpoint_bytes,
        "replay_journal.pkl": replay_bytes,
        "replay_journal.pkl.contract.json": (json.dumps(identity(), indent=2) + "\n").encode(),
    }
    stage_manifest = dict(schema_version=1, stage=stage, skill=skills[stage],
                          run_name=destination.name, identity=identity(),
                          checkpoint="learner.pt", replay_journal="replay_journal.pkl",
                          seed_checkpoint=str(checkpoint), seed_replay=str(replay),
                          seed_replay_contract=str(source_contract) if source_contract in raw else None,
                          seed_sha256={"learner.pt": _sha(raw[checkpoint][0]),
                                       "replay_journal.pkl": _sha(raw[replay][0])})
    payloads["earbud_stage.json"] = (json.dumps(stage_manifest, indent=2) + "\n").encode()
    manifest = dict(schema_version=1, migration="earbud_insertion_joint_mask_v1", stage=stage,
                    source={str(path): dict(sha256=_sha(raw[path][0]), bytes=len(raw[path][0])) for path in inputs},
                    destination={str(destination / name): dict(sha256=_sha(data), bytes=len(data))
                                 for name, data in payloads.items()},
                    source_contract=identity(mask), destination_contract=identity(),
                    replay=counts, checkpoint=checkpoint_report,
                    assertions=dict(all_six_network_weights_preserved=True, counters_preserved=True,
                                    joint_actions_preserved=True, reference_chunks_preserved=True,
                                    observations_labels_source_and_ids_preserved=True,
                                    explicit_valid_steps_preserved=True, missing_valid_steps_not_inferred=True,
                                    replay_gripper_actions_zero=True, sources_unchanged=True),
                    optimizer_note="Historical service checkpoints contain no Adam state; resume initializes fresh optimizers.",
                    training_note="Critics retain learned weights and require continuation/evaluation after the action correction.")
    payloads["migration.json"] = (json.dumps(manifest, indent=2) + "\n").encode()

    def check_sources():
        if any(_fingerprint(path) != raw[path][1] for path in inputs):
            raise RuntimeError("Source changed during validation; stop writers or use immutable snapshots")
        if any((path.exists() or path.is_symlink()) != (path in raw) for path in optional_inputs):
            raise RuntimeError("Source replay contract or stage manifest changed during validation")

    check_sources()
    if dry_run:
        return manifest
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.migrating-", dir=destination.parent))
    try:
        for name, data in payloads.items():
            with (staging / name).open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        check_sources()
        _publish_exclusive(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("rl1", "rl2"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        report = migrate_insertion(**vars(args))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

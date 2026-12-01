"""Copy a verified LEGO gripper-only lineage into a new seven-axis lineage.

This is an explicit, offline migration of trusted local training files. It never
opens a service or changes the source. Journals without per-row action masks are
copied byte for byte; explicit masks alone are updated when present. Historical
joint residuals remain zero. Bounds are provenance, not schema-1 replay identity.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

# The existing service modules also support invocation directly from this folder.
for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):  # task folder, shared services
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from parts_rl_service import ChunkActor, QNet
from parts_side_contract import parse_valid_steps

GRIPPER_MASK = [0.0] * 6 + [1.0]
LEFT_FEATURE = "lego_left_wrist80_head20_v1"
NETWORKS = ("actor", "actor_t", "q1", "q2", "q1_t", "q2_t")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identity(side: str, mask: list[float]) -> dict:
    if side not in ("left", "right"):
        raise ValueError("control_side must be left or right")
    value = dict(schema_version=1, z_dim=2048, proprio_dim=7,
                 chunk_len=50, action_dim=7, action_mask=mask,
                 control_side=side, execute_steps=25)
    if side == "left":
        value["visual_feature"] = LEFT_FEATURE
    return value


def _fingerprint(path: Path) -> tuple:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _read_stable(path: Path) -> tuple[bytes, tuple]:
    before = _fingerprint(path)
    data = path.read_bytes()
    if _fingerprint(path) != before or len(data) != before[2]:
        raise RuntimeError(f"Source changed while reading: {path}")
    return data, before


def _scalar(value, name: str):
    result = np.asarray(value)
    if result.shape != ():
        raise ValueError(f"{name} must be scalar")
    return result.item()


def _inspect_journal(data: bytes, identity: dict) -> tuple[list[dict], dict]:
    rows, stream = [], io.BytesIO(data)
    while stream.tell() < len(data):
        try:
            item = pickle.load(stream)
        except (EOFError, pickle.UnpicklingError) as exc:
            raise ValueError("Replay has a truncated or invalid pickle record") from exc
        rows.extend(item if isinstance(item, list) else [item])
    if not rows:
        raise ValueError("Replay must contain complete labeled episodes")
    shapes = dict(z_rl=(2048,), next_z_rl=(2048,), proprio=(7,),
                  next_proprio=(7,), ref_chunk=(50, 7), next_ref_chunk=(50, 7),
                  action_chunk=(50, 7), rewards=(50,))
    episodes, pending, explicit_human_rows, success_field_rows, explicit_mask_rows = [], [], 0, 0, 0
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Replay row {index} is not a transition dictionary")
        for name, shape in shapes.items():
            arr = np.asarray(row.get(name))
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"Replay row {index}: invalid {name} shape or values")
        for name in ("control_side", "visual_feature", "execute_steps"):
            if row.get(name) != identity.get(name):
                raise ValueError(f"Replay row {index}: {name} identity mismatch")
        if "action_mask" in row:
            if not np.array_equal(np.asarray(row["action_mask"]), GRIPPER_MASK):
                raise ValueError(f"Replay row {index}: action_mask identity mismatch")
            explicit_mask_rows += 1
        action = np.asarray(row["action_chunk"])
        if np.any(action[:, :6] != 0):
            raise ValueError(f"Replay row {index}: nonzero joint residuals")
        if np.any(np.abs(action) > 1.000001):
            raise ValueError(f"Replay row {index}: residual outside normalized [-1, 1]")
        reward = np.asarray(row["rewards"])
        if not np.isin(reward, [0, 1]).all():
            raise ValueError(f"Replay row {index}: non-binary LEGO reward")
        done = _scalar(row.get("done"), "done")
        if done not in (False, True):
            raise ValueError(f"Replay row {index}: invalid done flag")
        parse_valid_steps(row.get("valid_steps"), 50, required=True, done=done)
        if "reward_source" in row:
            if row["reward_source"] != "human":
                raise ValueError(f"Replay row {index}: explicit reward_source is not human")
            explicit_human_rows += 1
        if "success" in row:
            success = _scalar(row["success"], "success")
            if success not in (0, 1):
                raise ValueError(f"Replay row {index}: episode is unlabeled")
            success_field_rows += 1
        pending.append(row)
        if done:
            won = any(np.any(np.asarray(r["rewards"]) > 0) for r in pending)
            if any("success" in r and bool(_scalar(r["success"], "success")) != won
                   for r in pending):
                raise ValueError(f"Episode ending at row {index}: success metadata disagrees with reward")
            episodes.append((len(pending), won))
            pending = []
    if pending:
        raise ValueError(f"Replay ends with {len(pending)} nonterminal rows; wait for episode completion")
    return rows, dict(windows=len(rows), complete_episodes=len(episodes),
                      success_episodes=sum(won for _, won in episodes),
                      failure_episodes=sum(not won for _, won in episodes),
                      success_windows=sum(n for n, won in episodes if won),
                      failure_windows=sum(n for n, won in episodes if not won),
                      trailing_partial_windows=0, explicit_human_reward_rows=explicit_human_rows,
                      explicit_action_mask_rows=explicit_mask_rows,
                      episode_success_metadata_rows=success_field_rows,
                      human_provenance_note="Human reward_source checked where present; absent provenance is not inferred.",
                      segmentation="Terminal boundaries, not globally unique episode_id; IDs and all labels preserved.")


def _migrate_row_masks(data: bytes, count: int) -> bytes:
    if not count:
        return data  # Current historical journals retain exact source bytes.
    source, destination = io.BytesIO(data), io.BytesIO()

    def update(row):
        if "action_mask" not in row:
            return row
        changed = dict(row)
        changed.setdefault("behavior_action_mask", copy.deepcopy(row["action_mask"]))
        changed["action_mask"] = [1.0] * 7
        return changed

    while source.tell() < len(data):
        item = pickle.load(source)
        converted = [update(row) for row in item] if isinstance(item, list) else update(item)
        pickle.dump(converted, destination, protocol=pickle.HIGHEST_PROTOCOL)
    return destination.getvalue()


def _convert_checkpoint(data: bytes, identity: dict, rows: list[dict], batch_size: int):
    # These are trusted local torch checkpoints, never downloaded pickle inputs.
    original = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if not isinstance(original, dict):
        raise ValueError("Checkpoint must be a dictionary")
    for name in ("action_mask", "control_side", "visual_feature", "execute_steps"):
        if original.get(name) != identity.get(name):
            raise ValueError(f"Checkpoint {name} does not match source replay")
    for name in ("updates", "param_version"):
        if type(original.get(name)) is not int or original[name] < 0:
            raise ValueError(f"Invalid checkpoint counter {name}")
    hidden = int(original["actor"]["trunk.0.weight"].shape[0])
    converted = copy.deepcopy(original)
    joint_indices = torch.arange(350) % 7 < 6
    indices = np.linspace(0, len(rows) - 1, min(batch_size, len(rows)), dtype=int)
    tensors = {key: torch.from_numpy(np.stack([np.asarray(rows[i][key], dtype=np.float32)
                                             for i in indices]))
               for key in ("z_rl", "proprio", "ref_chunk", "action_chunk")}
    checks = {}
    with torch.inference_mode():
        for name in NETWORKS:
            cls = ChunkActor if name.startswith("actor") else QNet
            before, after = (cls(2048, 7, 50, 7, hidden=hidden).cpu().eval() for _ in range(2))
            state = original[name]
            expected = before.state_dict()
            if state.keys() != expected.keys() or any(
                    state[k].shape != expected[k].shape or not torch.isfinite(state[k]).all()
                    for k in expected):
                raise ValueError(f"Checkpoint {name}: incompatible shape, keys or nonfinite weights")
            if cls is ChunkActor:
                converted[name]["trunk.4.weight"][joint_indices] = 0
                converted[name]["trunk.4.bias"][joint_indices] = 0
            else:
                converted[name]["a_proj.weight"][:, joint_indices] = 0
            before.load_state_dict(state, strict=True)
            after.load_state_dict(converted[name], strict=True)
            third = tensors["ref_chunk" if cls is ChunkActor else "action_chunk"]
            old, new = (net(tensors["z_rl"], tensors["proprio"], third) for net in (before, after))
            if not torch.isfinite(new).all():
                raise ValueError(f"Checkpoint {name}: nonfinite CPU probe")
            if cls is ChunkActor:
                if torch.count_nonzero(new[:, :, :6]) or not torch.equal(old[:, :, 6], new[:, :, 6]):
                    raise ValueError(f"Checkpoint {name}: joint-zero/gripper-preservation check failed")
                checks[name] = dict(joint_output_max_abs=0.0, gripper_max_abs_difference=0.0)
            else:
                if not torch.equal(old, new):
                    raise ValueError(f"Checkpoint {name}: zero-joint replay Q value changed")
                changed = third.clone()
                changed[:, :, :6] = .75
                if not torch.equal(new, after(tensors["z_rl"], tensors["proprio"], changed)):
                    raise ValueError(f"Checkpoint {name}: random joint-action sensitivity remains")
                checks[name] = dict(replay_q_max_abs_difference=0.0, new_joint_sensitivity=0.0)
    converted["action_mask"] = [1.0] * 7
    out = io.BytesIO()
    torch.save(converted, out)
    return out.getvalue(), dict(hidden=hidden, updates=original["updates"],
                               param_version=original["param_version"], device="cpu",
                               probe_transition_indices=indices.tolist(), networks=checks)


def migrate_arm7(source_journal, source_checkpoint, destination_journal,
                 destination_checkpoint, manifest_path, *, control_side: str,
                 joint_bound: float = .02, gripper_bound: float = .50,
                 probe_batch_size: int = 3) -> dict:
    """Validate, then exclusively write a new replay/checkpoint/manifest bundle.

    Stop writers or pass immutable snapshots. Existing identical destination bytes
    permit an interrupted migration to resume; divergent files always cause an
    error before any new file is written. The manifest is published last.
    """
    if not (math.isfinite(joint_bound) and 0 < joint_bound <= 1
            and math.isfinite(gripper_bound) and 0 < gripper_bound <= 1):
        raise ValueError("Bounds must be finite positive values <=1")
    if type(probe_batch_size) is not int or not 1 <= probe_batch_size <= 32:
        raise ValueError("probe_batch_size must be an integer in [1, 32]")
    sj, sc, dj, dc, mp = (Path(p).expanduser().absolute() for p in
                          (source_journal, source_checkpoint, destination_journal,
                           destination_checkpoint, manifest_path))
    source_contract = sj.with_name(sj.name + ".contract.json")
    destination_contract = dj.with_name(dj.name + ".contract.json")
    inputs, outputs = [sj, sc, source_contract], [dj, dc, destination_contract, mp]
    if len({p.resolve() for p in inputs + outputs}) != len(inputs + outputs):
        raise ValueError("Source and destination paths must all be distinct")
    if any(p.is_symlink() for p in outputs):
        raise ValueError("Destination files must not be symlinks")
    for index, path in enumerate(inputs + outputs):
        if path.exists() and any(other.exists() and os.path.samefile(path, other)
                                 for other in (inputs + outputs)[:index]):
            raise ValueError("Source and destination files must not share hard links")
    raw = {p: _read_stable(p) for p in inputs}
    identity = _identity(control_side, GRIPPER_MASK)
    if json.loads(raw[source_contract][0]) != identity:
        raise ValueError("Source must have the exact gripper-only LEGO H50/E25/P7/Z2048 identity")
    rows, counts = _inspect_journal(raw[sj][0], identity)
    checkpoint, validation = _convert_checkpoint(raw[sc][0], identity, rows, probe_batch_size)
    target_identity = _identity(control_side, [1.0] * 7)
    contract_bytes = (json.dumps(target_identity, indent=2) + "\n").encode()
    replay = _migrate_row_masks(raw[sj][0], counts["explicit_action_mask_rows"])
    payloads = {dj: replay, dc: checkpoint, destination_contract: contract_bytes}
    manifest = dict(schema_version=1, migration="lego_gripper_to_arm7_v1", control_side=control_side,
                    source={str(p): dict(sha256=_sha(raw[p][0]), bytes=len(raw[p][0])) for p in inputs},
                    destination={str(p): dict(sha256=_sha(data), bytes=len(data)) for p, data in payloads.items()},
                    source_contract=identity, destination_contract=target_identity,
                    replay=counts, checkpoint=validation,
                    residual_bounds=dict(source=[0.0] * 6 + [gripper_bound],
                                         destination=[joint_bound] * 6 + [gripper_bound],
                                         units="six joint radians, one normalized gripper width",
                                         note="Runtime configuration provenance; not an added replay identity field."),
                    assertions=dict(journal_byte_identical=replay == raw[sj][0],
                                    numerical_replay_arrays_unchanged=True,
                                    row_action_masks_updated=counts["explicit_action_mask_rows"],
                                    all_stored_joint_residuals_zero=True,
                                    actor_and_target_joint_outputs_zero=True, gripper_weights_and_predictions_preserved=True,
                                    all_critic_joint_input_columns_zero=True, counters_preserved=True,
                                    all_labels_and_episode_ids_preserved=True, sources_unchanged=True),
                    optimizer_note="Source service checkpoints have no Adam state; service resume initializes fresh optimizers.",
                    limitations=["Zero initial joint outputs do not imply safety after learning/exploration; new bounds must be configured.",
                                 "No robot evaluation or service restart performed by this utility."])
    payloads[mp] = (json.dumps(manifest, indent=2) + "\n").encode()
    for path, data in payloads.items():
        if path.exists() and (not path.is_file() or path.read_bytes() != data):
            raise FileExistsError(f"Refusing divergent destination: {path}")
    for path in inputs:
        if _fingerprint(path) != raw[path][1]:
            raise RuntimeError(f"Source changed during validation: {path}")
    for path, data in payloads.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise FileExistsError(f"Destination changed concurrently: {path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-journal", "source-checkpoint", "destination-journal",
                 "destination-checkpoint", "manifest-path"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--control-side", choices=("right", "left"), required=True)
    parser.add_argument("--joint-bound", type=float, default=.02)
    parser.add_argument("--gripper-bound", type=float, default=.50)
    parser.add_argument("--probe-batch-size", type=int, default=3)
    print(json.dumps(migrate_arm7(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()

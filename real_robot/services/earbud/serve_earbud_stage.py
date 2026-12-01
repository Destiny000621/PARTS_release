"""Continue an earbud stage from its existing checkpoint and replay buffer.

Run once per stage (rl0, rl1, rl2). The robot agent, not this launcher, sequences
the stages. --dry-run validates paths and prints a plan without importing torch,
starting a service, or writing files. Checkpoint tensors are validated by the
underlying service before it serves requests. RL1/RL2 require migrated joint-only
checkpoints and replay; their gripper coordinate is never trained. RL0 retains
its historical full action space. Missing replay never starts an empty run.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import pickle
import shlex
import shutil
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[3]
SERVICE = Path(__file__).resolve().parents[1] / "parts_rl_service.py"
RUNS_ROOT = Path.home() / "subrl_runs"
MANIFEST_NAME = "earbud_stage.json"


@dataclass(frozen=True)
class Stage:
    skill: str
    checkpoint_name: str
    action_dim: int
    actor_port: int
    replay_port: int
    replay_run: str
    warmup_episodes: int


STAGES = {
    "rl0": Stage("earbud_case_bimanual", "earbud_case_v1_learner.pt", 14, 9121, 9122,
                 "earbud_case_v1", 10),
    "rl1": Stage("earbud_insert_right", "earbud_insert_v6_learner.pt", 7, 9123, 9124,
                 "earbud_insert_v6_offsucc20", 25),
    "rl2": Stage("earbud_insert2_right", "earbud_insert2_v1_learner.pt", 7, 9125, 9126,
                 "earbud_insert2_v1", 25),
}
DEFAULT_RUN_NAMES = {name: f"earbud_chain_{name}{'_joints' if name != 'rl0' else ''}_v1"
                     for name in STAGES}
INSERTION_MASK = [1.0] * 6 + [0.0]
MIGRATION = "migrate_earbud_insertion_joints.py"


@dataclass(frozen=True)
class LaunchPlan:
    command: tuple[str, ...]
    mode: str
    stage: str
    run_dir: Path | None = None
    copies: tuple[tuple[Path, Path], ...] = ()
    manifest: dict | None = None
    resume: bool = False


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--mode", choices=("train", "eval"), required=True)
    p.add_argument("--dry-run", action="store_true", help="Validate and print only; no file writes or services")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--port", type=int, help="Override this stage's actor port")
    p.add_argument("--replay-port", type=int, help="Train only: override this stage's replay port")
    p.add_argument("--run-name", help="Train only: unique name below ~/subrl_runs; existing owned runs resume")
    p.add_argument("--seed-checkpoint", type=Path, help="New training run only: copy this compatible checkpoint; RL1/RL2 must be migrated")
    p.add_argument("--seed-replay", type=Path,
                   help="New training run only: override the stage's existing replay source; "
                        "copy the nonempty journal and its contract, when present")
    p.add_argument("--checkpoint", type=Path, help="Eval only: override RL0's historical or RL1/RL2's corrected default checkpoint")
    p.add_argument("--no-wandb", action="store_true", help="Disable training tracking; eval always disables it")
    p.add_argument("--utd", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--fixed-std", type=float, default=0.05)
    p.add_argument("--bc-weight", type=float, default=0.5)
    p.add_argument("--bc-fail-weight", type=float, default=0.5)
    p.add_argument("--q-weight", type=float, default=0.15)
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--ref-dropout", type=float, default=0.5)
    p.add_argument("--warmup-episodes", type=int,
                   help="Override the stage's episode threshold (RL0: 10; RL1/RL2: 25)")
    p.add_argument("--warmup-min", type=int, default=100)
    return p


def replay_contract(journal: Path) -> Path:
    return journal.with_name(journal.name + ".contract.json")


def identity(stage: Stage) -> dict:
    # Keep legacy side/feature/execution identities while explicitly disabling
    # insertion gripper learning in every corrected checkpoint and replay.
    return {"schema_version": 1, "z_dim": 2048, "proprio_dim": 14,
            "chunk_len": 25, "action_dim": stage.action_dim,
            "action_mask": list(INSERTION_MASK) if stage.action_dim == 7 else [1.0] * 14}


def migration_instruction(name: str) -> str:
    return (f"Prepare the corrected run first with {MIGRATION} --stage {name} "
            f"--checkpoint PATH --replay PATH --output-dir {RUNS_ROOT / DEFAULT_RUN_NAMES[name]}; "
            "unmasked insertion checkpoints/replay cannot be launched")


class _CheckpointMetadata(pickle.Unpickler):
    """Read a torch-save mask without importing torch or allocating tensors."""
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name in (
                "_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_parameter"):
            return lambda *args: None
        if module == "torch" and name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"unsupported checkpoint metadata global {module}.{name}")

    def persistent_load(self, value):
        return None  # storage bytes are never read


def check_insertion_checkpoint(path: Path, name: str) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [entry for entry in archive.infolist() if entry.filename.endswith("/data.pkl")]
            if len(entries) != 1 or entries[0].file_size > 8 * 1024 * 1024:
                raise ValueError("missing or oversized torch-save metadata")
            metadata = _CheckpointMetadata(io.BytesIO(archive.read(entries[0]))).load()
        if not isinstance(metadata, dict) or metadata.get("action_mask") != INSERTION_MASK:
            raise ValueError(f"checkpoint must explicitly store action_mask={INSERTION_MASK}")
    except (OSError, ValueError, TypeError, AttributeError, EOFError, pickle.UnpicklingError,
            zipfile.BadZipFile) as exc:
        raise ValueError(f"Incompatible insertion checkpoint {path}: {exc}. {migration_instruction(name)}") from exc


def checked_file(value: Path, label: str) -> Path:
    path = value.expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"{label} must be an existing nonempty file: {path}")
    return path


def check_contract(path: Path, expected: dict) -> None:
    try:
        raw = json.loads(path.read_text())
        actual = {key: raw[key] for key in expected}
        if any(raw.get(key) is not None for key in
               ("control_side", "visual_feature", "execute_steps")):
            raise ValueError("explicit side/feature/execution identity is incompatible with historical earbud actors")
        if actual != expected:
            raise ValueError(f"expected {expected}, got {actual}")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid earbud replay contract {path}: {exc}") from exc


def check_owned_output(path: Path, *, nonempty: bool = False) -> None:
    # A resumed learner must not save through an alias of an archived source.
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError(f"Run output must be an independent regular file: {path}")
    if nonempty:
        checked_file(path, "Run checkpoint")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_plan(args, *, run_root: Path | None = None) -> LaunchPlan:
    stage = STAGES[args.stage]
    actor_port = args.port if args.port is not None else stage.actor_port
    replay_port = args.replay_port if args.replay_port is not None else stage.replay_port
    if not (1 <= actor_port <= 65535 and 1 <= replay_port <= 65535) or actor_port == replay_port:
        raise ValueError("Actor and replay ports must be distinct integers in 1..65535")
    checked_file(SERVICE, "RL service")
    command = [sys.executable, str(SERVICE), "--device", args.device,
               "--port", str(actor_port), "--skill", stage.skill,
               "--z-dim", "2048", "--proprio-dim", "14", "--chunk-len", "25",
               "--action-dim", str(stage.action_dim), "--hidden", "512"]
    historical = ROOT / "checkpoints" / stage.skill / stage.checkpoint_name
    insertion = args.stage != "rl0"
    corrected_dir = RUNS_ROOT / DEFAULT_RUN_NAMES[args.stage]
    if insertion:
        command += ["--action-mask", "1,1,1,1,1,1,0", "--require-action-mask"]
    if args.mode == "eval":
        if args.run_name or args.seed_checkpoint or args.seed_replay or args.replay_port is not None:
            raise ValueError("Evaluation does not accept --run-name, --seed-checkpoint, --seed-replay or --replay-port")
        default_checkpoint = corrected_dir / "learner.pt" if insertion else historical
        if insertion and args.checkpoint is None and not default_checkpoint.is_file():
            raise ValueError(migration_instruction(args.stage))
        checkpoint = checked_file(args.checkpoint or default_checkpoint, "Evaluation checkpoint")
        if insertion:
            check_insertion_checkpoint(checkpoint, args.stage)
        command += ["--ckpt", str(checkpoint), "--no-learner", "--no-with-replay", "--no-wandb"]
        return LaunchPlan(tuple(command), "eval", args.stage)

    if args.checkpoint:
        raise ValueError("Training uses --seed-checkpoint for a new isolated run; --checkpoint is eval only")
    warmup_episodes = stage.warmup_episodes if args.warmup_episodes is None else args.warmup_episodes
    if args.utd < 1 or args.batch_size < 1 or warmup_episodes < 0 or args.warmup_min < 0:
        raise ValueError("Training batch/UTD must be positive and warmup counts nonnegative")
    if not 0 <= args.pos_frac <= 1 or not 0 <= args.ref_dropout <= 1:
        raise ValueError("--pos-frac and --ref-dropout must be in [0, 1]")
    if any(not 0 <= value < float("inf") for value in
           (args.fixed_std, args.bc_weight, args.bc_fail_weight, args.q_weight)):
        raise ValueError("Noise and loss weights must be finite and nonnegative")
    run_name = args.run_name or DEFAULT_RUN_NAMES[args.stage]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise ValueError("--run-name must be a simple directory name beginning with a letter or number")
    run_dir = (run_root if run_root is not None else RUNS_ROOT).expanduser() / run_name
    if run_dir.is_symlink():
        raise ValueError(f"Refusing a symlinked run directory: {run_dir}")
    run_dir = run_dir.resolve()
    checkpoint, journal = run_dir / "learner.pt", run_dir / "replay_journal.pkl"
    expected = {"schema_version": 1, "stage": args.stage, "skill": stage.skill,
                "run_name": run_name, "identity": identity(stage),
                "checkpoint": checkpoint.name, "replay_journal": journal.name}
    manifest_path = run_dir / MANIFEST_NAME
    copies = []
    manifest = None
    resume = run_dir.exists()
    if resume:
        if args.seed_checkpoint or args.seed_replay:
            raise ValueError("An existing run resumes its own files; seed options require a new --run-name")
        try:
            check_owned_output(manifest_path, nonempty=True)
            recorded = json.loads(manifest_path.read_text())
            if any(recorded.get(key) != value for key, value in expected.items()):
                raise ValueError("stage, dimensions, or owned file names do not match")
            check_owned_output(checkpoint, nonempty=True)
            if insertion:
                check_insertion_checkpoint(checkpoint, args.stage)
            check_owned_output(checkpoint.with_name(checkpoint.name + ".tmp"))
            check_owned_output(journal)
            contract = replay_contract(journal)
            check_owned_output(contract)
            seed_hash = recorded["seed_sha256"][checkpoint.name]
            if not isinstance(seed_hash, str) or not re.fullmatch("[0-9a-f]{64}", seed_hash):
                raise ValueError("seed checkpoint provenance is missing")
            if not journal.exists() or journal.stat().st_size == 0:
                raise ValueError("resume requires an existing nonempty replay journal; "
                                 "refusing to resume weights with an empty buffer")
            if (insertion or recorded.get("seed_replay_contract")) and not contract.exists():
                raise ValueError("seeded replay contract is missing")
            if (run_dir / "snapshots").is_symlink():
                raise ValueError("snapshot directory must not alias another run")
            if contract.exists():
                check_contract(contract, expected["identity"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Refusing partial or foreign run {run_dir}: {exc}; choose a fresh --run-name") from exc
    else:
        if insertion:
            # Only the migration utility establishes the first corrected run.
            # Other run names may fork corrected sources, never legacy defaults.
            if run_name == DEFAULT_RUN_NAMES[args.stage]:
                raise ValueError(migration_instruction(args.stage))
            if (args.seed_checkpoint is None or args.seed_replay is None) and not corrected_dir.is_dir():
                raise ValueError(migration_instruction(args.stage))
        default_seed = corrected_dir / "learner.pt" if insertion else historical
        seed = checked_file(args.seed_checkpoint or default_seed, "Seed checkpoint")
        if insertion:
            check_insertion_checkpoint(seed, args.stage)
        copies.append((seed, checkpoint))
        default_replay = ((corrected_dir if insertion else RUNS_ROOT / stage.replay_run)
                          / "replay_journal.pkl")
        replay_source = args.seed_replay or default_replay
        seed_replay = checked_file(replay_source, "Seed replay")
        seed_contract = replay_contract(seed_replay)
        copies.append((seed_replay, journal))
        if insertion and not seed_contract.is_file():
            raise ValueError(f"Insertion replay requires its action-mask contract: {seed_contract}. "
                             + migration_instruction(args.stage))
        if seed_contract.exists():
            check_contract(seed_contract, expected["identity"])
            copies.append((seed_contract, replay_contract(journal)))
        else:
            seed_contract = None
        manifest = {**expected, "seed_checkpoint": str(seed),
                    "seed_replay": str(seed_replay),
                    "seed_replay_contract": str(seed_contract) if seed_contract else None}

    command += ["--run-name", run_name, "--replay-url", f"http://127.0.0.1:{replay_port}",
                "--replay-journal", str(journal), "--ckpt", str(checkpoint),
                "--snapshot-dir", str(run_dir / "snapshots"),
                "--wandb-project", "subrl-yam-earbud", "--with-replay", "--wait-for-new-data"]
    for key in ("utd", "batch_size", "fixed_std", "bc_weight", "bc_fail_weight",
                "q_weight", "pos_frac", "ref_dropout", "warmup_min"):
        command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    command += ["--warmup-episodes", str(warmup_episodes)]
    if args.no_wandb:
        command.append("--no-wandb")
    return LaunchPlan(tuple(command), "train", args.stage, run_dir, tuple(copies), manifest, resume)


def prepare_run(plan: LaunchPlan) -> None:
    """Create only new, independently copied files; publish the manifest last."""
    if plan.mode != "train" or plan.resume:
        return
    assert plan.run_dir is not None and plan.manifest is not None
    plan.run_dir.parent.mkdir(parents=True, exist_ok=True)
    plan.run_dir.mkdir()  # exclusive: a concurrent or partial run is never replaced
    hashes = {}
    for source, destination in plan.copies:
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        hashes[destination.name] = sha256(destination)
    with (plan.run_dir / MANIFEST_NAME).open("x") as stream:
        json.dump({**plan.manifest, "seed_sha256": hashes}, stream, indent=2)
        stream.write("\n")


def describe(plan: LaunchPlan) -> None:
    print(f"{plan.stage.upper()} {plan.mode}: " +
          ("resume isolated run" if plan.resume else "create isolated run" if plan.run_dir else "read-only checkpoint actor"))
    if plan.run_dir and not plan.resume:
        print(f"CREATE {plan.run_dir}")
        for source, destination in plan.copies:
            print(f"COPY {source} -> {destination}")
        print(f"WRITE {plan.run_dir / MANIFEST_NAME}")
        if plan.manifest.get("seed_replay") and not plan.manifest.get("seed_replay_contract"):
            print("Seed replay has no contract; preserving its legacy status without certifying its identity.")
    print(shlex.join(plan.command))
    print("Checkpoint tensor compatibility is checked by the RL service at launch.", flush=True)


def main(argv=None) -> None:
    p = parser()
    args = p.parse_args(argv)
    try:
        plan = build_plan(args)
        describe(plan)
        if args.dry_run:
            return
        prepare_run(plan)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    os.execv(sys.executable, list(plan.command))


if __name__ == "__main__":
    main()

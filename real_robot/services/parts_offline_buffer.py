"""PARTS offline replay rebalancer: copy selected complete episodes.

The source journal is read-only. A separate output journal and manifest preserve
selected episode identities and the source action/arm/feature contract. Success
means a positive reward in an episode; episodes end at done=True. Incomplete
trailing episodes are excluded. Sampling is seeded and reproducible.

To retain every success and a random 20% of all failure episodes:
  python parts_offline_buffer.py build --src /path/to/replay_journal.pkl \
      --failure-frac 0.2 --min-failure-len 1 --seed 0 \
      --dst /path/to/new_run/replay_journal.pkl

A --min-failure-len greater than one excludes short failures before sampling.
The printed offline launch template uses separate scratch ports. Architecture,
loss settings, and checkpoint selection must match the chosen training lineage.
Legacy subrl_offline_buffer.py remains a compatible entry point.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import random
import shlex
import sys
import time

import numpy as np


def load_episodes(src: pathlib.Path):
    """Journal pickle stream -> list of episodes (list of transition dicts).
    Complete episodes end on done=True; a trailing partial is reported separately."""
    flat = []
    with open(src, "rb") as f:
        try:
            while True:
                o = pickle.load(f)
                flat.extend(o if isinstance(o, list) else [o])
        except EOFError:
            pass
    episodes, cur = [], []
    for tr in flat:
        cur.append(tr)
        if bool(np.asarray(tr.get("done")).any()):
            episodes.append(cur)
            cur = []
    return episodes, len(cur)   # (complete episodes, trailing partial count)


def ep_success(ep) -> bool:
    return any(float(np.asarray(t.get("rewards")).max()) > 0 for t in ep)


def describe(episodes, trailing: int, src: pathlib.Path) -> dict:
    succ = [i for i, ep in enumerate(episodes) if ep_success(ep)]
    fail = [i for i in range(len(episodes)) if i not in set(succ)]
    n_tr = sum(len(ep) for ep in episodes)
    s_tr = sum(len(episodes[i]) for i in succ)
    print(f"[buffer] {src}")
    print(f"[buffer]   episodes: {len(episodes)}  (success {len(succ)} / "
          f"failure {len(fail)}  -> {100 * len(succ) / max(1, len(episodes)):.0f}% success)")
    print(f"[buffer]   transitions: {n_tr}  (success-episode transitions "
          f"{s_tr} = {100 * s_tr / max(1, n_tr):.0f}%)")
    if trailing:
        print(f"[buffer]   note: {trailing} trailing non-terminal transitions ignored")
    lens_f = sorted(len(episodes[i]) for i in fail)
    if lens_f:
        print(f"[buffer]   failure episode lengths: min {lens_f[0]} / median "
              f"{lens_f[len(lens_f) // 2]} / max {lens_f[-1]}")
    return {"success": succ, "failure": fail}


def cmd_stats(args) -> None:
    episodes, trailing = load_episodes(args.src)
    idx = describe(episodes, trailing, args.src)
    for i, ep in enumerate(episodes):
        tag = "SUCCESS" if i in set(idx["success"]) else "failure"
        print(f"    ep{i:03d}  {tag}  {len(ep):4d} transitions")


def source_replay_contract(src: pathlib.Path, episodes) -> dict | None:
    """Preserve an explicit source lineage, checking its dimensions against data."""
    path = src.with_name(src.name + ".contract.json")
    from parts_side_contract import (require_control_side, require_visual_feature,
                                     require_execute_steps, parse_valid_steps)
    if not path.exists():
        # Explicit feature records cannot be stripped of their source contract.
        for episode in episodes:
            for transition in episode:
                try:
                    require_visual_feature(None, transition.get("visual_feature"), "legacy offline transition")
                    require_execute_steps(None, transition.get("execute_steps"), "legacy offline transition")
                    if "valid_steps" in transition:
                        parse_valid_steps(transition["valid_steps"], len(transition["ref_chunk"]),
                                          done=transition["done"])
                except ValueError as exc:
                    raise RuntimeError(f"Replay {src} is missing its visual feature contract: {exc}") from exc
        return None  # a derived legacy journal remains legacy, never relabeled
    from parts_rl_service import read_replay_contract
    contract = read_replay_contract(path)
    C, A = contract["chunk_len"], contract["action_dim"]
    shapes = {"z_rl": (contract["z_dim"],), "proprio": (contract["proprio_dim"],),
              "ref_chunk": (C, A), "action_chunk": (C, A), "rewards": (C,),
              "next_z_rl": (contract["z_dim"],), "next_proprio": (contract["proprio_dim"],),
              "next_ref_chunk": (C, A)}
    for episode in episodes:
        for transition in episode:
            try:
                require_control_side(contract.get("control_side"), transition.get("control_side"),
                                     "offline transition")
                require_visual_feature(contract.get("visual_feature"), transition.get("visual_feature"),
                                       "offline transition")
                require_execute_steps(contract.get("execute_steps"), transition.get("execute_steps"),
                                      "offline transition")
                parse_valid_steps(transition.get("valid_steps"), C,
                                  required=contract.get("execute_steps") is not None, done=transition["done"])
            except ValueError as exc:
                raise RuntimeError(f"Replay {src} disagrees with its side contract, visual feature or executed steps: {exc}") from exc
            for key, shape in shapes.items():
                actual = np.asarray(transition.get(key)).shape
                if actual != shape:
                    raise RuntimeError(f"Replay {src} disagrees with {path.name}: "
                                       f"{key} shape {actual}, expected {shape}")
    return contract


def cmd_build(args) -> None:
    episodes, trailing = load_episodes(args.src)
    try:
        contract = source_replay_contract(args.src, episodes)
    except RuntimeError as exc:
        sys.exit(f"[buffer] {exc}")
    idx = describe(episodes, trailing, args.src)
    succ, fail = idx["success"], idx["failure"]
    if not succ:
        sys.exit("[buffer] no success episodes in the source — nothing to weight toward")

    rng = random.Random(args.seed)

    # ---- choose failures ----------------------------------------------------
    eligible = [i for i in fail if len(episodes[i]) >= args.min_failure_len]
    dropped_short = len(fail) - len(eligible)
    n_succ_out = len(succ) * max(1, args.dup_success)
    if args.n_failures is not None:
        n_fail = min(args.n_failures, len(eligible))
    elif args.failure_frac is not None:
        n_fail = round(args.failure_frac * len(eligible))
    else:  # --success-frac target (episode-level, counting duplicates)
        t = args.success_frac
        if not (0.0 < t <= 1.0):
            sys.exit("[buffer] --success-frac must be in (0, 1]")
        n_fail = round(n_succ_out * (1.0 - t) / t)
        if n_fail > len(eligible):
            print(f"[buffer] target {t:.0%} needs {n_fail} failures but only "
                  f"{len(eligible)} eligible — using all {len(eligible)} "
                  f"(actual success frac "
                  f"{n_succ_out / (n_succ_out + len(eligible)):.0%}; raise "
                  f"--dup-success to push higher)")
            n_fail = len(eligible)
    chosen_fail = sorted(rng.sample(eligible, n_fail)) if n_fail else []

    # ---- assemble (seeded shuffle so classes interleave) --------------------
    plan = [("s", i) for i in succ for _ in range(max(1, args.dup_success))] \
         + [("f", i) for i in chosen_fail]
    rng.shuffle(plan)
    n_out_tr = sum(len(episodes[i]) for _, i in plan)
    frac = n_succ_out / max(1, len(plan))
    print(f"[buffer] plan: {n_succ_out} success (x{max(1, args.dup_success)} dup of "
          f"{len(succ)}) + {len(chosen_fail)} failure episodes "
          f"({dropped_short} short failures ineligible, < {args.min_failure_len}) "
          f"-> {len(plan)} episodes / {n_out_tr} transitions, "
          f"{frac:.0%} success episodes")
    if args.dry_run:
        print("[buffer] --dry-run: nothing written")
        return

    dst = args.dst
    if dst is None:
        tag = args.tag or f"off{round(frac * 100)}"
        dst = args.src.parent.parent / f"{args.src.parent.name}_{tag}" / "replay_journal.pkl"
    dst = pathlib.Path(dst).expanduser()
    if dst.resolve() == args.src.resolve():
        sys.exit("[buffer] dst == src — the master journal is never edited")
    if dst.exists():
        sys.exit(f"[buffer] {dst} already exists — refusing to overwrite; move it aside")
    contract_dst = dst.with_name(dst.name + ".contract.json")
    if contract_dst.exists():
        sys.exit(f"[buffer] {contract_dst} already exists — refusing to overwrite its lineage")
    dst.parent.mkdir(parents=True, exist_ok=True)

    n_tr = 0
    with open(dst, "xb") as f:
        for new_id, (_, i) in enumerate(plan):
            for tr in episodes[i]:
                tr = dict(tr)
                tr["episode_id"] = np.asarray(new_id, dtype=np.int64)
                pickle.dump(tr, f)
                n_tr += 1
    if contract is not None:
        with contract_dst.open("x") as stream:
            stream.write(json.dumps(contract, indent=2) + "\n")
        print(f"[buffer] preserved source action-space contract: {contract_dst}")

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(args.src), "source_episodes": len(episodes),
        "source_success": len(succ), "source_failure": len(fail),
        "seed": args.seed, "min_failure_len": args.min_failure_len,
        "dup_success": max(1, args.dup_success),
        "chosen_failure_src_ids": chosen_fail,
        "success_src_ids": succ,
        "out_episodes": len(plan), "out_transitions": n_tr,
        "out_success_frac": frac,
    }
    (dst.parent / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # verify: the written journal must re-segment to the same counts
    check, check_trailing = load_episodes(dst)
    n_check_succ = sum(ep_success(ep) for ep in check)
    assert len(check) == len(plan) and check_trailing == 0 and \
        n_check_succ == n_succ_out, "post-write verification failed"
    print(f"[buffer] wrote {dst}  ({len(plan)} episodes / {n_tr} transitions, "
          f"verified) + manifest.json")

    run = dst.parent.name
    contract_flags = "<arch + loss flags matching the lineage's training launch>"
    if contract is not None:
        mask = ",".join(str(int(value)) for value in contract["action_mask"])
        contract_flags = (f"--z-dim {contract['z_dim']} --proprio-dim {contract['proprio_dim']} "
                          f"--chunk-len {contract['chunk_len']} --action-dim {contract['action_dim']} "
                          f"--action-mask {mask} <hidden + loss flags matching the lineage>")
        if contract.get("control_side") is not None:
            contract_flags = f"--control-side {contract['control_side']} " + contract_flags
    replay_side_flag = (f" --control-side {contract['control_side']}"
                        if contract and contract.get("control_side") is not None else "")
    if contract and contract.get("visual_feature") is not None:
        feature_flag = f" --visual-feature {shlex.quote(contract['visual_feature'])}"
        replay_side_flag += feature_flag
        contract_flags = feature_flag.strip() + " " + contract_flags
    if contract and contract.get("execute_steps") is not None:
        execute_flag = f" --execute-steps {contract['execute_steps']}"
        replay_side_flag += execute_flag
        contract_flags = execute_flag.strip() + " " + contract_flags
    interpreter = shlex.quote(sys.executable)
    service_dir = pathlib.Path(__file__).resolve().parent
    replay_script = shlex.quote(str(service_dir / "serve_replay.py"))
    learner_script = shlex.quote(str(service_dir / "parts_rl_service.py"))
    print(f"""
[buffer] OFFLINE TRAINING TEMPLATE (fresh initialization, separate scratch ports):
  {interpreter} {replay_script} \\
      --port 9106 --journal {shlex.quote(str(dst))}{replay_side_flag} &
  {interpreter} {learner_script} \\
      --replay-url http://127.0.0.1:9106 --port 9105 --device cuda \\
      --run-name {shlex.quote(run)} --replay-journal {shlex.quote(str(dst))} \\
      --offline-updates 12000 --offline-ckpt-every 1500 --batch-size 512 --utd 25 \\
      {contract_flags}
  # candidates land in <snapshot_dir>/<skill>/offline/ ; evaluate ~10 varied
  # trials each and promote the winner by copying learner.pt.""")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--src", type=lambda s: pathlib.Path(s).expanduser(),
                       required=True, help="MASTER replay journal (read-only)")

    p = sub.add_parser("stats", help="per-episode success/failure table")
    common(p)

    p = sub.add_parser("build", help="write a rebalanced SEPARATE journal copy")
    common(p)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--success-frac", type=float, default=0.8,
                   help="TARGET success-episode fraction of the output "
                        "(default 0.8; failures are subsampled to reach it)")
    g.add_argument("--failure-frac", type=float, default=None,
                   help="keep this fraction of eligible failures "
                        "(earbud winner: 0.2)")
    g.add_argument("--n-failures", type=int, default=None,
                   help="keep exactly N failure episodes")
    p.add_argument("--dup-success", type=int, default=1,
                   help="repeat each success episode N times (oversampling — "
                        "use when successes are too few to hit the target)")
    p.add_argument("--min-failure-len", type=int, default=5,
                   help="failure episodes shorter than this are ineligible "
                        "(playbook: aborted stubs carry no signal)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dst", default=None,
                   help="output journal path (default: <src_dir>_<tag>/replay_journal.pkl)")
    p.add_argument("--tag", default=None, help="suffix for the derived dst dir name")
    p.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    if not args.src.exists():
        sys.exit(f"[buffer] source journal not found: {args.src}")
    (cmd_stats if args.cmd == "stats" else cmd_build)(args)


if __name__ == "__main__":
    main()

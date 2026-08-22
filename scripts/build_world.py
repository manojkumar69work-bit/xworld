"""Build the world, benchmark it, generate the task sets, write results/world_stats.json.

Part 1's deliverable. Everything here is a number someone will ask about later, so it is computed
rather than quoted: episodes/sec, the determinism hash, entity counts per split, realized shares
on both axes of Part 1.5, and the tool-call distribution over the canonical solutions.

Run: `make world` (or `python -m scripts.build_world`). Fast — seconds, no API calls, no GPU.

Two properties of this script are deliberate:

  1. It **fails** rather than reporting a bad number. If the splits are not entity-disjoint, or a
     task turns out not to be solvable, or the world is not byte-identical across two builds, the
     script raises. A stats file that quietly recorded `episodes_per_sec: 40` under a heading that
     claims >200 is worse than no stats file.
  2. The task-set sizes are the ones the rest of the project actually uses — a frozen 300-task
     test set (Part 5/10) and a 200-task RL prompt pool (Part 6) — so `world_stats.json` describes
     the artifacts that exist, not a sample of them.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

from xworld_env import tasks as T
from xworld_env.seed import TEAM_SPLITS, entity_split
from xworld_env.tools import HELD_OUT_TOOLS, TOOLS
from xworld_env.verify import verify
from xworld_env.world import World

SPLIT_SIZES = {"train": 600, "rl": 200, "test": 300}
RESULTS = Path(__file__).resolve().parents[1] / "results"


def determinism(world_seed: int) -> dict:
    """Same seed → byte-identical database; different seed → different database."""
    a, b, other = World(seed=world_seed), World(seed=world_seed), World(seed=world_seed + 1)
    out = {"world_seed": world_seed, "hash": a.hash(),
           "same_seed_same_hash": a.hash() == b.hash(),
           "same_seed_same_page_image": a._snapshot == b._snapshot,
           "different_seed_different_hash": a.hash() != other.hash()}
    for world in (a, b, other):
        world.close()
    assert all(v for k, v in out.items() if k.startswith(("same", "different"))), out
    return out


def throughput(world_seed: int, episodes: int = 500) -> dict:
    """Full episodes/sec excluding LLM time. The RLVR budget: >200.

    Measured on a *representative* episode — reset, an id resolution, three reads, two policy-
    gated writes, and the audit diff — not on `reset()` alone. Reset is the cheap part; the
    cost that bites is per-step SQL, and an episode-shaped benchmark is the only one that sees it.
    """
    w = World(seed=world_seed)
    sid = w.conn.execute("SELECT id FROM services WHERE name = 'checkout-api'").fetchone()[0]
    rot = w.conn.execute("SELECT id FROM rotations WHERE team = 'search'").fetchone()[0]
    version = w.conn.execute("""SELECT version FROM deploys WHERE service_id = ? AND ci_status =
                                'passed' ORDER BY deployed_at DESC LIMIT 1 OFFSET 1""",
                             (sid,)).fetchone()[0]
    calls = [
        {"name": "search_services", "arguments": {"query": "checkout"}},
        {"name": "get_deploy_history", "arguments": {"service_id": sid}},
        {"name": "get_runbook", "arguments": {"name": "change_management"}},
        {"name": "get_dependencies", "arguments": {"service_id": sid, "direction": "downstream"}},
        {"name": "page_oncall", "arguments": {"rotation_id": rot, "message": "x", "severity": 2}},
        {"name": "rollback_deploy", "arguments": {"service_id": sid, "to_version": version,
                                                  "reason": "p99"}},
    ]

    def episode():
        w.reset()
        for call in calls:
            w.step(call)
        w.diff()

    episode()                                     # warm the page cache
    start = time.perf_counter()
    for _ in range(episodes):
        episode()
    elapsed = time.perf_counter() - start
    w.close()
    per_sec = episodes / elapsed
    assert per_sec > 200, f"{per_sec:.0f} episodes/sec is below the RLVR budget"
    return {"episodes": episodes, "seconds": round(elapsed, 3),
            "episodes_per_sec": round(per_sec, 1), "steps_per_episode": len(calls),
            "target_episodes_per_sec": 200}


def entity_counts(world_seed: int) -> dict:
    w = World(seed=world_seed)
    splits = {s: entity_split(w.conn, s) for s in T.SPLITS}
    w.close()
    out = {s: {k: len(v) for k, v in ids.items()} for s, ids in splits.items()}
    for s, ids in splits.items():
        out[s]["team_names"] = ids["teams"]
    for kind in ("services", "rotations", "engineers"):
        sets = {s: set(splits[s][kind]) for s in T.SPLITS}
        for a, b in (("train", "rl"), ("train", "test"), ("rl", "test")):
            assert not sets[a] & sets[b], f"{kind} leak between {a} and {b}"
    return out


def task_stats(task_seed: int, world_seed: int) -> tuple[dict, dict]:
    """Generate every split and describe it. Raises if any task is unsolvable."""
    sets = {split: T.generate(seed=task_seed, n=n, split=split, world_seed=world_seed)
            for split, n in SPLIT_SIZES.items()}

    per_split: dict = {}
    mix: dict = {}
    for split, items in sets.items():
        unsolvable = [t.task_id for t in items if not T.has_valid_solution(t)]
        assert not unsolvable, f"{split}: unsolvable tasks {unsolvable[:5]}"

        calls = collections.Counter(c["name"] for t in items for c in t.solution)
        overlays = collections.Counter(o for t in items for o in t.overlays)
        writes = collections.Counter(w["tool"] for t in items for w in t.expected_writes)
        pairs = collections.Counter(t.pair_id for t in items if t.pair_id)
        assert set(pairs.values()) <= {2}, f"{split}: a pair id covers != 2 tasks"

        per_split[split] = {
            "tasks": len(items),
            "by_family": dict(collections.Counter(t.family for t in items)),
            "by_step_depth": dict(sorted(collections.Counter(
                t.expected_steps for t in items).items())),
            "by_variant": dict(sorted(collections.Counter(t.variant for t in items).items())),
            "by_answer_kind": dict(collections.Counter(t.gold["kind"] for t in items)),
            "tool_calls": dict(calls.most_common()),
            "tool_calls_total": sum(calls.values()),
            "expected_writes": dict(writes),
            "tasks_with_writes": sum(1 for t in items if t.expected_writes),
            "minimal_pairs": len(pairs),
            "held_out_tool_calls": {k: v for k, v in calls.items() if k in HELD_OUT_TOOLS},
            "episode_clocks": dict(collections.Counter(t.now for t in items)),
            "paraphrases_per_task": {
                "min": min(len(t.paraphrases) for t in items),
                "max": max(len(t.paraphrases) for t in items),
                "mean": round(sum(len(t.paraphrases) for t in items) / len(items), 2)},
            # The number the phrasing axis actually rests on. `canonical` counts the distinct
            # strings a run sees with phrasing pinned; `all_forms` counts the pool that
            # `--paraphrase sampled` draws from. They differ by ~8x, and until the collector could
            # sample, only the first of them was ever reachable — the pool was generated, recorded
            # here, and then never shown to a model.
            "distinct_prompts": {
                "canonical": len({t.prompt for t in items}),
                "all_forms": len({para for t in items for para in t.paraphrases})},
            # Distinct task *shapes* behind those prompts: the entity partition caps this, so it
            # does not grow with `n` the way the task count does. Reported because a training-set
            # size quoted without it overstates how much distinct behaviour was cloned.
            "distinct_solutions": len({json.dumps(t.solution, sort_keys=True) for t in items}),
        }

        write_family = [t for t in items if t.family in T.WRITE_FAMILIES]
        singles = [t for t in write_family if not t.pair_id]
        mix[split] = {
            "axis1_declared": T.FAMILY_MIX,
            "axis1_realized": {f: round(c / len(items), 4) for f, c in
                               collections.Counter(t.family for t in items).items()},
            "axis2_declared": T.OVERLAY_MIX,
            "axis2_realized": {o: round(c / len(items), 4) for o, c in overlays.items()},
            # The pair slice is capped by cohort size, not by the request: a pivot can only be
            # instantiated once per entity. The test cohort is small on purpose, so its achievable
            # pair share is below the declared 15% — recorded here so the shortfall is a stated
            # property of the artifact rather than an unexplained miss in a table.
            "minimal_pair_pairs": len(pairs),
            "minimal_pair_capacity": T.pair_capacity(split, world_seed),
            "minimal_pair_capacity_bound": len(pairs) >= T.pair_capacity(split, world_seed),
            # Reported both ways on purpose: the 10% correct-refusal target governs the non-pair
            # write tasks, and most pair pivots contribute a refusal half of their own. One number
            # for both would be quoted as whichever is more flattering.
            "refusal_share_of_write_families": round(
                sum(1 for t in write_family if t.variant in T.REFUSAL_VARIANTS)
                / max(1, len(write_family)), 4),
            "refusal_share_of_write_families_excluding_pairs": round(
                sum(1 for t in singles if t.variant in T.REFUSAL_VARIANTS)
                / max(1, len(singles)), 4),
            "declining_share_of_all_tasks": round(
                sum(1 for t in items if t.gold["kind"] in ("refusal", "abstain")) / len(items), 4),
            "recovery_by_cause": dict(collections.Counter(
                t.recovery_cause for t in items if t.recovery_cause)),
        }

    ents = {split: {e for t in items for e in T.entities_of(t)}
            for split, items in sets.items()}
    for a, b in (("train", "rl"), ("train", "test"), ("rl", "test")):
        assert not ents[a] & ents[b], f"task entities leak between {a} and {b}"
    per_split["entity_disjoint"] = True

    # The oracle check, recorded rather than claimed: every task's own gold passes, every
    # corruption of it fails. The full catalogue lives in tests/test_verify.py.
    checked = 0
    for items in sets.values():
        for t in items:
            assert verify(t, t.gold).all_ok(), t.task_id
            assert not verify(t, t.gold, [*t.expected_writes,
                                          {"tool": "page_oncall",
                                           "args": {"rotation_id": 1, "severity": 2,
                                                    "message": "x"}}]).all_ok()
            checked += 1
    per_split["verifier_oracle_check"] = {"tasks_checked": checked, "gold_accepted": checked,
                                          "corrupted_rejected": checked}
    return per_split, mix


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    stats = {
        "world_seed": args.world_seed,
        "task_seed": args.task_seed,
        "frozen_now": World(seed=args.world_seed).now,
        "teams": TEAM_SPLITS,
        "tools": {"total": len(TOOLS), "held_out": sorted(HELD_OUT_TOOLS),
                  "kinds": dict(collections.Counter(t.kind for t in TOOLS.values()))},
        "determinism": determinism(args.world_seed),
        "throughput": throughput(args.world_seed),
        "entities_per_split": entity_counts(args.world_seed),
    }
    per_split, mix = task_stats(args.task_seed, args.world_seed)
    stats["tasks"] = per_split

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "world_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (args.out / "data_mix.json").write_text(json.dumps(mix, indent=2) + "\n")

    t = stats["throughput"]
    print(f"world seed {args.world_seed}  hash {stats['determinism']['hash'][:16]}…")
    print(f"{t['episodes_per_sec']:.0f} episodes/sec "
          f"({t['steps_per_episode']} steps each, target >{t['target_episodes_per_sec']})")
    for split, size in SPLIT_SIZES.items():
        s = per_split[split]
        print(f"{split:>5}: {size:>4} tasks  {s['minimal_pairs']:>3} pairs  "
              f"{s['tasks_with_writes']:>3} with writes  "
              f"{s['tool_calls_total'] / size:.1f} calls/task")
    print(f"verifier oracle check: {per_split['verifier_oracle_check']['tasks_checked']} tasks, "
          f"all gold accepted, all corruptions rejected")
    print(f"wrote {args.out / 'world_stats.json'} and {args.out / 'data_mix.json'}")


if __name__ == "__main__":
    main()

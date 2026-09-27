"""Canonical demonstrations for the family the teacher cannot solve — and the dev set that grades them.

The first eval (100 frozen test tasks, `results/eval_test.json`) put the SFT student at 0/35 on
`policy_write`, and the cause is not the count of examples, it is their shape. The 34 teacher
episodes that survived the filter cover three write-shapes — `scale_service`, `silence_alert` and
the no-write refusal — and none of `rollback_deploy`, `page_oncall+rollback_deploy` or
`page_oncall+silence_alert`, which are 13 of those 35 test tasks. The teacher's own verified rate
on the family is ~8%, so collecting more buys more of the shapes it already produces.

Every task already carries its answer as a program: `task.solution` is the ordered tool calls the
generator replayed to derive the gold. This script replays that through the *same* `Agent` loop and
`verify()` collection uses, so a canonical episode has exactly the teacher's record shape and passes
exactly the teacher's filter. It is labelled `source="canonical"` and never `teacher` — the SFT
dataset reports it per source, and the README reports the arm that uses it as its own row. A model
trained on these is not distilled, and nothing downstream may say it was.

Three decisions:

  1. **Only tasks the teacher arm does not already cover.** `build_sft_dataset.select()` keeps one
     episode per task, fewest steps first, and a canonical replay is never longer than a verified
     teacher episode — so a canonical twin would quietly *replace* teacher examples, and the
     comparison would change two things at once.
  2. **The dev set is carved out here, from the same pool, before anything is replayed.** The
     frozen test set has had its looks (base and SFT). Whether this fix works is decided on train
     split tasks no arm has seen: `results/dev_policy_write.json`, graded with
     `make eval-dev`. Split per write-shape by task-id digest, so every shape is represented on
     both sides and a rebuild is byte-identical.
  3. **Outside `data/trajectories/`.** `build_sft_dataset.inputs()` pools every
     `data/trajectories/*_train*.jsonl` by default, so a file dropped there would leak into the
     teacher-only arm on the next `make dataset`. These live in `data/canonical/` and enter a
     dataset only when named with `--inputs`.

A blind script cannot recover from an injected failure, so tasks armed with the error-recovery
overlay may not verify; they are dropped and counted, never repaired.

Run: `make canonical` (free: no model, no network, no GPU).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

from distill.models import ScriptedModel
from distill.trajectory import write_jsonl
from scripts.collect_teacher import collect_one
from xworld_env import tasks as T
from xworld_env.world import World

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "data" / "sft"
OUT = ROOT / "data" / "canonical"
RESULTS = ROOT / "results"
SPLIT_SIZES = {"train": 600, "rl": 200, "test": 300}


def write_shape(task) -> str:
    """The writes a task demands, as one label. `(no write)` is the refusal variant."""
    return "+".join(sorted({w["tool"] for w in task.expected_writes})) or "(no write)"


def digest(task_id: str) -> str:
    return hashlib.sha1(task_id.encode()).hexdigest()


def covered_ids(tag: str) -> set[str]:
    """Task ids the teacher arm already trains or validates on."""
    ids = set()
    for part in ("fit", "val"):
        path = SFT / f"{tag}.{part}.jsonl"
        if not path.exists():
            sys.exit(f"{path.relative_to(ROOT)} not found — run `make dataset` first; the "
                     f"canonical set is defined relative to what the teacher arm covers")
        ids |= {json.loads(line)["task_id"] for line in path.read_text().splitlines() if line}
    return ids


def partition(tasks: list, covered: set[str], *, dev_per_shape: int,
              canon_per_shape: int) -> tuple[dict, dict]:
    """Per write-shape: the first `dev_per_shape` uncovered tasks by digest are dev, the next
    `canon_per_shape` are replayed. Returns `({shape: [dev tasks]}, {shape: [canon tasks]})`."""
    by_shape = collections.defaultdict(list)
    for t in tasks:
        if t.task_id not in covered:
            by_shape[write_shape(t)].append(t)
    dev, canon = {}, {}
    for shape, items in sorted(by_shape.items()):
        items.sort(key=lambda t: digest(t.task_id))
        dev[shape] = items[:dev_per_shape]
        canon[shape] = items[dev_per_shape:dev_per_shape + canon_per_shape]
    return dev, canon


def replay(task, world: World):
    """The canonical solution through the collection loop. `task.solution` stops short of the
    terminal call — the generator appends `finish(render_gold(task))` at replay time — so the
    script has to as well."""
    finish = {"name": "finish", "arguments": {"answer": T.render_gold(task)}}
    model = ScriptedModel(list(task.solution) + [finish], name="canonical")
    # attempt=0 samples a paraphrase exactly as teacher collection does, so the canonical arm is
    # not the only one trained on a single surface form per task.
    return collect_one(task, model, world, max_steps=len(task.solution) + 1, attempt=0,
                       source="canonical")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="policy_write")
    ap.add_argument("--teacher-tag", default="train",
                    help="the teacher-only dataset whose tasks are excluded (data/sft/<tag>.*)")
    ap.add_argument("--dev-per-shape", type=int, default=8)
    ap.add_argument("--canon-per-shape", type=int, default=12)
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    args = ap.parse_args()

    tasks = [t for t in T.generate(seed=args.task_seed, n=SPLIT_SIZES["train"], split="train",
                                   world_seed=args.world_seed)
             if t.family == args.family]
    covered = covered_ids(args.teacher_tag)
    dev, canon = partition(tasks, covered, dev_per_shape=args.dev_per_shape,
                           canon_per_shape=args.canon_per_shape)

    world = World(seed=args.world_seed)
    kept, dropped = [], collections.Counter()
    for shape in canon:
        for task in canon[shape]:
            traj = replay(task, world)
            if traj.verified():
                kept.append(traj)
            else:
                dropped[shape] += 1
    world.close()

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.family}_train.jsonl"
    write_jsonl(out, kept)

    kept_by_shape = collections.Counter(write_shape(t) for t in tasks
                                        if t.task_id in {k.task_id for k in kept})
    stats = {
        "family": args.family, "split": "train", "source": "canonical",
        "task_seed": args.task_seed, "world_seed": args.world_seed,
        "teacher_tag": args.teacher_tag, "teacher_covered_in_family":
            sum(t.task_id in covered for t in tasks),
        "tasks_in_family": len(tasks),
        "dev_per_shape": args.dev_per_shape, "canon_per_shape": args.canon_per_shape,
        "canonical_kept": len(kept),
        "canonical_by_shape": dict(sorted(kept_by_shape.items())),
        "dropped_unverified_by_shape": dict(sorted(dropped.items())),
        "dev": {"n": sum(len(v) for v in dev.values()),
                "by_shape": {s: len(v) for s, v in dev.items()},
                "task_ids": sorted(t.task_id for v in dev.values() for t in v)},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"canonical_{args.family}.json").write_text(json.dumps(stats, indent=2) + "\n")
    (RESULTS / f"dev_{args.family}.json").write_text(json.dumps(
        {"split": "train", "family": args.family, "task_ids": stats["dev"]["task_ids"]},
        indent=2) + "\n")

    print(f"{len(tasks)} {args.family} tasks in train, {stats['teacher_covered_in_family']} "
          f"covered by the teacher arm")
    print(f"  canonical: kept {len(kept)}, dropped {sum(dropped.values())} unverified")
    for shape in canon:
        print(f"    {shape:<30} canon {kept_by_shape.get(shape, 0):>3}   dev {len(dev[shape]):>3}")
    print(f"  → {out.relative_to(ROOT)}")
    print(f"  → results/canonical_{args.family}.json, results/dev_{args.family}.json")


if __name__ == "__main__":
    main()

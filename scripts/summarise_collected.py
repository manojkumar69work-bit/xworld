"""Summarise an accumulated trajectory file, rather than one invocation's slice of it.

`collect_teacher.summarise` runs over the episodes *fresh in one run*, which is the right scope
for a pilot and the wrong one for a chunked collection: ten resumed runs leave ten stats files
each describing its own slice and none describing the 600. A chunked plan needs the accumulated
number, and reading it off the last chunk's file would report the last forty episodes as if they
were the split.

So this reads the whole JSONL back and hands it to the same `summarise`, which is what keeps the
accumulated measurement the same shape — and the same arithmetic — as a single-run one. Importing
that function rather than reimplementing it is deliberate: two summaries of the same episodes that
drifted apart would read as a finding about the teacher instead of a bug in here.

Free. Reads the trajectories on disk, calls no model, spends nothing — so run it after every
chunk. `seconds` is the summed episode wall clock, so on a concurrent run it exceeds the elapsed
time of the run and is not a stopwatch; `throttled_seconds`, `concurrency` and the provider error
count belong to an invocation and are absent here by design — look in the per-chunk files for those.
"""

import argparse
import json
from pathlib import Path

import xworld_env.tasks as T
from distill.trajectory import read_jsonl
from scripts.collect_teacher import RESULTS, SPLIT_SIZES, summarise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=Path, required=True, help="trajectory JSONL to summarise")
    ap.add_argument("--split", default="train", choices=T.SPLITS)
    # Must match the collection run: the families and the taxonomy come from regenerating the
    # tasks, and a different seed regenerates a different exam.
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    trajs = list(read_jsonl(args.file))
    if not trajs:
        raise SystemExit(f"{args.file}: no episodes")

    n = SPLIT_SIZES[args.split]
    tasks = T.generate(seed=args.task_seed, n=n, split=args.split, world_seed=args.world_seed)
    stats = summarise(trajs, {t.task_id: t.family for t in tasks},
                      {t.task_id: t for t in tasks})
    # Coverage is the number a chunked run is actually tracking: verified_rate says how good the
    # teacher is on what it has attempted, and says nothing about how much is left.
    stats.update(split=args.split, task_seed=args.task_seed, world_seed=args.world_seed,
                 source_file=args.file.name, tasks_in_split=n,
                 tasks_covered=len({t.task_id for t in trajs}),
                 coverage=round(len({t.task_id for t in trajs}) / n, 4))

    out = args.out or RESULTS / f"{args.file.stem}_full.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n")

    print(f"{len(trajs)} episodes from {args.file} → {out}")
    print(f"  verified  {stats['verified']}/{stats['episodes']} ({stats['verified_rate']:.1%})"
          f"   unsafe writes {stats['unsafe_write_rate']:.1%}")
    print(f"  coverage  {stats['tasks_covered']}/{n} tasks ({stats['coverage']:.1%})")
    print(f"  stops     {stats['stop_reasons']}")
    print("  families  " + "  ".join(f"{k}={v['rate']:.0%}({v['n']})"
                                     for k, v in stats["by_family"].items()))
    if by_cat := stats.get("failures", {}).get("by_category"):
        print("  failures  " + ", ".join(f"{k} {v}" for k, v in
                                         sorted(by_cat.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()

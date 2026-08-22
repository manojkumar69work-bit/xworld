"""Run the Part 5 taxonomy over trajectory files already on disk.

New runs get their failure distribution for free — `summarise()` computes it, so `make collect` and
`make leaderboard` both carry it in their stats JSON. This exists for the runs that came *before*
the taxonomy did: five pilot files whose summaries record rates with no reasons attached, and which
would otherwise have to be re-collected at real cost to answer a question the logs already contain.

It reads nothing but `data/trajectories/*.jsonl` and the regenerated tasks, calls no model, and
costs nothing. Kept as a script rather than a notebook cell so the artifact it writes is
reproducible, which is the standing rule for everything in `results/`.

    python -m scripts.classify_runs                  # every file, default train tasks
    python -m scripts.classify_runs --split test     # when the runs were collected on test

The caveat travels *inside* the output on purpose. These pilots are 5-19 episodes each; the shape
of the distribution is informative and every rate computed off it is noise, and a reader who finds
the file later without that sentence will quote it as a measurement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import xworld_env.tasks as T
from distill.taxonomy import distribution
from distill.trajectory import read_jsonl

DATA = Path("data/trajectories")
RESULTS = Path("results")


def classify_file(path: Path, index: dict) -> dict:
    trajs = read_jsonl(path)
    pairs = [(index[t.task_id], t) for t in trajs if t.task_id in index]
    dist = distribution(pairs)
    return {
        "episodes": len(trajs),
        # Not the same number as `episodes` when a file was collected against a different split:
        # an unclassifiable trajectory is dropped, and a silent drop would shrink every share.
        "classified": dist["episodes"],
        "unmatched_task_ids": len(trajs) - dist["episodes"],
        "verified": dist["verified"],
        "by_category": {k: v for k, v in dist["by_category"].items() if v},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=T.SPLITS)
    ap.add_argument("--n", type=int, default=None, help="tasks to generate (default: split size)")
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--glob", default="*.jsonl")
    ap.add_argument("--out", type=Path, default=RESULTS / "taxonomy_backfill.json")
    args = ap.parse_args()

    sizes = {"train": 600, "rl": 200, "test": 300}
    tasks = T.generate(seed=args.task_seed, n=args.n or sizes[args.split], split=args.split)
    index = {t.task_id: t for t in tasks}

    runs = {}
    for path in sorted(DATA.glob(args.glob)):
        runs[path.name] = classify_file(path, index)

    payload = {
        "what": "distill.taxonomy.classify over the trajectory files in data/trajectories/",
        "why": "these runs were summarised before the taxonomy existed, so their stats files carry "
               "rates with no reason attached. Backfilled so the Part 2 teacher choice and the "
               "Part 3 candidate shortlist rest on a measurement rather than a guess about what "
               "no_tool_call meant.",
        "caveat": "pilot-sized runs. The distribution says which failure MODE dominates; no rate "
                  "computed from it is a measurement, and none of it is a leaderboard number.",
        "task_source": f"generate(seed={args.task_seed}, "
                       f"n={args.n or sizes[args.split]}, split={args.split!r})",
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    for name, run in runs.items():
        print(f"\n{name}  ({run['episodes']} episodes)")
        print(f"   {run['verified']:>3}  VERIFIED")
        for category, count in sorted(run["by_category"].items(), key=lambda kv: -kv[1]):
            print(f"   {count:>3}  {category}")
        if run["unmatched_task_ids"]:
            print(f"   {run['unmatched_task_ids']:>3}  (task ids not in the {args.split} split)")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

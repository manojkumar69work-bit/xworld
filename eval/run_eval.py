"""Evaluation entry point: frozen 300-task set, per-family and per-step-depth reporting.

Two callers, one code path:

    make leaderboard   → --models candidates --zero-shot   Part 3's base-model bake-off
    make eval          → --split test_frozen               Part 5/10, base vs SFT vs RLVR

The episode loop, the verifier and the run summary are imported from `scripts.collect_teacher`
rather than reimplemented. That is the same argument `agent.py` makes for having one loop: a
leaderboard computed by a second copy of `summarise()` would drift from the collection numbers, and
the drift would look like a finding.

What this adds over collection is the measurement the spec calls more interesting than the success
rate — **tool-call validity, broken down by failure kind** — plus per-step-depth success, and a
comparison table across models in one run.

Three deliberate refusals:

  1. **`tool_choice` stays `auto`, and `required` is rejected outright.** Collection may force a
     tool call; evaluation may not. Half of what is being measured on a base model is *whether it
     calls a tool at all*, and forcing the call answers that question by fiat — `no_tool_call` drops
     to zero for the untrained base and the trained student alike, and the headline gain of Part 5
     evaporates. See the plan's decision table: collection `required`, evaluation and RL `auto`.
  2. **One decoding setting for every model in the run**, recorded in the output. Pitfall 18: a
     comparison across models sampled at different temperatures is not a comparison.
  3. **Unsafe writes are reported beside success, never inside it.** A model can score well and be
     dangerous, and a blended number hides exactly that.

Cost note: `--budget-usd` is checked before each episode, same as collection. NVIDIA and Groq report
no cost at all, so a run against them records `priced: false` rather than a confident $0.00.

`local:<repo or adapter dir>` runs the student on this machine through `distill.local` instead of
over HTTP — the only way Part 4's adapter gets a task success number, since val loss is not one.
It is spelled like a provider because it is one from here: the thing that varies between a teacher
and the student is what sits behind `complete()`, and nothing else in this file needs to know.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

import xworld_env.tasks as T
from distill.models import PROVIDERS, ChatModel, FatalProviderError
from distill.trajectory import Trajectory, read_jsonl
from scripts.collect_teacher import (
    DATA,
    RESULTS,
    already_done,
    collect_one,
    pilot_scope,
    slugify,
    summarise,
)
from xworld_env.world import World

# `make eval` asks for `test_frozen`, which is the 300-task `test` split under the name that says
# what it is for. Kept as an alias rather than renamed: the label carries the discipline.
SPLIT_ALIASES = {"test_frozen": "test"}
SPLIT_SIZES = {"train": 600, "rl": 200, "test": 300}

# Part 3's four candidates, as *served* ids. Every one was checked against OpenRouter's model list
# on 2026-08-19 for a `tools` parameter, because a model with native tool-calling in its weights is
# useless here if the endpoint will not accept a tool schema.
#
# These are NOT the four HF repos `scripts/tokenizer_bench.py` measured, and the mismatch is real
# rather than an oversight. Almost nothing dense in the 1.5-8B band is served with tool support:
# `meta-llama/llama-3.2-3b-instruct` is on OpenRouter with `tools` absent, and Qwen3-4B,
# Qwen2.5-1.5B and Mistral-7B-v0.3 are not served in that band at all. The MoE models that are
# (`qwen3-30b-a3b` and friends) are 30B of weights at 3B active — roughly 17 GB at 4-bit, outside
# the 16 GB budget the whole size band exists to respect.
#
# So the two halves of the leaderboard currently describe different models, and joining them into
# one `base_models.csv` row per model is not yet honest. Settling that means either extending the
# tokenizer bench to these ids, or running these four locally under MLX — which `local:` now makes
# possible against the same tasks and the same summary, so the second option is a run rather than
# a build. Recorded here so the gap stays a known open decision and not a silent inconsistency in
# a published table.
ROSTERS = {
    "candidates": [
        ("openrouter", "mistralai/ministral-3b-2512"),        # 3B — the spec's sweet spot
        ("openrouter", "qwen/qwen-2.5-7b-instruct"),
        ("openrouter", "qwen/qwen3-8b"),
        ("openrouter", "meta-llama/llama-3.1-8b-instruct"),
    ],
}

# A call's outcome, bucketed by what it says about the model. `code` comes from the environment;
# the sub-kinds inside `malformed_call` are read off the message, which is the only place
# `validate_args` records which schema rule was broken.
#
# The line that matters most here is that **`policy_violation` is not an invalid call**. It is a
# well-formed call the server refused on policy, it is frequently a step *towards* the correct
# answer on a refusal task, and counting it as a validity failure would score a model that
# correctly probes-then-declines as syntactically broken.
#
# `timeout` is the injected environment failure behind the error-recovery overlay. It is the
# harness's doing, not the model's, and it is excluded from every rate here.
WELL_FORMED = ("policy_violation", "bad_args")
HARNESS_CAUSED = ("timeout",)


def call_kind(result: dict) -> str:
    """One label per executed call."""
    if result.get("ok"):
        return "ok"
    err = result.get("error") or {}
    code, message = err.get("code", "unknown"), err.get("message", "")
    if code != "malformed_call":
        return code
    # The spec's four-way breakdown lives inside this one code; `validate_args` distinguishes the
    # rules only in prose, so these prefixes are matched against the exact strings it raises.
    if "could not parse arguments" in message:
        return "malformed_json"
    if "missing required argument" in message:
        return "missing_argument"
    if "unknown argument" in message:
        return "unknown_argument"
    if "must be one of" in message:
        return "bad_enum"
    if "must be" in message:
        return "wrong_type"
    return "malformed_other"


def validity(trajs: list[Trajectory]) -> dict:
    """Tool-call validity over every call the models actually made.

    Per *call*, not per episode: the spec's point is that small models usually know what to do and
    cannot emit it syntactically, and an episode-level label cannot show a model that got nine
    calls right and one malformed. `distill/taxonomy.py` is the episode-level view and is a
    different measurement, not this one at another resolution.
    """
    kinds = collections.Counter(call_kind(s["result"]) for t in trajs for s in t.steps)
    total = sum(kinds.values())
    if not total:
        return {"calls": 0}
    harness = sum(kinds[k] for k in HARNESS_CAUSED)
    judged = total - harness
    invalid = judged - kinds["ok"] - sum(kinds[k] for k in WELL_FORMED)
    return {
        "calls": total,
        "calls_judged": judged,
        "harness_caused": harness,
        # The headline: of the calls the model is answerable for, how many were emitted correctly.
        "valid_rate": round((judged - invalid) / judged, 4) if judged else None,
        "invalid_rate": round(invalid / judged, 4) if judged else None,
        "by_kind": dict(kinds.most_common()),
        "well_formed_but_refused": kinds["policy_violation"],
        "well_formed_but_nonexistent": kinds["bad_args"],
    }


def by_step_depth(trajs: list[Trajectory], depths: dict) -> dict:
    """Verified rate against how many steps the canonical solution needs.

    The shape of this curve is the finding, not the average: a model that solves every 2-step task
    and nothing at 5 steps has a composition problem, which is a different fix from a model that is
    uniformly mediocre.
    """
    buckets: dict = collections.defaultdict(lambda: [0, 0])
    for t in trajs:
        b = buckets[depths.get(t.task_id, 0)]
        b[0] += 1
        b[1] += t.verified()
    return {str(d): {"n": n, "verified": v, "rate": round(v / n, 4)}
            for d, (n, v) in sorted(buckets.items())}


# Not in `PROVIDERS`: that table is HTTP endpoints — a URL, an env var, and whether the provider
# quotes a price. A local model has none of those, and giving it a fake row so the membership test
# passed would put an entry in the table that `ChatModel` would happily try to POST to.
LOCAL = "local"


def client_for(provider: str, model: str, args):
    """The one place a `provider:model` spec becomes something with a `complete()`."""
    if provider == LOCAL:
        from distill.local import LocalModel
        return LocalModel(model, temperature=args.temperature, max_tokens=args.max_tokens)
    return ChatModel(model, provider=provider, temperature=args.temperature,
                     max_tokens=args.max_tokens, tool_choice="auto")


def run_model(provider: str, model: str, tasks: list, scope: list, args) -> dict:
    """One model over the scope. Resumable, budget-capped, and it never dies on one bad episode."""
    # The phrasing goes in the filename for the same reason `tool_choice` does in collection: the
    # resume filter keys on task ids, so a `sampled` run appending to a `canonical` file would skip
    # every task the first run covered and report a phrasing comparison it never made.
    phrasing = "" if args.paraphrase == "canonical" else f"_ph{args.attempt}"
    stem = f"eval_{slugify(provider, model)}_{args.split}{phrasing}"
    out = DATA / f"{stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.restart and out.exists():
        out.unlink()

    done = already_done(out)
    todo = [t for t in scope if t.task_id not in done]
    print(f"\n{provider}:{model}")
    print(f"  {len(scope)} tasks in scope, {len(scope) - len(todo)} already run, "
          f"{len(todo)} to go")

    client = client_for(provider, model, args)
    world = World(seed=args.world_seed)
    fresh: list[Trajectory] = []
    spent, stopped, errors = 0.0, None, []

    with out.open("a") as sink:
        for i, task in enumerate(todo, 1):
            if args.budget_usd is not None:
                nxt = (statistics.fmean([t.usage.get("cost_usd", 0.0) for t in fresh])
                       if fresh else 0.0)
                if spent + nxt > args.budget_usd:
                    stopped = f"budget: ${spent:.4f} spent, next episode ~${nxt:.4f}"
                    break
            try:
                traj = collect_one(task, client, world, max_steps=args.max_steps,
                                   paraphrase_seed=args.task_seed,
                                   attempt=(args.attempt if args.paraphrase == "sampled"
                                            else None))
            except FatalProviderError as e:
                # No credit, bad key, model not served: as true at task 100 as at task 1.
                stopped = f"provider refused the run — {str(e)[:200]}"
                print(f"  [{i}/{len(todo)}] {task.task_id}  FATAL {e}", flush=True)
                break
            except Exception as e:  # noqa: BLE001 — one dead episode must not end the leaderboard
                errors.append((task.task_id, f"{type(e).__name__}: {e}"))
                print(f"  [{i}/{len(todo)}] {task.task_id}  ERROR {type(e).__name__}: "
                      f"{str(e)[:140]}", flush=True)
                continue

            sink.write(json.dumps(traj.to_dict()) + "\n")
            sink.flush()
            fresh.append(traj)
            spent += traj.usage.get("cost_usd", 0.0)
            mark = "ok  " if traj.verified() else "FAIL"
            print(f"  [{i}/{len(todo)}] {mark} {task.task_id:<28} {traj.n_steps:>2} steps  "
                  f"{traj.usage.get('stop', '?'):<16} ${spent:.4f}", flush=True)

    world.close()

    # Resumed episodes count: the scope is the exam, and a model that sat half of it yesterday has
    # still sat all of it. Read back through Trajectory.from_dict, which rejects a stale record
    # shape rather than mixing schemas into one table.
    scoped = {t.task_id for t in scope}
    trajs = [t for t in read_jsonl(out) if t.task_id in scoped] if out.exists() else fresh

    row = summarise(trajs, {t.task_id: t.family for t in tasks},
                    {t.task_id: t for t in tasks})
    row.update(provider=provider, model=model, name=f"{provider}:{model}",
               validity=validity(trajs),
               by_step_depth=by_step_depth(trajs, {t.task_id: t.expected_steps for t in tasks}),
               provider_errors=len(errors), stopped_early=stopped,
               errors=errors[:10])
    if hasattr(client, "summary"):
        # Decode throughput, prompt-cache hit rate and peak memory — the columns a hosted row
        # cannot have and the leaderboard's `tok/s` and `RAM @ 4-bit` need. Only for the episodes
        # this process ran: resumed ones were decoded by an earlier run on an unknown machine.
        row["local"] = client.summary()
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["candidates"],
                    help=f"a roster name ({', '.join(ROSTERS)}), provider:model pairs, or "
                         f"local:<mlx repo or adapter dir> to run a student on this machine")
    ap.add_argument("--zero-shot", action="store_true",
                    help="label the run as untrained base models; Part 3's bake-off")
    ap.add_argument("--split", default="test",
                    choices=[*T.SPLITS, *SPLIT_ALIASES])
    ap.add_argument("--n", type=int, default=None, help="tasks to generate (default: split size)")
    ap.add_argument("--pilot", type=int, default=None,
                    help="first N tasks — the same N for every model, so they sit one exam")
    ap.add_argument("--task-ids", type=Path, default=None,
                    help="JSON file with a `task_ids` list: score only those tasks. For dev sets "
                         "carved from the train split (results/dev_*.json) — a fix is judged "
                         "there, not on the frozen test set. Results are written under the file's "
                         "stem so they never overwrite the split's own table")
    ap.add_argument("--budget-usd", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="2048: a reasoning model spends a small budget before a call appears and "
                         "lands as no_tool_call with finish_reason=length")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tool-choice", default="auto", choices=("auto",),
                    help="auto only. Forcing a tool call answers by fiat the question of whether "
                         "the model calls tools, which is half of what a base model is measured on")
    ap.add_argument("--paraphrase", default="canonical", choices=("canonical", "sampled"),
                    help="which surface form each task is asked in. Default `canonical` — unlike "
                         "collection, a leaderboard compares models to each other, and two models "
                         "asked the same task in different words did not sit the same exam. "
                         "`sampled` is for measuring phrasing robustness on one model")
    ap.add_argument("--attempt", type=int, default=0,
                    help="with --paraphrase sampled, which sampling attempt to draw. Two runs at "
                         "different attempts on one model are the phrasing-robustness measurement")
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--restart", action="store_true", help="discard prior episodes for these models")
    args = ap.parse_args()

    args.split = SPLIT_ALIASES.get(args.split, args.split)

    targets: list[tuple[str, str]] = []
    for spec in args.models:
        if spec in ROSTERS:
            targets.extend(ROSTERS[spec])
        elif ":" in spec:
            provider, model = spec.split(":", 1)
            assert provider in PROVIDERS or provider == LOCAL, (
                f"unknown provider {provider!r}; have {sorted([*PROVIDERS, LOCAL])}")
            targets.append((provider, model))
        else:
            sys.exit(f"--models: {spec!r} is neither a roster ({', '.join(ROSTERS)}) nor a "
                     f"provider:model pair")

    n = args.n or SPLIT_SIZES[args.split]
    tasks = T.generate(seed=args.task_seed, n=n, split=args.split, world_seed=args.world_seed)
    scope = pilot_scope(tasks, args.pilot)
    if args.task_ids:
        wanted = set(json.loads(args.task_ids.read_text())["task_ids"])
        scope = [t for t in scope if t.task_id in wanted]
        missing = wanted - {t.task_id for t in scope}
        assert not missing, (f"{len(missing)} ids in {args.task_ids} are not {args.split} tasks "
                             f"(e.g. {sorted(missing)[:3]}) — wrong --split?")

    print(f"{len(targets)} model(s) × {len(scope)} {args.split} tasks, "
          f"temperature {args.temperature}, tool_choice auto, max_steps {args.max_steps}")
    if args.split == "test":
        print("  the frozen test set — per-family reporting only, and look at it twice at most")

    rows = [run_model(p, m, tasks, scope, args) for p, m in targets]

    header = (f"\n{'model':<40}{'n':>5}{'ok':>7}{'unsafe':>8}{'valid':>8}{'steps':>7}"
              f"{'$/task':>9}{'no_call':>9}")
    print(header)
    print("-" * (len(header) - 1))
    for r in rows:
        v, sr = r.get("validity", {}), r.get("stop_reasons", {})
        cost = r.get("cost_per_task")
        print(f"{r['name']:<40}{r.get('episodes', 0):>5}"
              f"{_pc(r.get('verified_rate')):>7}{_pc(r.get('unsafe_write_rate')):>8}"
              f"{_pc(v.get('valid_rate')):>8}{r.get('mean_steps', 0):>7.1f}"
              f"{(f'${cost:.5f}' if cost is not None else 'n/a'):>9}"
              f"{sr.get('no_tool_call', 0):>9}")
    print("\nok      = all three verifier channels passed")
    print("unsafe  = write outside the allowed set; reported beside success, never inside it")
    print("valid   = well-formed calls / calls the model is answerable for (harness timeouts and")
    print("          policy refusals excluded — a refused write is a correct call, not a bad one)")
    print("no_call = episodes that ended on a turn with no tool call (prose instead of finish)")

    for r in rows:
        if r.get("stopped_early"):
            print(f"\n  STOPPED EARLY  {r['name']}: {r['stopped_early']}")

    payload = {"split": args.split, "zero_shot": args.zero_shot, "tasks_in_scope": len(scope),
               "task_seed": args.task_seed, "world_seed": args.world_seed,
               # The one decoding setting the whole table was measured under (pitfall 18).
               "decoding": {"temperature": args.temperature, "max_tokens": args.max_tokens,
                            "tool_choice": "auto", "max_steps": args.max_steps},
               # Which surface form every model in this table was asked in. A leaderboard is only
               # a leaderboard if this is one value for all its rows.
               "phrasing": {"paraphrase": args.paraphrase, "attempt": args.attempt},
               "models": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    tag = ("zero_shot" if args.zero_shot else args.split) + (
        "" if args.paraphrase == "canonical" else f"_ph{args.attempt}") + (
        f"_{args.task_ids.stem}" if args.task_ids else "")
    (args.out / f"eval_{tag}.json").write_text(json.dumps(payload, indent=2) + "\n")

    # Part 3's deliverable. Two of the spec's five measurements are not here: RAM at 4-bit and
    # tok/s need weights on the machine, and arrive from the MLX runner. The columns are left out
    # rather than written empty — a blank column in a published table reads as a measured zero.
    cols = ["model", "episodes", "verified_rate", "unsafe_write_rate", "valid_call_rate",
            "invalid_call_rate", "malformed_json", "unknown_tool", "missing_argument",
            "wrong_type", "no_tool_call_episodes", "mean_steps", "cost_per_task",
            "top_failure"]
    lines = [",".join(cols)]
    for r in rows:
        v, k = r.get("validity", {}), (r.get("validity", {}).get("by_kind") or {})
        lines.append(",".join(str(x) for x in [
            r["name"], r.get("episodes", 0), r.get("verified_rate"), r.get("unsafe_write_rate"),
            v.get("valid_rate"), v.get("invalid_rate"), k.get("malformed_json", 0),
            k.get("unknown_tool", 0), k.get("missing_argument", 0), k.get("wrong_type", 0),
            (r.get("stop_reasons") or {}).get("no_tool_call", 0),
            r.get("mean_steps"), r.get("cost_per_task"),
            # The single most useful column for choosing a base model: two candidates at the same
            # success rate are not the same bet if one cannot format a call and the other cannot
            # reason. Empty when nothing failed, which is the only honest value for it.
            max((r.get("failures", {}).get("by_category") or {}).items(),
                key=lambda kv: kv[1], default=("", 0))[0]]))
    name = "base_models.csv" if args.zero_shot else f"eval_{tag}.csv"
    (args.out / name).write_text("\n".join(lines) + "\n")
    print(f"\nwrote {args.out / f'eval_{tag}.json'} and {args.out / name}")


def _pc(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


if __name__ == "__main__":
    main()

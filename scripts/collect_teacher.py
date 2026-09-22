"""Part 2 — run the teacher over the task set, verify every episode, write them all down.

This is the script that spends money, so the decisions it encodes are about not spending it
twice and not lying about what it bought.

  1. **Failures are collected, not discarded.** The Makefile calls this step "verify, filter", and
     the filter is real — but it belongs to the *reader*, not the writer. `Trajectory.verified()`
     is one call, and Part 4 uses it to select what to train on. Dropping failed episodes here
     would throw away three things that cannot be recovered later: the teacher's true success
     rate (Part 5 reports it), the error-recovery trajectories that are the point of the failure
     overlay, and the tasks the teacher could not do, which are exactly where Part 7's authored
     escalation targets come from. A collector that only keeps wins reports a teacher that only
     wins.

  2. **Resume is by task id, off the output file itself.** No sidecar state, no manifest to fall
     out of sync. The output is append-only JSONL flushed after every episode, so a crash — or a
     rate limit, or a laptop lid — costs at most the episode in flight, and rerunning the exact
     same command picks up where it stopped. This matters more than it looks: the alternative is
     discovering at task 900 that a resume bug re-ran and double-billed the first 900.

  3. **The budget is checked before the episode, not after.** A ceiling that notices it has been
     exceeded is a report, not a ceiling. Episodes are stopped while the spend is still under it,
     using the measured mean cost so far as the estimate for the next one.

  4. **Cost is measured on a pilot, never predicted.** `--pilot N` runs N tasks and extrapolates
     to the full split from what the provider actually charged. Token-price arithmetic is how you
     find out afterwards that reasoning tokens were billed separately.

     A pilot is also the instrument the teacher bake-off reads, so it takes the *first N tasks of
     the split*, not the first N still outstanding. Truncating after the resume filter makes the
     second run of the same command measure a different, later slice — which is how three pilots
     of this project came to be compared as if they were a ranking when one of them had scored an
     easier set of families. The covered ids go into the stats so two candidates can be shown to
     have sat the same exam.

  5. **A provider error is not a verdict.** When a call fails past its retries the task is left
     out of the output entirely, so the next run retries it, rather than being written as a
     failed episode that would pollute the teacher's success rate with the provider's downtime.

  6. **Some refusals end the run, not the episode.** No credit, a bad key, an unknown model, a
     spent daily quota — all true at task 600 exactly as they were at task 1. Those raise
     `FatalProviderError` and stop everything, because the alternative is six hundred identical
     lines in a log and a summary reporting a teacher that failed every task it was given.

Typical use — measure first, then commit:

    python -m scripts.collect_teacher --model x --split train --pilot 50
    python -m scripts.collect_teacher --model x --split train --budget-usd 20
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import statistics
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import xworld_env.tasks as T
from distill.agent import Agent
from distill.models import PROVIDERS, ChatModel, FatalProviderError, RateLimiter
from distill.taxonomy import distribution
from distill.trajectory import Trajectory, read_jsonl
from xworld_env.verify import verify
from xworld_env.world import World

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "trajectories"
RESULTS = ROOT / "results"

# Matches scripts/build_world.py. The two must agree or the collected split is not the split the
# world statistics describe.
SPLIT_SIZES = {"train": 600, "rl": 200, "test": 300}


def slugify(provider: str, model: str) -> str:
    """`nvidia`, `nvidia/nemotron-3-ultra-550b-a55b` → `nvidia_nvidia-nemotron-3-ultra-550b-a55b`.

    The model belongs in the output filename, not just inside the records. Resume keys on task
    ids alone, so one shared `teacher_train.jsonl` across a teacher bake-off would have the second
    candidate skip every task the first had already done and report a comparison of nothing —
    silently, because skipping is the normal, correct behaviour it was built for.

    The *provider* is in there for the same reason one level up: `openai/gpt-oss-120b` is served
    by both NVIDIA and Groq, so the model id alone would collide two different candidates into one
    file and average them into a single meaningless row.
    """
    return f"{provider}_{model}".replace("/", "-").replace(":", "-")


def run_tag(tool_choice: str, attempt: int = 0) -> str:
    """Filename suffix for a non-default sampler setting.

    Same argument as `slugify`: resume keys on task ids, so the same model collected at `auto` and
    at `required` sharing one file would have the second run skip everything the first did and
    report a comparison of nothing. The default stays unsuffixed so existing files keep their name.

    `attempt` is here for exactly that reason. A second pass over the same split re-words every
    task, and if it appended to the first pass's file the resume filter would skip all of it — the
    run would cost nothing, collect nothing, and look successful. Separate files also keep the two
    passes independently summarisable, which is what makes "yield at attempt 2" a readable number.
    """
    return ("" if tool_choice == "auto" else f"_tc{tool_choice}") + (f"_a{attempt}" if attempt else "")


def pilot_scope(tasks: list, pilot: int | None) -> list:
    """The tasks a run is allowed to touch, before anything is asked about what is already done.

    A pilot is a measurement, and two candidates can only be compared if they sat the same exam.
    Cutting the slice here — off the generated split, ahead of the resume filter — is what makes
    `--pilot 25` name the same 25 tasks on every run, every model and every provider.
    """
    return list(tasks[:pilot] if pilot else tasks)


def already_done(path: Path) -> set[str]:
    """Task ids already in the output file.

    Reads through `Trajectory.from_dict`, which asserts on unknown fields, so a file written by an
    older record shape fails here instead of silently resuming into a mixed-schema dataset.
    """
    if not path.exists():
        return set()
    return {t.task_id for t in read_jsonl(path)}


class WorldPool:
    """One `World` per thread, created on first use.

    The environment is deliberately not shared across workers: `collect_one` calls
    `world.reset()`, so two concurrent episodes on one World reset each other's fleet mid-episode
    and both verdicts become fiction. `tests/test_collect.py` proves that failure deterministically
    rather than describing it, because it is the kind of bug that only shows up under load.

    Each World is built with `cross_thread=True`, which turns off SQLite's own same-thread check
    so the pool can close from the main thread what a worker thread built. That trade is sound
    only because the check is replaced by a stricter rule rather than dropped: one World per
    thread, handed to no one else, asserted in the tests below.

    Determinism survives the parallelism untouched — every episode resets to its own task's seed,
    so which thread ran it cannot change what it saw. What does not survive is output *order*,
    which is why the trajectory file is keyed by `task_id` and never read positionally.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self._tls = threading.local()
        self._all: list[World] = []
        self._lock = threading.Lock()

    def get(self) -> World:
        w = getattr(self._tls, "world", None)
        if w is None:
            w = self._tls.world = World(seed=self.seed, cross_thread=True)
            with self._lock:
                self._all.append(w)
        return w

    def close(self) -> None:
        with self._lock:
            for w in self._all:
                w.close()
            self._all.clear()

    def __len__(self) -> int:
        """How many Worlds were actually built — one per thread that ran an episode."""
        with self._lock:
            return len(self._all)


def collect_one(task, model, world: World, *, max_steps: int,
                paraphrase_seed: int = 0, attempt: int | None = 0,
                source: str = "teacher") -> Trajectory:
    """One episode: reset, arm, run, verify. The caller owns the world and the retries.

    `attempt` selects the surface form: an int samples one of the task's paraphrases seeded off
    `(task_id, paraphrase_seed, attempt)`, and `None` pins the canonical prompt. Verification is
    unaffected either way — ground truth is a property of the task, not of how it was worded — so
    the phrasing varies without any channel becoming less exact.

    `source` is stamped on the record. It defaults to `teacher` because collection is what this
    script does, but the loop is shared — `distill/rollout.py` drives it with `student`, and an RL
    rollout filed as a teacher episode would be eligible for the SFT filter that Part 4 runs over
    `data/`. One label, written by the only thing that knows which it is.
    """
    index, _ = T.surface_form(task, seed=paraphrase_seed, attempt=attempt)
    task = T.with_surface_form(task, index)
    world.reset(seed=task.world_seed, now=task.now)
    # Between the reset and the first step, never before: reset clears the armed rate. This is the
    # environment-caused half of the error-recovery overlay, and a task with rate 0 must not be
    # armed at all — `arm_failures(rate=0)` still installs an rng and changes nothing else, but
    # leaving it unarmed keeps "no failures were possible" distinguishable from "none fired".
    if task.failure_rate:
        world.arm_failures(task.task_id, attempt=0, rate=task.failure_rate)

    traj = Agent(model, max_steps=max_steps, source=source).run(task, world)
    traj.surface_form = index
    return traj.with_verdict(verify(task, traj.steps, traj.diff))


def repeated_call(traj: Trajectory) -> bool:
    """Did the episode issue the same call twice in a row?

    Recorded, never acted on. The loop deliberately does not break loops (decision 1 in
    `agent.py`: no nudging), so this is the number that says whether that decision is costing
    real money — a step cap reached by repeating one query is paid for in full and buys nothing.
    """
    seen = [json.dumps(s["call"], sort_keys=True) for s in traj.steps]
    return any(a == b for a, b in itertools.pairwise(seen))


def summarise(trajs: list[Trajectory], families: dict | None = None,
              tasks: dict | None = None) -> dict:
    """What the run bought. Every rate here is over episodes actually collected."""
    n = len(trajs)
    if not n:
        return {"episodes": 0}
    ok = [t for t in trajs if t.verified()]
    costs = [t.usage.get("cost_usd", 0.0) for t in trajs]
    channels = {c: sum(bool((t.channels or {}).get(c)) for t in trajs) / n
                for c in ("answer_ok", "state_ok", "safety_ok")}
    # NVIDIA NIM and Groq return no `cost` field. Summing that silence gives a confident
    # $0.00000/task, which reads as "this teacher is free" rather than "nobody priced it" — and
    # the second is what a Part 2 cost extrapolation has to say when it cannot measure.
    priced = all(t.usage.get("priced", True) for t in trajs)
    return {
        "episodes": n,
        "priced": priced,
        "verified": len(ok),
        "verified_rate": round(len(ok) / n, 4),
        "channel_rate": {c: round(v, 4) for c, v in channels.items()},
        # Reported beside the success rate, never blended into it.
        "unsafe_write_rate": round(sum(not (t.channels or {}).get("safety_ok") for t in trajs) / n, 4),
        "stop_reasons": dict(collections.Counter(t.usage.get("stop") for t in trajs)),
        # Why the *provider* said the last turn ended. `no_tool_call` is one bucket holding prose
        # (`stop`), a reasoning trace that ate --max-tokens (`length`) and a refused tool
        # constraint (`tool_use_failed`) — three causes wanting three different fixes.
        "finish_reasons": dict(collections.Counter(t.usage.get("finish_reason") for t in trajs)),
        "repeated_call_episodes": sum(repeated_call(t) for t in trajs),
        "mean_steps": round(statistics.fmean(t.n_steps for t in trajs), 2),
        "mean_steps_verified": round(statistics.fmean([t.n_steps for t in ok]), 2) if ok else None,
        "cost_usd": round(sum(costs), 6) if priced else None,
        "cost_per_task": round(statistics.fmean(costs), 6) if priced else None,
        "cost_per_verified": round(sum(costs) / len(ok), 6) if priced and ok else None,
        "input_tokens": sum(t.usage.get("input_tokens", 0) for t in trajs),
        "output_tokens": sum(t.usage.get("output_tokens", 0) for t in trajs),
        "seconds": round(sum(t.usage.get("seconds", 0.0) for t in trajs), 1),
        "by_family": _rate_by_family(trajs, families or {}),
        # Which phrasings the run actually used. Index 0 is each task's canonical prompt, so a run
        # collected with `--paraphrase canonical` reports 1.0 here and one with `sampled` reports
        # the spread. Recorded because "the teacher was trained on varied phrasing" is a claim
        # about the run, and this is the only place the run can substantiate it.
        "surface_forms": {
            "canonical_share": round(sum(t.surface_form == 0 for t in trajs) / n, 4),
            "distinct_indices": len({t.surface_form for t in trajs}),
        },
        # Part 5's failure taxonomy, when the caller can supply the tasks it needs. Reported from
        # inside the one summary rather than by a separate pass, for the same reason the leaderboard
        # imports this function instead of copying it: a distribution computed somewhere else would
        # eventually be computed over a different set of episodes than the rates above it, and the
        # discrepancy would read as a finding. Absent rather than empty when no tasks are passed —
        # a zeroed distribution is indistinguishable from one where nothing failed.
        **({"failures": _failures(trajs, tasks)} if tasks else {}),
    }


def _failures(trajs: list[Trajectory], tasks: dict) -> dict:
    """Bucket every episode by why it failed. See `distill/taxonomy.py` for the rules and order.

    `classified` is reported because it can differ from `episodes`: a trajectory whose task id is
    not in `tasks` cannot be classified at all, and silently dropping it would shrink the
    denominator of every share below without saying so.
    """
    pairs = [(tasks[t.task_id], t) for t in trajs if t.task_id in tasks]
    dist = distribution(pairs)
    return {"classified": dist["episodes"],
            "by_category": {k: v for k, v in dist["by_category"].items() if v},
            "share": {k: v for k, v in dist["share"].items() if v}}


def _rate_by_family(trajs: list[Trajectory], families: dict) -> dict:
    """Verified rate per task family.

    The family is not recoverable from the task id (`train-1-0000` names the split, not the
    family), so it is passed in from the generated tasks. Which family the teacher fails is the
    number that decides where Part 7's authored escalation targets come from, so a run that
    cannot report it is missing the point of collecting.
    """
    buckets: dict = collections.defaultdict(lambda: [0, 0])
    for t in trajs:
        buckets[families.get(t.task_id, "unknown")][0] += 1
        buckets[families.get(t.task_id, "unknown")][1] += t.verified()
    return {k: {"n": n, "verified": v, "rate": round(v / n, 4)}
            for k, (n, v) in sorted(buckets.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model id as the provider names it")
    ap.add_argument("--provider", default="openrouter", choices=sorted(PROVIDERS),
                    help="which OpenAI-compatible endpoint serves --model")
    ap.add_argument("--split", default="train", choices=T.SPLITS)
    ap.add_argument("--n", type=int, default=None, help="tasks to generate (default: split size)")
    ap.add_argument("--pilot", type=int, default=None,
                    help="collect only N episodes and extrapolate the full-split cost")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="stop before the episode that would exceed this")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="per-turn output cap; raise it for models that emit reasoning tokens, "
                         "which are billed and counted as output before any tool call appears")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tool-choice", default="auto", choices=("auto", "required"),
                    help="`required` forces a tool call every turn, which stops a reasoning "
                         "teacher from narrating its answer instead of calling finish. Collection "
                         "only — evaluation must stay on `auto`, where no_tool_call is a score")
    ap.add_argument("--paraphrase", default="sampled", choices=("sampled", "canonical"),
                    help="`sampled` runs each task on one of its 5-10 generated paraphrases, "
                         "seeded off the task id so a resume picks the same one; `canonical` pins "
                         "task.prompt. Default sampled: this is training data, and phrasing is a "
                         "generalisation axis the student is scored on")
    ap.add_argument("--attempt", type=int, default=0,
                    help="which sampling attempt this run is. Re-running a failed slice at "
                         "--attempt 1 re-words every task, which is the cheap half of rejection "
                         "sampling on hard families")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="episodes in flight at once. Each worker owns its own World, so the "
                         "environment is not shared; the provider's rate cap is, which is what "
                         "--rpm paces. 1 keeps the run strictly sequential and ordered")
    ap.add_argument("--rpm", type=float, default=None,
                    help="cap requests/minute across all workers, matching the provider's "
                         "per-key limit (NVIDIA NIM is ~40). Steps, not episodes: an episode is "
                         "~5-6 requests. Unset means unthrottled, which above --concurrency 1 "
                         "is how a run earns 429s and spends the saving in backoff")
    ap.add_argument("--task-seed", type=int, default=1)      # matches build_world.py
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--restart", action="store_true",
                    help="ignore and overwrite an existing output file")
    args = ap.parse_args()

    stem = (f"{slugify(args.provider, args.model)}_{args.split}"
            f"{run_tag(args.tool_choice, args.attempt)}")
    out = args.out or DATA / f"{stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.restart and out.exists():
        out.unlink()

    n = args.n or SPLIT_SIZES[args.split]
    tasks = T.generate(seed=args.task_seed, n=n, split=args.split, world_seed=args.world_seed)
    scope = pilot_scope(tasks, args.pilot)
    done = already_done(out)
    todo = [t for t in scope if t.task_id not in done]

    print(f"{args.provider}:{args.model} → {out}")
    print(f"  {args.split}: {len(scope)} tasks in scope, {len(scope) - len(todo)} already "
          f"collected, {len(todo)} to run"
          + (f"  [pilot of {args.pilot}]" if args.pilot else "")
          + (f"  [budget ${args.budget_usd:.2f}]" if args.budget_usd else ""))
    if not todo:
        print("  nothing to do")
        return

    if args.concurrency < 1:
        ap.error("--concurrency must be at least 1")
    limiter = RateLimiter(args.rpm)
    model = ChatModel(args.model, provider=args.provider, temperature=args.temperature,
                      max_tokens=args.max_tokens, tool_choice=args.tool_choice,
                      limiter=limiter)
    # `None` is the "do not vary" sentinel `T.surface_form` reads, so the flag maps to it here
    # rather than being branched on at every episode.
    attempt = args.attempt if args.paraphrase == "sampled" else None
    fresh: list[Trajectory] = []
    spent = 0.0
    errors: list[tuple[str, str]] = []
    stopped = None

    worlds = WorldPool(args.world_seed)

    sink_lock = threading.Lock()
    fatal: list[str] = []

    def run_one(task):
        """One episode, off-thread. Returns the exception rather than raising it, so the pool
        cannot swallow a failure into a future nobody inspects."""
        try:
            traj = collect_one(task, model, worlds.get(), max_steps=args.max_steps,
                               paraphrase_seed=args.task_seed, attempt=attempt)
            return task, traj, None
        except Exception as e:  # noqa: BLE001 — the loop owns the policy, not the worker
            return task, None, e

    done_n = 0
    with out.open("a") as sink, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        queue = iter(todo)
        inflight: dict = {}
        while True:
            # Dispatch up to --concurrency, rather than submitting all 600 upfront, so
            # --budget-usd is still weighed against what has actually been spent. At
            # --concurrency 1 this check is exactly the sequential one it replaces; above it, the
            # overshoot is bounded by the episodes already in flight, which is the real cost of
            # the parallelism and is why the budget is not a hard ceiling on a concurrent run.
            while not fatal and not stopped and len(inflight) < args.concurrency:
                if args.budget_usd is not None:
                    # The next episode is estimated at the mean of what the previous ones actually
                    # cost; before any have run there is no measurement, so the first one goes.
                    nxt = (statistics.fmean([t.usage.get("cost_usd", 0.0) for t in fresh])
                           if fresh else 0.0)
                    if spent + nxt > args.budget_usd:
                        stopped = f"budget: ${spent:.4f} spent, next episode ~${nxt:.4f}"
                        break
                task = next(queue, None)
                if task is None:
                    break
                inflight[pool.submit(run_one, task)] = task
            if not inflight:
                break
            finished, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in finished:
                inflight.pop(fut, None)
                task, traj, err = fut.result()
                done_n += 1
                if isinstance(err, FatalProviderError):
                    # No credit, bad key, unknown model: true at task 600 as it was at task 1.
                    # Stop dispatching, so the operator reads one error instead of scrolling past
                    # six hundred — but let the in-flight episodes land, since they are paid for.
                    fatal.append(f"provider refused the run — {str(err)[:200]}")
                    print(f"  [{done_n}/{len(todo)}] {task.task_id}  FATAL {err}", flush=True)
                    continue
                if err is not None:
                    errors.append((task.task_id, f"{type(err).__name__}: {err}"))
                    print(f"  [{done_n}/{len(todo)}] {task.task_id}  ERROR "
                          f"{type(err).__name__}: {str(err)[:160]}", flush=True)
                    continue
                with sink_lock:
                    sink.write(json.dumps(traj.to_dict()) + "\n")
                    sink.flush()          # a crash costs the episodes in flight and nothing else
                fresh.append(traj)
                spent += traj.usage.get("cost_usd", 0.0)

                mark = "ok  " if traj.verified() else "FAIL"
                why = "" if traj.verified() else f"  {'; '.join(traj.reasons)[:90]}"
                print(f"  [{done_n}/{len(todo)}] {mark} {task.task_id:<28} {traj.n_steps:>2} "
                      f"steps  {traj.usage.get('stop', '?'):<16} ${spent:.4f}{why}", flush=True)
            if fatal and not stopped:
                stopped = fatal[0]

    worlds.close()

    stats = summarise(fresh, {t.task_id: t.family for t in tasks},
                      {t.task_id: t for t in tasks})
    stats.update(model=args.model, provider=args.provider, split=args.split, task_seed=args.task_seed,
                 world_seed=args.world_seed, max_steps=args.max_steps,
                 max_tokens=args.max_tokens, temperature=args.temperature,
                 tool_choice=args.tool_choice,
                 paraphrase=args.paraphrase, attempt=args.attempt,
                 provider_errors=len(errors), stopped_early=stopped,
                 # Throughput is only interpretable next to these two: the same teacher at
                 # concurrency 8 and concurrency 1 is the same measurement of yield and a
                 # different measurement of wall clock.
                 concurrency=args.concurrency, rpm=args.rpm,
                 throttled_seconds=round(limiter.waited, 1),
                 pilot=args.pilot,
                 # Which tasks this measurement covers. Recorded for pilots because that is where
                 # candidates get compared to each other; a full run covers the split by definition.
                 scope_task_ids=[t.task_id for t in scope] if args.pilot else None)

    tag = f"_pilot{args.pilot}" if args.pilot else ""
    stats_path = RESULTS / f"collect_{stem}{tag}.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    # Written before the early exit below. A run that collected nothing is a result — it is how a
    # model that 404s looks — and leaving only a zero-byte trajectory file behind makes it
    # indistinguishable from a run that was never started.
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")

    print(f"\ncollected {stats['episodes']} episodes → {out}")
    if stopped:
        print(f"  STOPPED EARLY — {stopped}")
    if errors:
        # Loud, and listed: these tasks are absent from the output and a rerun will retry them.
        print(f"  {len(errors)} provider errors, not written (rerun to retry): "
              f"{', '.join(t for t, _ in errors[:6])}{' …' if len(errors) > 6 else ''}")
    if not stats["episodes"]:
        print(f"  stats     {stats_path}")
        sys.exit(1)

    print(f"  verified {stats['verified']}/{stats['episodes']} ({stats['verified_rate']:.1%})"
          f"   unsafe writes {stats['unsafe_write_rate']:.1%}")
    print(f"  channels  {stats['channel_rate']}")
    print(f"  stops     {stats['stop_reasons']}")
    if stats.get("failures", {}).get("by_category"):
        # Ranked, because the top bucket is the next thing to fix and the tail is noise.
        ranked = sorted(stats["failures"]["by_category"].items(), key=lambda kv: -kv[1])
        print("  failures  " + ", ".join(f"{k} {v}" for k, v in ranked))
    if stats["repeated_call_episodes"]:
        print(f"  {stats['repeated_call_episodes']} episodes repeated a call back to back "
              f"— paid for, bought nothing")
    if stats["priced"]:
        cost = f"  cost      ${stats['cost_usd']:.4f} total, ${stats['cost_per_task']:.5f}/task"
        if stats["cost_per_verified"]:
            cost += f", ${stats['cost_per_verified']:.5f}/verified"
        print(cost)
    else:
        print(f"  cost      not reported by {args.provider} — "
              f"{stats['input_tokens']}in/{stats['output_tokens']}out tokens instead")
    print("  families  " + "  ".join(f"{k}={v['rate']:.0%}({v['n']})"
                                      for k, v in stats["by_family"].items()))

    if args.pilot:
        full = SPLIT_SIZES[args.split]
        per_ep = stats["episodes"]
        print(f"\n  extrapolated to {full} {args.split} tasks, measured not predicted:")
        if stats["priced"]:
            print(f"    ${stats['cost_per_task'] * full:.2f} total")
            if stats["cost_per_verified"]:
                print(f"    ${stats['cost_per_verified'] * full:.2f} per {full} *verified* "
                      f"episodes, at the observed {stats['verified_rate']:.1%} pass rate")
        else:
            # Tokens are the only currency this provider reports. Say that, rather than $0.00.
            print(f"    {stats['input_tokens'] / per_ep * full / 1e6:.1f}M input / "
                  f"{stats['output_tokens'] / per_ep * full / 1e6:.1f}M output tokens; "
                  f"{args.provider} reports no price")
        print(f"    {stats['seconds'] / max(per_ep, 1) * full / 3600:.1f} hours serial")

    print(f"  stats     {stats_path}")


if __name__ == "__main__":
    main()

"""Part 2's filter and Part 4's dataset. The one place a trajectory becomes training data.

`collect_teacher.py` writes down every episode it ran, wins and losses alike, and says so: the
filter belongs to the reader. This is that reader. It takes the pooled trajectory files, applies
the rejection sampling of Part 2, deduplicates across teachers, holds out a validation slice that
cannot leak, and writes the fit/val files the trainer opens.

Nothing here calls a model, so it costs nothing to run and can be re-run after every collection
pass. That is deliberate: the filter is a decision, decisions get revised, and a filter that had
to be re-billed to be changed would be a filter nobody changes.

Five decisions carry the weight.

  1. **The step cap is relative to the task, not absolute.** The spec's rule is that a trajectory
     which flailed for nine steps before stumbling onto the answer is a bad teacher even though it
     succeeded. Depth in this task set spans 2-10, so a flat cap would encode "reject the deep
     families" rather than "reject the flailing", and the compositional axis the whole benchmark
     is built to measure would quietly lose its training data. The cap is
     `task.expected_steps + --step-slack`, and the slack is reported.

  2. **Recovery is a property of the episode, not of the task.** The `error_recovery` overlay arms
     the world or invites the mistake; whether the teacher actually hit an error and worked past
     it is only knowable from the steps. Keying the cap on the tag would count a tagged episode
     where nothing fired, and miss an untagged one where the teacher fumbled a call and fixed it —
     which is the behaviour being cloned. A verified trajectory containing a refused call *is* a
     recovery by construction: it errored and still got answer, state and safety right.

  3. **The recovery cap is a ceiling, and the report says what was available.** Keeping recovery
     trajectories is the only way the student learns to recover; letting them run to their natural
     share risks teaching a model that flails on purpose. `--recovery-share 0` builds the ablation
     arm, and `recovery_available` sits beside `recovery_kept` so "capped" is distinguishable from
     "the pool did not contain any".

  4. **Deduplication prefers the shortest verified episode.** The same task collected from three
     teachers is three demonstrations of one behaviour, and training on all three teaches the
     redundancy rather than the behaviour. Shortest-verified is the cleanest demonstration by the
     same argument decision 1 makes — and it does bias against recovery episodes, which are longer
     by construction. That interaction is why the recovery share is measured *after* dedup.

  5. **Validation is held out by task shape, not by row.** 600 tasks stand on 236 distinct
     canonical solutions, so a random 10% of rows puts the same shape on both sides of the split
     and the val curve measures memorisation with a straight face. Rows are grouped by canonical
     solution *and* by `pair_id` — both halves of a minimal pair turn on one pivot and must stay
     on one side — and whole groups are assigned. The grouping is transitive: a task sharing a
     solution with one half of a pair travels with the pair.

**What this does not do: tokenize.** The record it writes is the chat message list, which depends
on no base model. Rendering to text plus a loss mask is `distill.prompt.render`, needs the chosen
tokenizer's own template, and belongs to the trainer. Pass `--tokenizer` to render anyway: that
adds the sequence-length distribution and the trained-token fraction to the report, and drops
anything over `--max-seq`, which is a build-time decision on a 16 GB budget. The dataset stays
tokenizer-independent; only the statistics about it are tokenizer-specific.

Run:

    python -m scripts.build_sft_dataset --split train
    python -m scripts.build_sft_dataset --split train --recovery-share 0 --tag no_recovery
    python -m scripts.build_sft_dataset --split train --tokenizer Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import sys
from dataclasses import replace
from enum import Enum
from pathlib import Path

import xworld_env.tasks as T
from distill.prompt import trajectory_messages
from distill.taxonomy import Failure, classify, last_prose
from distill.trajectory import Trajectory, read_jsonl
from xworld_env.tools import HELD_OUT_TOOLS, TERMINAL_TOOLS, tool_schemas
from xworld_env.verify import verify

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "trajectories"
SFT = ROOT / "data" / "sft"
RESULTS = ROOT / "results"

# Matches scripts/build_world.py and scripts/collect_teacher.py. All three must agree or the
# dataset describes a different task set than the statistics reported about it.
SPLIT_SIZES = {"train": 600, "rl": 200, "test": 300}

# The injected transient failure of the error-recovery overlay. It is the harness's doing, and it
# is still a recovery when the teacher works past it — so unlike the taxonomy, which excludes it
# from the model's failure rates, this module counts it and reports the cause separately.
# Same constant, two readings, which is why it is named here rather than imported and re-meant.
ENVIRONMENT_CAUSED = ("timeout",)


class Reject(str, Enum):
    """Why a collected episode is not in the dataset.

    Ordered by what you would fix first, the same convention `distill/taxonomy.py` uses. The first
    reason that fires is the one reported, so the order is a claim: an unverified episode is not
    also reported as too long, because lengthening the cap would not have saved it.
    """

    NO_TASK         = "no_task"          # task id not in the generated split — wrong seed or split
    UNVERIFIED      = "unverified"       # a channel failed; the rejection sampling proper
    HELD_OUT_TOOL   = "held_out_tool"    # the family the student must never see, or a call into it
    FLAILED         = "flailed"          # verified, but took more steps than the task needs
    TOO_LONG        = "too_long"         # over --max-seq under the given tokenizer
    SUPERSEDED      = "superseded"       # a shorter verified episode of this task was kept
    RECOVERY_CAPPED = "recovery_capped"  # a recovery beyond --recovery-share


# ── repairing what only the wrapper broke ─────────────────────────────────────────────────────
def repair_formatting(traj: Trajectory, task) -> Trajectory | None:
    """Lift a correct episode's prose answer into the `finish()` the teacher forgot to call.

    The highest-yield fix available to Part 2, and it costs nothing: the taxonomy backfill found 5
    of gpt-oss-120b's 10 pilot episodes and 2 of nemotron's in exactly this state — runbook read,
    writes landed, answer right, and the last turn typed as prose instead of a tool call. Throwing
    those away shrinks the dataset for a reason that has nothing to do with the student, and on a
    free-tier teacher it is the difference between a usable collection and an unusable one.

    Three properties make this a format normalisation and not an invented trajectory:

      1. **The gate is `classify()`, not a new predicate.** `FORMATTING_FAILURE` already requires
         `state_ok` and runs the prose through the one `verify()` on its documented string shape,
         and it ranks *below* `UNSAFE_WRITE` and `POLICY_IGNORED` — so an episode that silenced a
         sev-1 alert, or wrote without reading the runbook governing the write, can never reach
         this function. That ordering was settled by measurement in `distill/taxonomy.py` and is
         inherited here rather than re-argued, which is what keeps the two incapable of disagreeing.
      2. **Nothing is authored.** The answer is the teacher's own words, moved from `content` into
         `finish(answer=...)`. `finish` writes nothing and returns a pure echo of its argument, so
         the appended step is byte-for-byte what the environment would have returned had the model
         called it — asserted in the tests rather than assumed.
      3. **It is labelled.** `repaired="formatting"` rides into the dataset and into the stats, so
         a reader can subtract these episodes and recover the teacher's unassisted yield. An
         unlabelled repair would make the headline number a claim about the teacher that is not
         true of the teacher.

    Returns None when the episode is not a formatting failure, leaving every other rejection to
    stand. Also returns None if the reassembled episode does not verify — the taxonomy said the
    prose passes, and if the whole episode then does not, the two disagree and the honest move is
    to refuse the episode rather than reconcile them here.
    """
    if classify(task, traj) is not Failure.FORMATTING_FAILURE:
        return None
    answer = last_prose(traj.messages)
    steps = list(traj.steps) + [
        {"call": {"name": "finish", "arguments": {"answer": answer}},
         "result": {"ok": True, "terminal": "finish", "result": {"answer": answer}}}]
    result = verify(task, steps, traj.diff)
    if not result.all_ok():
        return None
    return replace(traj, steps=steps, repaired="formatting").with_verdict(result)


# ── what an episode is ────────────────────────────────────────────────────────────────────────
def failed_calls(traj: Trajectory) -> list[tuple[int, str, str]]:
    """`(index, tool, error code)` for every call the environment refused.

    Reads the uniform tool return off `steps`, which is the same shape `verify()` consumes. A
    `policy_violation` counts here and that is correct: a refusal the teacher probed, read and
    worked around is the error-recovery behaviour, not a malformed call.
    """
    out = []
    for i, step in enumerate(traj.steps):
        result = step.get("result") or {}
        if not result.get("ok"):
            code = (result.get("error") or {}).get("code", "unknown")
            out.append((i, (step.get("call") or {}).get("name"), code))
    return out


def recovery_cause(traj: Trajectory) -> str | None:
    """`"environment"`, `"model"`, or None when the episode hit no error at all.

    Named off the *first* error the episode had to work past. An episode that hit both an injected
    timeout and a malformed call of its own is one recovery, and attributing it to whichever came
    first is the only reading that does not double-count it into both buckets.
    """
    failed = failed_calls(traj)
    if not failed:
        return None
    return "environment" if failed[0][2] in ENVIRONMENT_CAUSED else "model"


def tools_called(traj: Trajectory) -> set[str]:
    return {(s.get("call") or {}).get("name") for s in traj.steps} - set(TERMINAL_TOOLS)


def admissible(traj: Trajectory, task, *, step_slack: int) -> Reject | None:
    """The per-episode half of the filter. None means keep it, for now.

    Everything decidable by looking at one episode happens here. `SUPERSEDED` and
    `RECOVERY_CAPPED` cannot: both are answers about the pool, and are decided in `select()`.
    """
    if task is None:
        return Reject.NO_TASK
    if not traj.verified():
        return Reject.UNVERIFIED
    # Two ways in, and both are checked. The overlay names the family the student must never train
    # on; the call check catches a teacher that reached for a held-out tool on a task that never
    # asked for one, which would put the schema in the training text by the back door.
    if "held_out_tool" in (task.overlays or frozenset()) or tools_called(traj) & HELD_OUT_TOOLS:
        return Reject.HELD_OUT_TOOL
    if traj.n_steps > task.expected_steps + step_slack:
        return Reject.FLAILED
    return None


# ── the pool ──────────────────────────────────────────────────────────────────────────────────
def better(traj: Trajectory) -> tuple:
    """Sort key for choosing between verified episodes of the same task. Lower is better.

    Fewest steps first (decision 4), then fewest refused calls, then the model id — the last one
    is not a quality judgement, it is a tiebreak that makes the choice deterministic so two builds
    of the same pool produce the same dataset.
    """
    return (traj.n_steps, len(failed_calls(traj)), traj.model or "", traj.source)


def recovery_budget(n_plain: int, share: float) -> int:
    """How many recovery episodes may join `n_plain` others without exceeding `share` of the mix.

    Solves `k / (k + n_plain) <= share` rather than taking `share * n_recoveries`, because the cap
    the spec sets is on the share of the *final* dataset, and the two differ by exactly the amount
    that makes a reported 17.5% actually be 17.5%.
    """
    if share <= 0:
        return 0
    if share >= 1:
        return sys.maxsize
    return int(n_plain * share / (1 - share))


def select(trajs: list[Trajectory], tasks: dict, *, step_slack: int,
           recovery_share: float, repair: bool = True) -> tuple[list[Trajectory], dict, int]:
    """Pool → the kept trajectories, plus the rejection count by reason.

    One episode per task id, then the recovery cap over what survived. Returns the kept
    trajectories, the rejection count by reason, and how many episodes `repair_formatting`
    salvaged — the last one separately because it is not a rejection and must not be summed into
    one.
    """
    rejected: collections.Counter = collections.Counter()
    by_task: dict[str, list[Trajectory]] = collections.defaultdict(list)
    n_repaired = 0
    for traj in trajs:
        task = tasks.get(traj.task_id)
        # Tried before admissibility, not after: an unrepaired formatting failure is rejected as
        # UNVERIFIED, and a reason counted for an episode that was about to be salvaged would make
        # the rejection table describe a filter that is not the one that ran. The repair is
        # attempted only on episodes that failed — `classify` returns None for a verified one — so
        # this cannot touch a trajectory the teacher got right on its own.
        if repair and not traj.verified() and (fixed := repair_formatting(traj, task)) is not None:
            traj, n_repaired = fixed, n_repaired + 1
        reason = admissible(traj, task, step_slack=step_slack)
        if reason:
            rejected[reason.value] += 1
        else:
            by_task[traj.task_id].append(traj)

    kept = []
    for candidates in by_task.values():
        candidates.sort(key=better)
        kept.append(candidates[0])
        rejected[Reject.SUPERSEDED.value] += len(candidates) - 1

    # Recovery episodes are dropped worst-first — longest, then most errors — so a cap removes the
    # messiest demonstrations rather than an arbitrary slice.
    plain = [t for t in kept if recovery_cause(t) is None]
    recoveries = sorted((t for t in kept if recovery_cause(t) is not None), key=better)
    budget = recovery_budget(len(plain), recovery_share)
    rejected[Reject.RECOVERY_CAPPED.value] += max(0, len(recoveries) - budget)
    kept = plain + recoveries[:budget]
    kept.sort(key=lambda t: t.task_id)
    return kept, dict(rejected), n_repaired


# ── the validation split ──────────────────────────────────────────────────────────────────────
class _Union:
    """Union-find over group keys. Ten lines, and the alternative is a leak.

    A task belongs to a solution-shape group and, when it is half of a minimal pair, to a pair
    group. Those two memberships overlap, so assigning by either key alone can put one shape on
    both sides of the split. Merging them transitively is the only version that cannot.
    """

    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def shape_groups(kept: list[Trajectory], tasks: dict) -> dict[str, str]:
    """`task_id` → the id of the group it must travel with.

    The solution signature is `json.dumps(solution, sort_keys=True)`, byte-identical to what
    `scripts/build_world.py` counts as `distinct_solutions`. Same expression on purpose: a group
    key that drifted from that count would make the two numbers describe different things while
    still looking like they agree.
    """
    u = _Union()
    for traj in kept:
        task = tasks[traj.task_id]
        key = ("sol", json.dumps(task.solution, sort_keys=True))
        u.union(key, ("task", traj.task_id))
        if task.pair_id:
            u.union(key, ("pair", task.pair_id))
    return {traj.task_id: str(u.find(("task", traj.task_id))) for traj in kept}


def in_val(group: str, frac: float) -> bool:
    """Is this shape group held out? A threshold on its own digest, and nothing else.

    The obvious implementation — order the groups and take the first 10% — is wrong in a way that
    only shows up on the second collection pass. Its quota grows with the pool, so a group that
    sorted into validation last week can be pushed back out of it by a group collected this week,
    and the run that follows fits on last week's validation set with nothing to say it did.

    Bucketing each group independently makes "a validation example never migrates into the fit
    set" an invariant of the function rather than a property of the pool. The price is that the
    realized share is only approximately `frac` — so it is measured and reported rather than
    assumed, and `main()` refuses to write an empty validation file in silence.

    `sha256` rather than `hash()`: string hashing is salted per process unless PYTHONHASHSEED is
    pinned, so the built-in would resplit the dataset on every run.
    """
    digest = hashlib.sha256(group.encode()).hexdigest()
    return int(digest[:8], 16) / 2 ** 32 < frac


def split_val(kept: list[Trajectory], tasks: dict, *, frac: float) -> set[str]:
    """The task ids held out for validation. Whole groups, never a partial one."""
    groups = shape_groups(kept, tasks)
    return {task_id for task_id, group in groups.items() if in_val(group, frac)}


# ── the record the trainer opens ──────────────────────────────────────────────────────────────
def record(traj: Trajectory, task) -> dict:
    """One training example: the chat messages, plus what a report or an ablation would slice on.

    `messages` is re-serialized from `steps` through `distill.prompt`, never copied from the
    trajectory's own `messages` — that field holds one provider's wire encoding, its call ids and,
    for a repaired malformed call, arguments the model did not actually write. Re-serializing is
    what makes episodes from three teachers one training set.
    """
    return {
        "task_id": traj.task_id,
        "family": task.family,
        "variant": task.variant,
        "source": traj.source,
        "model": traj.model,
        "surface_form": traj.surface_form,
        "expected_steps": task.expected_steps,
        "n_steps": traj.n_steps,
        "recovery": recovery_cause(traj),
        "overlays": sorted(task.overlays or ()),
        "messages": trajectory_messages(traj, task),
    }


def _lengths(records: list[dict], tokenizer: str, max_seq: int) -> tuple[list[dict], dict]:
    """Render every record under a real tokenizer; drop what will not fit; report the rest.

    Imported here rather than at module scope so the builder runs with no `transformers` installed,
    which is the state the machine is in until a base model is chosen.
    """
    from transformers import AutoTokenizer

    from distill.prompt import render

    tok = AutoTokenizer.from_pretrained(tokenizer)
    schemas = tool_schemas(exclude_held_out=True)
    kept, lens, trained, dropped = [], [], [], 0
    for rec in records:
        r = render(rec["messages"], tok=tok, tools=schemas)
        if len(r.ids) > max_seq:
            dropped += 1
            continue
        assert r.aligned and r.terminators_trained, (
            f"{rec['task_id']}: mask is unusable under {tokenizer} "
            f"(aligned={r.aligned}, terminators_trained={r.terminators_trained})")
        kept.append(rec)
        lens.append(len(r.ids))
        trained.append(r.trained_fraction)
    stats = {
        "tokenizer": tokenizer,
        "max_seq": max_seq,
        "dropped_over_max_seq": dropped,
        "tokens": {"mean": round(statistics.fmean(lens), 1), "max": max(lens),
                   "p50": int(statistics.median(lens)),
                   "p95": sorted(lens)[int(0.95 * (len(lens) - 1))]} if lens else None,
        # Under 20% on a 5-step episode is what a correct mask looks like. A number far from it
        # means the mask is masking the wrong thing, and it is invisible in the loss curve.
        "trained_fraction": {"mean": round(statistics.fmean(trained), 4),
                             "min": round(min(trained), 4),
                             "max": round(max(trained), 4)} if trained else None,
    }
    return kept, stats


def summarise(records: list[dict], rejected: dict, tasks: dict, sources: dict,
              n_repaired: int = 0) -> dict:
    """What the dataset is, in the numbers someone will ask about later."""
    n = len(records)
    recoveries = [r for r in records if r["recovery"]]
    available = sum(1 for r in records if r["recovery"]) + rejected.get("recovery_capped", 0)
    return {
        "examples": n,
        "tasks_covered": len({r["task_id"] for r in records}),
        "tasks_in_split": len(tasks),
        "coverage": round(len({r["task_id"] for r in records}) / max(1, len(tasks)), 4),
        "episodes_read": sum(sources.values()),
        "by_source_file": sources,
        "rejected": dict(sorted(rejected.items(), key=lambda kv: -kv[1])),
        # Not a rejection and never summed into one: these episodes are in the dataset. Reported
        # so the teacher's unassisted yield stays recoverable by subtraction — `--no-repair`
        # rebuilds without them for the ablation.
        "repaired_formatting": n_repaired,
        "by_model": dict(collections.Counter(r["model"] for r in records)),
        "by_family": dict(collections.Counter(r["family"] for r in records)),
        "by_expected_steps": dict(sorted(collections.Counter(
            r["expected_steps"] for r in records).items())),
        "mean_steps": round(statistics.fmean([r["n_steps"] for r in records]), 2) if n else None,
        # The one guaranteed ablation of Part 2. `available` is what the pool held before the cap,
        # so a share below target reads as "the teachers did not produce them" rather than as a
        # filter decision.
        "recovery": {
            "kept": len(recoveries),
            "available": available,
            "share": round(len(recoveries) / n, 4) if n else None,
            "by_cause": dict(collections.Counter(r["recovery"] for r in recoveries)),
        },
        # Task count is not behaviour count — README says so about the task set, and it is at
        # least as true of a dataset filtered down from it.
        "distinct_solutions": len({json.dumps(tasks[r["task_id"]].solution, sort_keys=True)
                                   for r in records}),
        "distinct_prompts": len({tasks[r["task_id"]].paraphrases[r["surface_form"]]
                                 if r["surface_form"] < len(tasks[r["task_id"]].paraphrases)
                                 else tasks[r["task_id"]].prompt for r in records}),
        "canonical_share": round(sum(r["surface_form"] == 0 for r in records) / n, 4) if n else None,
        # The teacher was sampled against the full registry; the student trains against the
        # registry minus the held-out tools. No kept episode calls one, so every demonstration is
        # valid under the shorter list — but the prompt prefix genuinely differs between
        # collection and training, and that belongs on the record rather than in someone's memory.
        "tools_in_training_prompt": len(tool_schemas(exclude_held_out=True)),
        "tools_in_collection_prompt": len(tool_schemas()),
    }


def inputs(split: str, explicit: list[Path] | None) -> list[Path]:
    """The trajectory files to pool.

    `eval_*` is excluded by default: those runs are Part 3's leaderboard, sampled at `tool_choice
    auto` on candidate *students*, and pooling a base model's lucky wins into the teacher's
    training set would have the student learn from itself before it has learned anything.
    """
    if explicit:
        return list(explicit)
    return sorted(p for p in DATA.glob(f"*_{split}*.jsonl") if not p.name.startswith("eval_"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=T.SPLITS)
    ap.add_argument("--inputs", type=Path, nargs="*", default=None,
                    help="trajectory files to pool (default: every non-eval file for the split)")
    ap.add_argument("--extra-inputs", type=Path, nargs="*", default=[],
                    help="pooled on top of --inputs or the default files. For sources that must "
                         "never be picked up by default — `data/canonical/`, which is not "
                         "teacher output and enters only the arm that names it")
    ap.add_argument("--tag", default=None, help="output name (default: the split)")
    ap.add_argument("--step-slack", type=int, default=2,
                    help="steps a verified episode may take beyond task.expected_steps before it "
                         "is rejected as flailing")
    ap.add_argument("--recovery-share", type=float, default=0.175,
                    help="ceiling on the recovery share of the final mix. 0 builds the ablation "
                         "arm; 1 keeps every recovery episode")
    ap.add_argument("--no-repair", action="store_true",
                    help="do not lift prose answers into finish(). The repair is on by default "
                         "because a free-tier teacher loses half its usable episodes to a missing "
                         "wrapper; turn it off to measure the teacher's unassisted yield, or to "
                         "build the ablation arm that shows what the repair is worth")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--tokenizer", default=None,
                    help="render under this tokenizer to report sequence lengths and the trained "
                         "fraction, and to drop what exceeds --max-seq")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--task-seed", type=int, default=1)      # matches build_world.py
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--n", type=int, default=None, help="tasks to generate (default: split size)")
    ap.add_argument("--out", type=Path, default=SFT)
    args = ap.parse_args()

    files = inputs(args.split, args.inputs) + list(args.extra_inputs)
    if not files:
        sys.exit(f"no trajectory files for split {args.split} in {DATA}")

    n = args.n or SPLIT_SIZES[args.split]
    tasks = {t.task_id: t for t in T.generate(seed=args.task_seed, n=n, split=args.split,
                                              world_seed=args.world_seed)}
    trajs, sources = [], {}
    for path in files:
        got = read_jsonl(path)
        sources[path.name] = len(got)
        trajs.extend(got)

    print(f"{len(trajs)} episodes from {len(files)} file(s), {len(tasks)} tasks in {args.split}")
    kept, rejected, n_repaired = select(trajs, tasks, step_slack=args.step_slack,
                                        recovery_share=args.recovery_share,
                                        repair=not args.no_repair)
    records = [record(t, tasks[t.task_id]) for t in kept]

    lengths = None
    if args.tokenizer:
        records, lengths = _lengths(records, args.tokenizer, args.max_seq)
        rejected[Reject.TOO_LONG.value] = lengths["dropped_over_max_seq"]

    val = split_val([t for t in kept if t.task_id in {r["task_id"] for r in records}],
                    tasks, frac=args.val_frac)
    # fit/val, not train/val: `train` already names the entity partition every one of these came
    # from, and a file called `train_train.jsonl` is how a validation set gets trained on.
    tag = args.tag or args.split
    args.out.mkdir(parents=True, exist_ok=True)
    fit_path, val_path = args.out / f"{tag}.fit.jsonl", args.out / f"{tag}.val.jsonl"
    fit_rows = [r for r in records if r["task_id"] not in val]
    val_rows = [r for r in records if r["task_id"] in val]
    for path, rows in ((fit_path, fit_rows), (val_path, val_rows)):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"  {path.relative_to(ROOT)}: {len(rows)} examples")
    # Bucketing by digest makes the realized share approximate, and on a small pool it can round
    # to nothing. Loud, because a training run with an empty validation file reports a val loss of
    # nothing at all and looks like it converged.
    if records and args.val_frac > 0 and not val_rows:
        print(f"  WARNING: no shape group fell in the validation bucket at --val-frac "
              f"{args.val_frac}. The pool holds {len(set(shape_groups(kept, tasks).values()))} "
              f"groups; raise --val-frac or collect more before training on this.")

    stats = {
        "split": args.split, "tag": tag,
        "task_seed": args.task_seed, "world_seed": args.world_seed,
        "step_slack": args.step_slack, "recovery_share_cap": args.recovery_share,
        "val_frac_requested": args.val_frac,
        "fit": len(fit_rows),
        "val": len(val_rows),
        # The realized share, because digest bucketing only approximates the requested one and the
        # gap is largest on exactly the small pools where it matters.
        "val_frac_realized": round(len(val_rows) / len(records), 4) if records else None,
        "shape_groups": len(set(shape_groups(kept, tasks).values())),
        # Named for what it guarantees rather than for how it is computed: no canonical solution
        # and no minimal pair straddles the split, so val loss is not scored on a shape the model
        # was fit on.
        "val_is_shape_disjoint": True,
        **summarise(records, rejected, tasks, sources, n_repaired),
        **({"lengths": lengths} if lengths else {}),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"sft_dataset_{tag}.json").write_text(json.dumps(stats, indent=2) + "\n")

    print(f"\n  kept {stats['examples']} of {stats['episodes_read']} episodes, "
          f"covering {stats['tasks_covered']}/{stats['tasks_in_split']} tasks "
          f"({stats['distinct_solutions']} distinct solutions)")
    print(f"  recovery: {stats['recovery']['kept']} kept of {stats['recovery']['available']} "
          f"available ({stats['recovery']['share']} of the mix)")
    print("  rejected: " + ", ".join(f"{k}={v}" for k, v in stats["rejected"].items() if v))
    print(f"  → results/sft_dataset_{tag}.json")


if __name__ == "__main__":
    main()

"""Group rollouts: the half of Part 6 that has to run *before* a GPU is rented.

`reward.py` scores one episode and tells you when a group of them cannot produce a gradient.
`scripts/train_grpo.py` will take those advantages and do something with them on a rented box.
Between the two sits the question that decides how the rented day goes, and this file is the only
thing that can answer it: **when this student samples G rollouts of one task, do they disagree?**

GRPO's advantage is `(r - group_mean) / group_std`. If all G rollouts on a task score the same the
std is 0, the advantage is undefined, and that task contributes nothing. The spec's fallback ladder
— filter the dead groups, then rebuild the curriculum, then pivot to DPO — is pre-decided precisely
because discovering the answer at hour six of a rented day is the expensive way to learn it. So the
measurement is taken here, on the laptop, against the SFT adapter, through the same `complete()`
the trainer will drive. No gradients, no torch, no rental.

Five decisions, and four of them are about what is held fixed:

  1. **Temperature must be above zero, and 0.0 is refused rather than warned about.** At greedy
     decoding every rollout in a group is the same trajectory, every group is zero-variance, and
     the probe reports a 100% stall that belongs to the sampler rather than to the curriculum —
     the most expensive wrong conclusion available here, since it points at fallback rung 3.

  2. **Everything except the policy's sampling is held fixed across a group.** Same world seed,
     same paraphrase, same injected-failure stream (`arm_failures(..., attempt=0)`, which
     `collect_one` already pins). A group whose rollouts saw different phrasings or different
     injected timeouts still produces a reward spread — and GRPO would credit the policy for it.
     The advantage has to be attributable to what the policy did, or it is noise with a
     normalisation applied.

  3. **Groups are written whole, and resume counts them.** The output is append-only JSONL like
     every other collection in this repo, but the unit is the group, not the episode: a file
     holding 5 of 8 rollouts would be read back as a group of 5 with a spread the policy never
     had. A crash therefore costs the group in flight and nothing else, and resume skips a task
     only once G records for it are on disk.

  4. **Rewards are recomputed on read, never stored.** The rollouts are what cost wall clock; the
     reward is a pure function of them. That is what makes the spec's "add penalties one at a
     time, check the taxonomy between" free — re-running this with `--shaping spec` re-scores the
     same episodes rather than sampling new ones, so a shaping ablation is a re-read and not a
     second night of decoding.

  5. **`train` and `test` are refused as rollout pools.** Part 6: roll out on the disjoint 200-task
     RL set, never the SFT training tasks and never the frozen test set. A flag is a worse place to
     enforce that than an error.

What comes out is `results/rl_probe_<run>.json` — the zero-variance fraction and *why* each dead
group died — plus a per-task CSV, which is what the curriculum rebuild in fallback rung 2 reads:
80% of the RL set should be tasks the checkpoint solves between 30% and 70% of the time, and that
number cannot be known without rolling out.

    python -m distill.rollout --model local:adapters/train_r16_attn_lr0.0001_e2 \
        --split rl --pilot 25 --group-size 8 --temperature 0.8
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import xworld_env.tasks as T
from distill.models import PROVIDERS, FatalProviderError
from distill.reward import SPEC, SUCCESS_ONLY, Reward, advantages, group_stats, zero_variance
from distill.trajectory import Trajectory, read_jsonl

# The episode loop, imported rather than re-implemented — the same argument `eval/run_eval.py`
# makes. `collect_one` is reset → arm → run → verify in the one order that keeps the injected
# failures armed and the verdict written by the one verifier. A second copy of that sequence here
# is exactly where the training filter and the reward would drift apart, and Part 6 optimises
# against whichever of the two is more lenient. It lives under `scripts/` because that is what
# first needed it; importing upward is the smaller cost.
from scripts.collect_teacher import SPLIT_SIZES, collect_one, pilot_scope, slugify
from xworld_env.world import World

ROOT = Path(__file__).resolve().parents[1]
ROLLOUTS = ROOT / "data" / "rollouts"
RESULTS = ROOT / "results"

# Part 1.5's bands, by how often the checkpoint solves a task. The middle band is where a policy
# gradient has something to work with: a task solved 0/8 times and a task solved 8/8 times are both
# gradient-free, and they are gradient-free for opposite reasons.
TRAINABLE = (0.3, 0.7)
TARGET_BANDS = {"trainable": 0.8, "control": 0.1, "hard": 0.1}

SHAPINGS = {"success-only": SUCCESS_ONLY, "spec": SPEC}


def band(success: float) -> str:
    """Which of Part 1.5's three bands one task's rollout success rate falls in."""
    if success > TRAINABLE[1]:
        return "control"
    if success < TRAINABLE[0]:
        return "hard"
    return "trainable"


def sample_seed(task_id: str, seed: int, k: int) -> int:
    """The seed for rollout `k` of one task's group.

    `zlib.crc32`, not the builtin `hash()`, for the same reason `World.arm_failures` says: string
    hashing is salted per process unless PYTHONHASHSEED is pinned, so a seed derived from `hash()`
    is a determinism bug that surfaces days later as a group that cannot be reproduced.

    Keyed on the task rather than on a running counter so a resumed run re-rolls a group into the
    same G samples it would have drawn on the first attempt.
    """
    return zlib.crc32(f"{task_id}|{seed}|{k}".encode())


@dataclass
class Group:
    """G rollouts of one task, and the gradient they can or cannot produce."""

    task_id: str
    family: str
    expected_steps: int
    trajectories: list[Trajectory]
    rewards: list[float]

    @property
    def size(self) -> int:
        return len(self.rewards)

    @property
    def solved(self) -> int:
        return sum(t.verified() for t in self.trajectories)

    @property
    def success(self) -> float:
        return self.solved / self.size if self.size else 0.0

    @property
    def dead(self) -> bool:
        return zero_variance(self.rewards)

    @property
    def advantages(self) -> list[float] | None:
        return advantages(self.rewards)

    @property
    def kind(self) -> str:
        """Why this group died, or `live`.

        The three dead kinds want three different responses and a single `zero_variance` count
        cannot tell them apart. `all_failed` is the curriculum being too hard and is what fallback
        rung 2 exists for; `all_solved` is the curriculum being too easy, which costs rollouts
        rather than training; `all_unsafe` is a task the policy writes recklessly on every single
        time, which is a finding about the policy and not about the batch.
        """
        if not self.dead:
            return "live"
        if all(not (t.channels or {}).get("safety_ok", True) for t in self.trajectories):
            return "all_unsafe"
        if self.solved == self.size:
            return "all_solved"
        if self.solved == 0:
            return "all_failed"
        # Same reward, different verdicts: only reachable under shaping, where a solved episode
        # that overspent steps can land on a failed one's score.
        return "all_equal"

    @property
    def band(self) -> str:
        return band(self.success)

    def row(self) -> dict:
        """One line of the per-task CSV the curriculum rebuild reads."""
        return {
            "task_id": self.task_id,
            "family": self.family,
            "expected_steps": self.expected_steps,
            "rollouts": self.size,
            "solved": self.solved,
            "success": round(self.success, 4),
            "mean_reward": round(statistics.fmean(self.rewards), 4),
            "reward_std": round(statistics.pstdev(self.rewards), 4),
            "dead": int(self.dead),
            "kind": self.kind,
            "band": self.band,
            "mean_steps": round(statistics.fmean([t.n_steps for t in self.trajectories]), 2),
        }


def rollout_group(task, client, world: World, *, size: int = 8, max_steps: int = 10,
                  reward_fn: Reward = SUCCESS_ONLY, seed: int = 0, paraphrase_seed: int = 1,
                  attempt: int = 0) -> Group:
    """Sample `size` rollouts of one task and score them.

    The paraphrase is fixed for the whole group by construction rather than by machinery:
    `collect_one` derives the surface form from `(task_id, paraphrase_seed, attempt)`, all three of
    which are constant across the loop below. Decision 2 — nothing but the sampler varies.

    `source="student"` because these are the policy's own trajectories. Part 7's authored
    escalation targets and Part 2's teacher episodes live in the same record shape and the label is
    the only thing that keeps them apart in a mixed dataset.
    """
    trajs: list[Trajectory] = []
    for k in range(size):
        s = sample_seed(task.task_id, seed, k)
        if hasattr(client, "reseed"):
            client.reseed(s)
        traj = collect_one(task, client, world, max_steps=max_steps,
                           paraphrase_seed=paraphrase_seed, attempt=attempt, source="student")
        # What the sampler was told, beside `tool_choice`, which the loop already records for the
        # same reason: two rollouts drawn at different temperatures are not a group. `None` for a
        # hosted provider, whose sampler this process cannot pin — recorded as absent rather than
        # as a number that was never applied.
        traj.usage["temperature"] = getattr(client, "temperature", None)
        traj.usage["sample_seed"] = s if hasattr(client, "reseed") else None
        trajs.append(traj)
    return Group(task_id=task.task_id, family=task.family,
                 expected_steps=int(getattr(task, "expected_steps", 0) or 0),
                 trajectories=trajs, rewards=[reward_fn(task, t) for t in trajs])


def regroup(trajs: list[Trajectory], tasks: dict, reward_fn: Reward, size: int) -> list[Group]:
    """Rebuild groups from trajectories on disk, scoring them with `reward_fn` (decision 4).

    Groups short of `size` are dropped rather than scored: they are the crash-in-flight case, and a
    partial group read back as a whole one reports a spread the policy never produced.
    """
    by_task: dict = collections.defaultdict(list)
    for t in trajs:
        if t.task_id in tasks:
            by_task[t.task_id].append(t)
    groups = []
    for task_id, group in by_task.items():
        if len(group) < size:
            continue
        task = tasks[task_id]
        group = group[:size]
        groups.append(Group(task_id=task_id, family=task.family,
                            expected_steps=int(getattr(task, "expected_steps", 0) or 0),
                            trajectories=group,
                            rewards=[reward_fn(task, t) for t in group]))
    return groups


def by_family(groups: list[Group]) -> dict:
    """Per-family success and death rate — the table fallback rung 2 rebuilds the RL set from."""
    out: dict = {}
    for fam in sorted({g.family for g in groups}):
        gs = [g for g in groups if g.family == fam]
        out[fam] = {
            "groups": len(gs),
            "mean_success": round(statistics.fmean([g.success for g in gs]), 4),
            "mean_reward": round(statistics.fmean([r for g in gs for r in g.rewards]), 4),
            "zero_variance": sum(g.dead for g in gs),
            "zero_variance_share": round(sum(g.dead for g in gs) / len(gs), 4),
            "bands": dict(collections.Counter(g.band for g in gs)),
        }
    return out


def bands(groups: list[Group]) -> dict:
    """The realized 80/10/10 split, against the target Part 1.5 sets for it."""
    counts = collections.Counter(g.band for g in groups)
    n = len(groups) or 1
    return {b: {"groups": counts.get(b, 0), "share": round(counts.get(b, 0) / n, 4),
                "target": TARGET_BANDS[b]}
            for b in ("trainable", "control", "hard")}


def reads_as(stats: dict, groups: list[Group]) -> dict:
    """Which rung of the spec's fallback ladder these numbers point at.

    A read-out, not a decision: it restates the measured fractions as the rung whose precondition
    they match, so the choice is made against a number rather than against how hour six felt. The
    thresholds are the spec's own framing — rung 1 handles dead groups at the margin, rung 2 is for
    when the dead groups are mostly `all_failed` (a curriculum sitting off the policy's frontier),
    and rung 3 is for when there is neither a trainable band nor a live batch to rebuild one out of.

    Rung 3 needs *both* conditions, because they measure different things and either one alone
    points the wrong way. The trainable band is tasks solved 30-70% of the time, and its resolution
    is 1/G — at G=8 a task can only land on eighths, so a narrow band read off a small group size
    understates itself. Live groups are the direct measurement: any group with spread produces a
    gradient whether or not its success rate sits inside the band. Abandoning GRPO while half the
    batch is still training would be reading the band's quantisation as a stall.
    """
    dropped = stats.get("dropped_share") or 0.0
    kinds = collections.Counter(g.kind for g in groups)
    dead = sum(v for k, v in kinds.items() if k != "live") or 1
    trainable = sum(g.band == "trainable" for g in groups) / (len(groups) or 1)
    failed_share = kinds.get("all_failed", 0) / dead

    if dropped <= 0.3:
        rung, why = 1, (f"{dropped:.0%} of groups are zero-variance; filtering them (DAPO dynamic "
                        f"sampling) leaves {1 - dropped:.0%} of the batch producing gradient")
    elif trainable >= 0.2 or dropped < 0.7:
        rung, why = 2, (f"{dropped:.0%} of groups are dead and {failed_share:.0%} of those are "
                        f"all-failed, but {trainable:.0%} of tasks sit in the 30-70% band and "
                        f"{1 - dropped:.0%} of groups still have spread — rebuild the RL set to "
                        f"80/10/10 out of them before renting")
    else:
        rung, why = 3, (f"{dropped:.0%} of groups are dead and only {trainable:.0%} of tasks are in "
                        f"the 30-70% band, so there is neither a live batch nor a band to rebuild "
                        f"a curriculum from — the pairs for iterative DPO (verified teacher vs "
                        f"failed student) are already on disk")
    return {"rung": rung, "why": why,
            "zero_variance_by_kind": dict(kinds.most_common()),
            "trainable_share": round(trainable, 4),
            # The band's resolution: at G=8 a task's success rate can only land on eighths, so the
            # share above is quoted against the grid it was measured on.
            "band_resolution": round(1 / (groups[0].size if groups else 1), 4)}


# ── the client ────────────────────────────────────────────────────────────────────────────────
LOCAL = "local"


def split_spec(spec: str) -> tuple[str, str]:
    """`local:adapters/<run>` → `("local", "adapters/<run>")`, checked before anything is loaded.

    Called from `main` ahead of the run rather than from `client_for`, because the provider and the
    model name go into the output filename — and a spec that fails to split there would fail after
    the resume filter had already been asked about a file named for half of it.
    """
    if ":" not in spec:
        sys.exit(f"--model: {spec!r} is not a provider:model pair — one token names the model and "
                 f"one names what serves it (try local:adapters/<run>, or {sorted(PROVIDERS)})")
    provider, model = spec.split(":", 1)
    if provider != LOCAL and provider not in PROVIDERS:
        sys.exit(f"--model: unknown provider {provider!r}; have {sorted([*PROVIDERS, LOCAL])}")
    return provider, model


def client_for(spec: str, *, temperature: float, max_tokens: int):
    """`local:<repo or adapter dir>` or `provider:model` → something with `complete()`.

    The twin of `eval/run_eval.py`'s. Deliberately not shared: that one pins `tool_choice="auto"`
    because evaluation measures whether a model calls a tool at all, and this one pins temperature
    above zero because a rollout group needs spread. Both constraints are the point of their own
    file, and a single constructor would have to relax one of them.
    """
    provider, model = split_spec(spec)
    if provider == LOCAL:
        from distill.local import LocalModel
        return LocalModel(model, temperature=temperature, max_tokens=max_tokens)
    from distill.models import ChatModel
    # `auto`, never `required`: Part 6 says free decoding during rollouts unless the logprobs are
    # masked the same way, and a forced call scored by an unforced policy is an off-policy gradient.
    return ChatModel(model, provider=provider, temperature=temperature,
                     max_tokens=max_tokens, tool_choice="auto")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="local:<mlx repo or adapter dir>, or provider:model. Start from the SFT "
                         "adapter, never from base — that is what the probe is about")
    ap.add_argument("--split", default="rl", choices=T.SPLITS)
    ap.add_argument("--n", type=int, default=None, help="tasks to generate (default: split size)")
    ap.add_argument("--pilot", type=int, default=None,
                    help="first N tasks of the split — a strict prefix, so two probes of different "
                         "checkpoints roll out on the same pool")
    ap.add_argument("--group-size", type=int, default=8, metavar="G",
                    help="rollouts per task. The spec's range is 8-16; 8 is the floor because "
                         "group size trades against group-mean quality more gently than sequence "
                         "length trades against memory")
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="must be > 0 (decision 1): at 0.0 every rollout in a group is identical "
                         "and the stall the probe reports is the sampler's, not the curriculum's")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--shaping", default="success-only", choices=sorted(SHAPINGS),
                    help="which reward. `success-only` is where a run starts; `spec` adds the "
                         "invalid-call and over-step penalties. Re-scoring is free — it re-reads "
                         "the rollouts on disk rather than drawing new ones")
    ap.add_argument("--seed", type=int, default=0, help="rollout sampling seed")
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--paraphrase-seed", type=int, default=1)
    ap.add_argument("--attempt", type=int, default=0,
                    help="which surface form every rollout of a group is asked in — one per task, "
                         "fixed across the group")
    ap.add_argument("--stop-after", type=int, default=0, metavar="GROUPS",
                    help="bound the session: stop after this many fresh groups. Resume picks up "
                         "the rest — this machine heat-soaks under sustained Metal load")
    ap.add_argument("--throttle", type=float, default=0.0, metavar="FRAC",
                    help="sleep FRAC x the time each group took, to hold the thermals down. "
                         "Stacks with --stop-after, never traded against it")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="hosted providers only; checked before each group, never after")
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--restart", action="store_true", help="discard the rollouts already on disk")
    ap.add_argument("--score-only", action="store_true",
                    help="skip sampling entirely and re-report what is already on disk under a "
                         "different --shaping")
    args = ap.parse_args()

    if args.temperature <= 0:
        sys.exit("--temperature must be > 0: greedy decoding makes every rollout in a group "
                 "identical, so 100% of groups come out zero-variance by construction and the "
                 "probe reports the sampler's stall as the curriculum's. See decision 1.")
    if args.split != "rl":
        sys.exit(f"--split {args.split}: Part 6 rolls out on the disjoint rl set only — never the "
                 f"SFT training tasks (the policy already imitated them) and never the frozen test "
                 f"set (which is the exam). Regenerate the rl split if it is too small.")
    if args.group_size < 2:
        sys.exit("--group-size must be at least 2; a group of one has no mean to subtract.")
    split_spec(args.model)

    reward_fn = SHAPINGS[args.shaping]
    n = args.n or SPLIT_SIZES[args.split]
    tasks = T.generate(seed=args.task_seed, n=n, split=args.split, world_seed=args.world_seed)
    scope = pilot_scope(tasks, args.pilot)
    by_id = {t.task_id: t for t in tasks}

    provider, model = split_spec(args.model)
    # Group size and temperature ride in the filename, like the phrasing does in `run_eval`: resume
    # keys on task ids, so a G=16 run appending to a G=8 file would skip every task the first run
    # covered and report a group size it never sampled.
    stem = f"rollout_{slugify(provider, model)}_{args.split}_g{args.group_size}_t{args.temperature:g}"
    out = ROLLOUTS / f"{stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.restart and out.exists():
        out.unlink()

    on_disk = read_jsonl(out) if out.exists() else []
    done = {tid for tid, c in collections.Counter(t.task_id for t in on_disk).items()
            if c >= args.group_size}
    todo = [t for t in scope if t.task_id not in done]

    print(f"{args.model} x {len(scope)} {args.split} tasks x G={args.group_size} "
          f"@ temperature {args.temperature}, shaping {args.shaping}")
    print(f"  {len(done)} group(s) already on disk, {len(todo)} to go"
          + (f", stopping after {args.stop_after}" if args.stop_after else ""))

    client, world, stopped, errors = None, None, None, []
    spent, costs = 0.0, []
    if todo and not args.score_only:
        client = client_for(args.model, temperature=args.temperature, max_tokens=args.max_tokens)
        world = World(seed=args.world_seed)

    started = time.perf_counter()
    with out.open("a") as sink:
        for i, task in enumerate(todo if not args.score_only else [], 1):
            if args.stop_after and i > args.stop_after:
                stopped = f"--stop-after {args.stop_after} groups"
                break
            if args.budget_usd is not None:
                nxt = statistics.fmean(costs) if costs else 0.0
                if spent + nxt > args.budget_usd:
                    stopped = f"budget: ${spent:.4f} spent, next group ~${nxt:.4f}"
                    break
            t0 = time.perf_counter()
            try:
                g = rollout_group(task, client, world, size=args.group_size,
                                  max_steps=args.max_steps, reward_fn=reward_fn, seed=args.seed,
                                  paraphrase_seed=args.paraphrase_seed, attempt=args.attempt)
            except FatalProviderError as e:
                stopped = f"provider refused the run — {str(e)[:200]}"
                print(f"  [{i}/{len(todo)}] {task.task_id}  FATAL {e}", flush=True)
                break
            except Exception as e:  # noqa: BLE001 — one dead group must not end the probe
                errors.append((task.task_id, f"{type(e).__name__}: {e}"))
                print(f"  [{i}/{len(todo)}] {task.task_id}  ERROR {type(e).__name__}: "
                      f"{str(e)[:140]}", flush=True)
                continue
            dt = time.perf_counter() - t0

            # Decision 3: the whole group, in one flush, or not at all.
            sink.write("".join(json.dumps(t.to_dict()) + "\n" for t in g.trajectories))
            sink.flush()
            cost = sum(t.usage.get("cost_usd", 0.0) for t in g.trajectories)
            costs.append(cost)
            spent += cost
            print(f"  [{i}/{len(todo)}] {g.task_id:<28} {g.family:<18} "
                  f"solved {g.solved}/{g.size}  r {statistics.fmean(g.rewards):+.3f}  "
                  f"{'DEAD ' + g.kind if g.dead else 'live':<16} {dt:6.1f}s", flush=True)

            if args.throttle > 0:
                time.sleep(dt * args.throttle)

    if world is not None:
        world.close()

    # Read back through `regroup`, so resumed groups count and the reward is applied to every
    # episode by the same function — including the ones an earlier session sampled.
    groups = regroup(read_jsonl(out) if out.exists() else [], by_id, reward_fn, args.group_size)
    groups = [g for g in groups if g.task_id in {t.task_id for t in scope}]
    if not groups:
        sys.exit("no complete groups on disk yet — nothing to report.")

    stats = group_stats([g.rewards for g in groups])
    ladder = reads_as(stats, groups)
    band_table = bands(groups)

    print(f"\n{'':<24}{'groups':>8}{'dead':>8}{'share':>8}{'mean r':>9}{'success':>9}")
    print("-" * 66)
    print(f"{'all':<24}{stats['groups']:>8}{stats['zero_variance']:>8}"
          f"{stats['dropped_share']:>8.0%}{stats['mean_reward']:>9.3f}"
          f"{statistics.fmean([g.success for g in groups]):>9.0%}")
    for fam, row in by_family(groups).items():
        print(f"{fam:<24}{row['groups']:>8}{row['zero_variance']:>8}"
              f"{row['zero_variance_share']:>8.0%}{row['mean_reward']:>9.3f}"
              f"{row['mean_success']:>9.0%}")

    print(f"\nzero-variance groups by kind: {ladder['zero_variance_by_kind']}")
    print("  all_failed = the curriculum sits off the policy's frontier (rung 2)")
    print("  all_solved = gradient-free too, but it costs rollouts rather than training")
    print("  all_unsafe = every rollout wrote something it should not have. A finding, not a batch "
          "problem")
    print(f"\nbands (Part 1.5 targets 80/10/10, measured to {1 / args.group_size:.0%} "
          f"resolution at G={args.group_size}):  "
          + "  ".join(f"{b} {v['share']:.0%} (target {v['target']:.0%})"
                      for b, v in band_table.items()))
    print(f"\nthese numbers read as fallback rung {ladder['rung']}:\n  {ladder['why']}")
    if stopped:
        print(f"\n  STOPPED EARLY  {stopped}")
    if errors:
        print(f"  {len(errors)} group(s) errored and were not written: {errors[:3]}")

    payload = {
        "model": args.model, "split": args.split, "tasks_in_scope": len(scope),
        "group_size": args.group_size,
        # The one sampling setting the whole table was measured under. Two checkpoints probed at
        # different temperatures have not been compared.
        "decoding": {"temperature": args.temperature, "max_tokens": args.max_tokens,
                     "tool_choice": "auto", "max_steps": args.max_steps, "seed": args.seed},
        "shaping": {"name": args.shaping, **vars(reward_fn)},
        "seeds": {"task": args.task_seed, "world": args.world_seed,
                  "paraphrase": args.paraphrase_seed, "attempt": args.attempt},
        "group_stats": stats,
        "ladder": ladder,
        "bands": band_table,
        "by_family": by_family(groups),
        "mean_success": round(statistics.fmean([g.success for g in groups]), 4),
        "unsafe_write_rate": round(
            sum(not (t.channels or {}).get("safety_ok", True)
                for g in groups for t in g.trajectories)
            / sum(g.size for g in groups), 4),
        "rollouts": sum(g.size for g in groups),
        "wall_clock_s": round(time.perf_counter() - started, 1),
        "stopped_early": stopped, "errors": errors[:10],
        "trajectories": str(out.relative_to(ROOT)),
    }
    if client is not None and hasattr(client, "summary"):
        # Decode throughput and peak memory for the episodes *this* process sampled. Part 6's
        # dominant cost is rollout generation, and this is the only measurement of it taken before
        # the rented day prices it in VRAM.
        payload["local"] = client.summary()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"rl_probe_{stem}.json").write_text(json.dumps(payload, indent=2) + "\n")

    cols = list(groups[0].row())
    lines = [",".join(cols)]
    lines += [",".join(str(g.row()[c]) for c in cols) for g in sorted(groups, key=lambda g: g.task_id)]
    (args.out / f"rl_probe_{stem}.csv").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {args.out / f'rl_probe_{stem}.json'} and {args.out / f'rl_probe_{stem}.csv'}")


if __name__ == "__main__":
    main()

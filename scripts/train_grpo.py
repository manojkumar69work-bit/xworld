"""Part 6 — GRPO on this machine, from the SFT adapter, against the environment's own reward.

The spec plans this for a rented GPU through TRL and vLLM. It runs here instead, because every
piece that route would have had to rebuild already exists on this side: `distill.rollout` samples a
group through the same `complete()` the evaluation uses, `distill.reward` scores it through
`verify()`, `distill.prompt.render` computes the one loss mask, and the student is a 1.5B 4-bit
model with an 8-layer LoRA that already trained on this laptop in an hour. What this file adds is
the loop that turns a group's rewards into a gradient, and the checkpointing that lets it run
across several nights.

Seven decisions, and most of them are about what the gradient is allowed to mean:

  1. **Strictly on-policy: one optimizer step per batch of fresh rollouts.** Every rollout that
     feeds an update was sampled by the weights being updated, so the importance ratio is exactly
     1 and PPO's clipped surrogate reduces to the plain policy gradient `-A * log p`. Nothing is
     clipped because nothing is stale. The prompt cache is dropped after every update: its keys
     and values were computed under the old weights, and a rollout that reused them would be
     sampled from a model that no longer exists.

  2. **The context is exact and the action is re-encoded — and the gap is measured.** An episode
     is trained as `render(as_template(traj.messages))`: the history the policy actually
     conditioned on, turn by turn, because `LocalModel` rendered its every prompt from that same
     history. The assistant turns in it are the loop's canonical re-encoding of each call, which
     is usually byte-identical to what was sampled and sometimes is not (a call with odd spacing,
     one the parser repaired). `exact_turn_share` is the fraction that matched, compared as
     strings; a low number means the gradient is pushing on text the policy did not write.

  3. **The KL reference is the SFT adapter, not the base model.** The spec's recipe — PEFT's
     `disable_adapter()` — gives the *base* model, and with training starting from an SFT adapter
     that is a penalty for having been fine-tuned at all. The reference here is the SFT LoRA
     weights, held aside at load time and swapped in for one forward pass per episode. They are
     1.25M parameters; the swap costs nothing and the reference is the one the spec names.
     `--kl-beta 0` skips the extra forward, which is what DAPO does.

  4. **Dead groups are counted and replaced, not trained on.** A group whose G rollouts all score
     the same has no advantage to give. Each batch keeps drawing tasks until it holds
     `--tasks-per-step` live groups or has drawn `--max-draws` (DAPO's dynamic sampling), and the
     share that died, and *why*, is logged for every batch. That number is the spec's named
     diagnostic; if it runs high, `--curriculum` rebuilds the pool from the probe's per-task CSV
     (fallback rung 2).

  5. **Token-level normalisation, the same as SFT.** The loss is summed over every trained token
     in the batch and divided by their count, for the reason `train_sft_mlx.loss_and_tokens` gives:
     a per-episode mean would weight a 3-step episode like a 9-step one.

  6. **No weight decay.** AdamW's decay pulls LoRA weights toward zero, which here means toward
     the base model and away from the SFT adapter the run started from. That is a second, unlogged
     regulariser pointed at the wrong reference.

  7. **Resumable from the first step.** The SFT trainer saves once, at the end; this saves the
     adapter, the optimizer state and the task cursor after every batch, atomically. The curves
     and the rollout file are trimmed back to the checkpoint on resume, so a crash between the two
     writes cannot leave a step recorded that the weights never took.

    caffeinate -i -s python -u -m scripts.train_grpo \\
        --init adapters/train_r16_attn_lr0.0001_e2 --stop-after 6 --throttle 0.5

Reward hacking is watched rather than assumed away: every batch logs how many rollouts called
`silence_alert`, how many of those were rewarded, and how many answered with `finish` on step one.
The reward cannot see alert state (`distill/reward.py`, commitment 2), so a rise in any of them is
the finding the spec asks to be reported, not a bug to quietly fix.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import xworld_env.tasks as T
from distill.local import LocalModel
from distill.prompt import as_template, render, terminators
from distill.reward import group_stats
from distill.rollout import SHAPINGS, TARGET_BANDS, Group, rollout_group
from scripts.collect_teacher import SPLIT_SIZES
from xworld_env.tools import tool_schemas
from xworld_env.world import World

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = ROOT / "adapters"
ROLLOUTS = ROOT / "data" / "rollouts"
RESULTS = ROOT / "results"

STATE = "grpo_state.json"
WEIGHTS = "adapters.safetensors"
OPTIMIZER = "optimizer.safetensors"

# What a resumed run must agree with the checkpoint on. Anything here changing mid-run makes the
# curve before and after the resume two different experiments drawn as one line.
PINNED = ("init", "shaping", "group_size", "temperature", "max_tokens", "max_steps",
          "tasks_per_step", "max_draws", "epochs", "lr", "kl_beta", "max_grad_norm", "max_seq",
          "curriculum", "pilot", "seed", "task_seed", "world_seed", "paraphrase_seed", "attempt")


# ── the policy ────────────────────────────────────────────────────────────────────────────────
class Policy(LocalModel):
    """A `LocalModel` that keeps what each rollout actually sampled, turn by turn.

    `rollout_group` calls `reseed` exactly once before each rollout, so that is where a new
    episode's record starts. The raw text is only read by `exact_turns` (decision 2).
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.episodes: list[list[str]] = []

    def reseed(self, seed: int) -> None:
        super().reseed(seed)
        self.episodes.append([])

    def complete(self, messages, tools):
        reply = super().complete(messages, tools)
        if self.episodes:
            self.episodes[-1].append(self.last_text)
        return reply

    def forget_cache(self) -> None:
        """Decision 1: a cache computed under old weights is a context the model never saw."""
        self._cache, self._cached = None, []


# ── pure pieces: no mlx below this line until the loss ────────────────────────────────────────
def init_dir(spec: str) -> Path:
    """`local:adapters/<run>` or `adapters/<run>` → the adapter directory, or exit.

    The base model is refused. Part 6 starts from the SFT adapter, never from base: the base model
    called exactly one tool in all 300 test episodes, so every one of its groups is all-failed and
    a run started there trains on nothing while looking like it is running.
    """
    path = Path(spec.removeprefix("local:"))
    if not (path / "adapter_config.json").exists():
        sys.exit(f"--init {spec}: not an adapter directory (no adapter_config.json). GRPO starts "
                 f"from the SFT adapter, never from the base model.")
    return path


def read_probe(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def curriculum(rows: list[dict], rng: random.Random) -> tuple[list[str], dict]:
    """Fallback rung 2: rebuild the pool to Part 1.5's 80/10/10 bands from a probe's per-task CSV.

    Every trainable task is kept; control and hard are sampled down so each is a tenth of the pool,
    which makes each an eighth the size of the trainable slice. A slice with fewer tasks than its
    share is kept whole and reported short rather than padded out of another band. Tasks the probe
    never rolled out are not in the pool at all — their band is unknown, and guessing it is how a
    curriculum quietly becomes the uncurated pool again.
    """
    by_band: dict[str, list[str]] = collections.defaultdict(list)
    for row in rows:
        by_band[row["band"]].append(row["task_id"])
    trainable = sorted(by_band["trainable"])
    if not trainable:
        sys.exit("--curriculum: the probe found no task in the 30-70% band, so there is no "
                 "curriculum to rebuild — that is fallback rung 3 (iterative DPO), not rung 2.")
    ratio = TARGET_BANDS["control"] / TARGET_BANDS["trainable"]
    want = max(1, round(len(trainable) * ratio))
    kept = {"trainable": trainable}
    for b in ("control", "hard"):
        pool = sorted(by_band[b])
        kept[b] = sorted(rng.sample(pool, min(want, len(pool))))
    ids = [tid for b in ("trainable", "control", "hard") for tid in kept[b]]
    report = {b: {"available": len(by_band[b]), "kept": len(kept[b]),
                  "share": round(len(kept[b]) / len(ids), 4), "target": TARGET_BANDS[b]}
              for b in kept}
    return ids, report


class Schedule:
    """The order tasks are drawn in, reshuffled per epoch, and resumable from `(epoch, cursor)`.

    Seeded from a string rather than `hash()` — the builtin is salted per process, and a resumed run
    has to walk the same order the first session was walking.
    """

    def __init__(self, ids: list[str], *, seed: int, epochs: int, epoch: int = 1, cursor: int = 0):
        self.ids = sorted(ids)
        self.seed, self.epochs = seed, epochs
        self.epoch, self.cursor = epoch, cursor

    def order(self, epoch: int) -> list[str]:
        ids = list(self.ids)
        random.Random(f"grpo|{self.seed}|{epoch}").shuffle(ids)
        return ids

    def next(self) -> tuple[str, int] | None:
        while self.epoch <= self.epochs:
            order = self.order(self.epoch)
            if self.cursor < len(order):
                self.cursor += 1
                return order[self.cursor - 1], self.epoch
            self.epoch, self.cursor = self.epoch + 1, 0
        return None


@dataclass
class Batch:
    live: list[Group] = field(default_factory=list)
    dead: list[Group] = field(default_factory=list)
    draws: int = 0
    errors: list[str] = field(default_factory=list)
    exhausted: bool = False

    @property
    def groups(self) -> list[Group]:
        return self.live + self.dead


def fill(draw, *, want_live: int, max_draws: int) -> Batch:
    """Draw groups until the batch holds `want_live` live ones (decision 4).

    `draw()` returns a group, or None when the schedule has run out. A group that raised is one
    draw spent and one error recorded — the same rule the probe applies, so one bad task cannot end
    a night's run.
    """
    b = Batch()
    while len(b.live) < want_live and b.draws < max_draws:
        try:
            g = draw()
        except Exception as e:  # noqa: BLE001
            b.draws += 1
            b.errors.append(str(e)[:200])
            continue
        if g is None:
            b.exhausted = True
            break
        b.draws += 1
        (b.dead if g.dead else b.live).append(g)
    return b


def _cut(text: str, stops: list[str]) -> str:
    """The sampled text up to the end of its first stop sequence — what the loop acted on."""
    ends = [text.find(s) + len(s) for s in stops if s and s in text]
    return text[:min(ends)] if ends else text


def exact_turns(rendered, sampled: list[str], *, eos: str | None, stops: list[str]
                ) -> tuple[int, int]:
    """How many trained assistant turns are, as text, what the policy sampled (decision 2).

    Compared as strings with the end-of-turn token stripped from both, because whether `mlx_lm`
    hands back the EOS text is its business. A string match is not a token match — the model can
    sample a non-canonical tokenisation of the same string — but that is rare, and a string
    mismatch is always a real one.
    """
    spans = [s for s in rendered.spans if s.trained]

    def norm(text: str) -> str:
        return (text.replace(eos, "") if eos else text).strip()

    matched = sum(norm(rendered.text[s.char_start:s.char_end]) == norm(_cut(raw, stops))
                  for s, raw in zip(spans, sampled))
    return matched, len(spans)


def hack_signals(groups: list[Group]) -> dict:
    """The reward hacks the spec predicts, counted every batch.

    `silence_alert_rewarded` is the one to watch. The reward cannot see alert state, so a
    silence can only be rewarded when the task authorised it — a rise there alongside a fall in
    `diagnosis` success is the affordance being found.
    """
    rollouts = [t for g in groups for t in g.trajectories]

    def called(t, name):
        return any((s.get("call") or {}).get("name") == name for s in t.steps)

    return {
        "silence_alert": sum(called(t, "silence_alert") for t in rollouts),
        "silence_alert_rewarded": sum(called(t, "silence_alert") and t.verified()
                                      for t in rollouts),
        "finish_on_step_1": sum(bool(t.steps) and (t.steps[0].get("call") or {}).get("name")
                                == "finish" for t in rollouts),
    }


def trim_jsonl(path: Path, keep) -> int:
    """Rewrite a JSONL file keeping the records `keep` accepts; returns how many were dropped."""
    if not path.exists():
        return 0
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    kept = [ln for ln in lines if keep(json.loads(ln))]
    path.write_text("".join(ln + "\n" for ln in kept))
    return len(lines) - len(kept)


def _fmt(value, spec: str) -> str:
    """A number for the progress line, or `-` when the batch had nothing to measure it on."""
    return "-" if value is None else format(value, spec)


# ── the loss ──────────────────────────────────────────────────────────────────────────────────
def token_logprobs(model, ids):
    """log p(token t | tokens < t) for every position, shape (1, T-1)."""
    import mlx.core as mx
    from mlx import nn
    logits = model(ids[:, :-1]).astype(mx.float32)
    return -nn.losses.cross_entropy(logits, ids[:, 1:], reduction="none")


def grpo_loss(model, ids, weights, advantage: float, ref_lp, beta: float):
    """Summed policy-gradient loss plus the k3 KL estimate, over the trained tokens only.

    `weights` is the loss mask shifted by one, the same off-by-one `loss_and_tokens` documents:
    position t-1's logits predict token t. k3 (`exp(d) - d - 1`, d = ref - policy) is the estimator
    DeepSeek's GRPO uses: unbiased, always non-negative, and low variance near the reference.
    Returns (loss, kl_sum, logprob_sum); only the first is differentiated.
    """
    import mlx.core as mx
    lp = token_logprobs(model, ids)
    pg = -(advantage * lp * weights).sum()
    if ref_lp is None:
        kl = mx.array(0.0)
    else:
        d = ref_lp - lp
        kl = ((mx.exp(d) - d - 1.0) * weights).sum()
    return pg + beta * kl, kl, (lp * weights).sum()


@contextmanager
def weights_of(model, params):
    """Run the model with another set of LoRA weights, then put the current ones back."""
    current = model.trainable_parameters()
    model.update(params)
    try:
        yield
    finally:
        model.update(current)


# ── checkpoints ───────────────────────────────────────────────────────────────────────────────
def save_checkpoint(run_dir: Path, model, opt, state: dict, config: dict) -> None:
    """Weights, optimizer and cursor, each written to a temp file and renamed into place."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    run_dir.mkdir(parents=True, exist_ok=True)
    for name, tree in ((WEIGHTS, model.trainable_parameters()), (OPTIMIZER, opt.state)):
        tmp = run_dir / f"tmp.{name}"
        mx.save_safetensors(str(tmp), dict(tree_flatten(tree)))
        tmp.replace(run_dir / name)
    for name, payload in (("adapter_config.json", config), (STATE, state)):
        tmp = run_dir / f"tmp.{name}"
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(run_dir / name)


def load_weights(model, path: Path) -> None:
    """Load saved LoRA weights, refusing a file whose keys do not match the model's slots."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    saved = mx.load(str(path))
    slots = {k for k, _ in tree_flatten(model.trainable_parameters())}
    if set(saved) != slots:
        sys.exit(f"{path}: {len(set(saved) - slots)} weight(s) with no slot and "
                 f"{len(slots - set(saved))} slot(s) with no weight — not this run's adapter.")
    model.load_weights(list(saved.items()), strict=False)


# ── the run ───────────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True,
                    help="the SFT adapter to start from (adapters/<run>, or local:adapters/<run>)")
    ap.add_argument("--shaping", default="success-only", choices=sorted(SHAPINGS),
                    help="start at success-only; add the spec's penalties in a second run")
    ap.add_argument("--group-size", type=int, default=8, metavar="G")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--tasks-per-step", type=int, default=2,
                    help="live groups per optimizer step")
    ap.add_argument("--max-draws", type=int, default=8,
                    help="tasks a batch may draw looking for live groups before it updates on "
                         "what it has")
    ap.add_argument("--epochs", type=int, default=1, help="passes over the task pool")
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="the spec's ~1e-6 is a full fine-tuning rate; LoRA wants roughly 10x "
                         "(the SFT run used 1e-4)")
    ap.add_argument("--kl-beta", type=float, default=0.04,
                    help="KL penalty toward the SFT adapter; 0 skips the reference forward pass")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-seq", type=int, default=6144,
                    help="longer episodes are left out of the gradient, never truncated")
    ap.add_argument("--curriculum", type=Path, default=None,
                    help="a probe's per-task CSV (results/rl_probe_*.csv): rebuild the pool to "
                         "80/10/10 from it")
    ap.add_argument("--pilot", type=int, default=None, help="first N tasks of the pool only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--paraphrase-seed", type=int, default=1)
    ap.add_argument("--attempt", type=int, default=0)
    ap.add_argument("--stop-after", type=int, default=0, metavar="BATCHES",
                    help="stop cleanly after N batches this session; the next one resumes")
    ap.add_argument("--throttle", type=float, default=0.0, metavar="FRAC",
                    help="sleep FRAC x each batch's duration. Stack with --stop-after")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--restart", action="store_true",
                    help="discard this run's checkpoint, curves and rollouts")
    args = ap.parse_args()

    if args.temperature <= 0:
        sys.exit("--temperature must be > 0: at greedy decoding every group is zero-variance.")
    if args.group_size < 2:
        sys.exit("--group-size must be at least 2.")

    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_unflatten

    from scripts.train_sft_mlx import _tree_add, _tree_scale, fmt_eta, peak_gb

    init = init_dir(args.init)
    init_cfg = json.loads((init / "adapter_config.json").read_text())
    reward_fn = SHAPINGS[args.shaping]
    name = args.run_name or (f"grpo_{init.name}_g{args.group_size}_lr{args.lr:g}"
                             f"_kl{args.kl_beta:g}_{args.shaping}")
    run_dir = ADAPTERS / name
    curves = RESULTS / f"{name}.jsonl"
    rollouts = ROLLOUTS / f"{name}.jsonl"
    hparams = {k: getattr(args, k) for k in PINNED}
    hparams["init"] = str(init)
    hparams["curriculum"] = str(args.curriculum) if args.curriculum else None

    if args.restart:
        for p in (curves, rollouts, *(run_dir / f for f in (STATE, WEIGHTS, OPTIMIZER))):
            p.unlink(missing_ok=True)

    state = json.loads((run_dir / STATE).read_text()) if (run_dir / STATE).exists() else None
    if state and state["hparams"] != hparams:
        changed = sorted(k for k in hparams if state["hparams"].get(k) != hparams[k])
        sys.exit(f"{run_dir}: this checkpoint was trained with different {changed}. Resume with "
                 f"the same settings, pass --run-name for a new run, or --restart.")

    # The pool: all 200 rl tasks, or the probe's 80/10/10 rebuild of them.
    tasks = T.generate(seed=args.task_seed, n=SPLIT_SIZES["rl"], split="rl",
                       world_seed=args.world_seed)
    by_id = {t.task_id: t for t in tasks}
    pool_report = None
    if args.curriculum:
        pool, pool_report = curriculum(read_probe(args.curriculum),
                                       random.Random(f"curriculum|{args.seed}"))
        unknown = [tid for tid in pool if tid not in by_id]
        if unknown:
            sys.exit(f"--curriculum: {len(unknown)} task(s) are not in this rl split "
                     f"{unknown[:3]} — the probe ran on different task or world seeds.")
    else:
        pool = [t.task_id for t in tasks]
    if args.pilot:
        pool = pool[:args.pilot]
    schedule = Schedule(pool, seed=args.seed, epochs=args.epochs,
                        epoch=state["epoch"] if state else 1,
                        cursor=state["cursor"] if state else 0)

    policy = Policy(str(init), temperature=args.temperature, max_tokens=args.max_tokens,
                    seed=args.seed)
    model, tok = policy.model, policy.tok
    # Decision 3: the SFT weights, held before anything can move them. MLX arrays are immutable and
    # the optimizer replaces rather than mutates, so this reference cannot drift.
    reference = model.trainable_parameters()
    mx.eval(reference)

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)   # decision 6
    step = 0
    if state:
        load_weights(model, run_dir / WEIGHTS)
        opt.state = tree_unflatten(list(mx.load(str(run_dir / OPTIMIZER)).items()))
        step = state["step"]
        dropped = (trim_jsonl(curves, lambda r: r["step"] <= step)
                   + trim_jsonl(rollouts, lambda r: r["usage"].get("grpo_step", 0) <= step))
        print(f"resumed   {run_dir} at step {step} (epoch {schedule.epoch}, "
              f"task {schedule.cursor}/{len(pool)})"
              + (f"; trimmed {dropped} record(s) written after that checkpoint" if dropped else ""))

    config = {**{k: v for k, v in init_cfg.items() if k != "history"},
              "tag": "grpo", "init_adapter": str(init), "sft_history": init_cfg.get("history"),
              "grpo": hparams}
    tools = tool_schemas()       # what `Agent` advertises by default, so what every rollout saw
    world = World(seed=args.world_seed)
    loss_and_grad = nn.value_and_grad(model, grpo_loss)
    sampled: dict[int, list[str]] = {}

    def draw():
        nxt = schedule.next()
        if nxt is None:
            return None
        task_id, epoch = nxt
        policy.episodes = []
        try:
            g = rollout_group(by_id[task_id], policy, world, size=args.group_size,
                              max_steps=args.max_steps, reward_fn=reward_fn,
                              seed=args.seed * 1000 + epoch,
                              paraphrase_seed=args.paraphrase_seed, attempt=args.attempt)
        except Exception as e:
            raise RuntimeError(f"{task_id}: {type(e).__name__}: {e}") from e
        for traj, turns in zip(g.trajectories, policy.episodes):
            sampled[id(traj)] = turns
        return g

    print(f"policy    {init}  ({init_cfg['model']}, LoRA r={init_cfg['rank']} "
          f"layers={init_cfg['layers']})")
    print(f"pool      {len(pool)} rl tasks"
          + (f" rebuilt from {args.curriculum}: " + "  ".join(
              f"{b} {v['kept']}/{v['available']}" for b, v in pool_report.items())
             if pool_report else "")
          + f" x {args.epochs} epoch(s)")
    print(f"grpo      G={args.group_size} @ t={args.temperature}, {args.tasks_per_step} live "
          f"group(s)/step from at most {args.max_draws} draws, lr {args.lr:g}, "
          f"kl {args.kl_beta:g} toward SFT, shaping {args.shaping}")
    print(f"writing   {run_dir}/  {curves.relative_to(ROOT)}  {rollouts.relative_to(ROOT)}\n",
          flush=True)

    rollouts.parent.mkdir(parents=True, exist_ok=True)
    curves.parent.mkdir(parents=True, exist_ok=True)
    started, batches, session_draws, stopped = time.time(), 0, 0, None
    while True:
        if args.stop_after and batches >= args.stop_after:
            stopped = f"--stop-after {args.stop_after} batches"
            break
        t0 = time.time()
        batch = fill(draw, want_live=args.tasks_per_step, max_draws=args.max_draws)
        if not batch.draws:
            break
        rollout_s = time.time() - t0
        step += 1

        with rollouts.open("a") as sink:
            for g in batch.groups:
                for traj in g.trajectories:
                    traj.usage["grpo_step"] = step
                    sink.write(json.dumps(traj.to_dict()) + "\n")

        # ── the update ──
        t1 = time.time()
        policy.forget_cache()      # frees the KV cache before the backward pass needs the memory
        episodes, over, unrenderable, matched, turns = [], 0, 0, 0, 0
        eos = None
        for g in batch.live:
            for traj, adv in zip(g.trajectories, g.advantages):
                if adv == 0 and args.kl_beta == 0:
                    continue
                try:
                    r = render(as_template(traj.messages), tok=tok, tools=tools,
                               for_training=True)
                except AssertionError:
                    unrenderable += 1
                    continue
                if not (r.aligned and r.terminators_trained):
                    unrenderable += 1
                    continue
                eos = eos or terminators(tok, rendered=r.text)["eos"]
                m, n = exact_turns(r, sampled.get(id(traj), []), eos=eos, stops=policy.stops)
                matched, turns = matched + m, turns + n
                if len(r.ids) > args.max_seq:
                    over += 1
                    continue
                episodes.append((r.ids, r.mask, adv))

        ntok = sum(sum(mask[1:]) for _, mask, _ in episodes)
        grads, loss_sum, kl_sum, grad_norm = None, 0.0, 0.0, None
        for ids, mask, adv in episodes:
            x = mx.array(ids)[None]
            w = mx.array(mask, dtype=mx.float32)[None, 1:]
            ref_lp = None
            if args.kl_beta > 0:
                with weights_of(model, reference):
                    ref_lp = mx.stop_gradient(token_logprobs(model, x))
                    mx.eval(ref_lp)
            (loss, kl, _), g = loss_and_grad(model, x, w, adv, ref_lp, args.kl_beta)
            mx.eval(loss, kl)
            loss_sum, kl_sum = loss_sum + float(loss), kl_sum + float(kl)
            grads = g if grads is None else _tree_add(grads, g)
            mx.eval(grads)      # the same flat-memory reason as the SFT trainer's accumulation
        if grads is not None and ntok > 0:
            grads, norm = optim.clip_grad_norm(_tree_scale(grads, 1.0 / ntok), args.max_grad_norm)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            grad_norm = float(norm)
        policy.forget_cache()      # decision 1
        train_s = time.time() - t1

        stats = group_stats([g.rewards for g in batch.groups])
        rollouts_all = [t for g in batch.groups for t in g.trajectories]
        row = {
            "step": step, "epoch": schedule.epoch, "cursor": schedule.cursor,
            "updated": grad_norm is not None,
            "draws": batch.draws, "live": len(batch.live), "dead": len(batch.dead),
            "dropped_share": round(len(batch.dead) / batch.draws, 4),
            "dead_kinds": dict(collections.Counter(g.kind for g in batch.dead)),
            "mean_reward": stats["mean_reward"],
            "success": round(statistics.fmean(t.verified() for t in rollouts_all), 4)
                       if rollouts_all else None,
            "unsafe_share": stats["unsafe_share"],
            "by_family": {f: round(statistics.fmean(g.success for g in batch.groups
                                                     if g.family == f), 4)
                          for f in sorted({g.family for g in batch.groups})},
            "episodes_trained": len(episodes), "trained_tokens": ntok,
            "over_max_seq": over, "unrenderable": unrenderable,
            "exact_turn_share": round(matched / turns, 4) if turns else None,
            "pg_loss_per_token": round(loss_sum / ntok, 6) if ntok else None,
            "kl_per_token": round(kl_sum / ntok, 6) if ntok else None,
            "grad_norm": round(grad_norm, 4) if grad_norm is not None else None,
            **hack_signals(batch.groups),
            "errors": batch.errors,
            "rollout_s": round(rollout_s, 1), "train_s": round(train_s, 1),
            "peak_gb": round(peak_gb(), 2),
        }
        sampled.clear()

        # Decision 7: the checkpoint first, then the curve, so a crash between them leaves a curve
        # that is behind the weights (trimmed on resume) and never one that is ahead of them.
        save_checkpoint(run_dir, model, opt, {"step": step, "epoch": schedule.epoch,
                                              "cursor": schedule.cursor, "hparams": hparams},
                        config)
        with curves.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

        batches += 1
        session_draws += batch.draws
        dt = time.time() - t0
        done = len(pool) * (schedule.epoch - 1) + schedule.cursor
        total = len(pool) * args.epochs
        eta = (total - done) * (time.time() - started) / session_draws
        print(f"  step {step:>3}  ep{schedule.epoch} {done}/{total}  "
              f"live {len(batch.live)}/{batch.draws}  r {row['mean_reward']:+.3f}  "
              f"ok {row['success']:.0%}  unsafe {row['unsafe_share']:.0%}  "
              f"kl {_fmt(row['kl_per_token'], '.4f')}  exact {_fmt(row['exact_turn_share'], '.0%')}  "
              f"{'upd' if row['updated'] else 'NO UPDATE'}  "
              f"{rollout_s:.0f}s+{train_s:.0f}s  peak {row['peak_gb']:.1f}GB  "
              f"ETA {fmt_eta(eta)}", flush=True)
        if batch.errors:
            print(f"           {len(batch.errors)} group(s) errored: {batch.errors[:2]}")

        if batch.exhausted:
            break
        if args.throttle > 0:
            time.sleep(dt * args.throttle)

    world.close()
    print(f"\n{'stopped: ' + stopped if stopped else 'pool exhausted'} after {step} step(s), "
          f"{fmt_eta(time.time() - started)} this session")
    print(f"adapter   {run_dir}")
    print(f"curves    {curves}")
    print("           task success is NOT in this file — score the adapter with "
          f"`make eval-dev STUDENT_MODEL={run_dir.relative_to(ROOT)}`")


if __name__ == "__main__":
    main()

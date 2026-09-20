"""Part 4 — LoRA SFT on Apple silicon, over the mask `distill.prompt` computes.

Why this does not call `mlx_lm.lora`'s own trainer: that trainer builds its own completion-only
mask from a `prompt`/`completion` pair. This project's examples are multi-turn agent episodes
where the assistant writes on turns 1, 3, 5 … and the environment writes the tool results in
between, and the spec's rule 3 is that *every* tool result is masked — training on them teaches
the model to hallucinate database rows, which is catastrophic and invisible in the loss curve.
`distill.prompt.render` already computes that mask, proves its token boundaries, and pins the
turn terminator inside the trained span. So the loop below is ours and the mask is imported;
the alternative was reimplementing the one piece the whole project agrees must exist once.

Three things this refuses to train through, rather than reporting afterwards:

  * **A template that cannot be masked.** `render` asserts prefix-monotonicity; a template that
    rewrites earlier turns when a later one is appended cannot have per-turn spans located at all.
  * **An unaligned assistant span** (`Rendered.aligned` false). The generation prompt was not a
    prefix of the rendered turn, so the assistant header sits inside the trained span and the
    model is being taught to emit its own role header.
  * **An untrained terminator** (`Rendered.terminators_trained` false). Spec rule 4: mask the
    terminator off and the model never learns to stop. It surfaces as `step_cap` and `loop`
    failures you spend days blaming on reasoning, and it is one index in a mask array.

`--preview` prints the masked sequence for a real multi-turn example and exits, which is the
eyeball check the spec asks for before a single run launches.

Physical batch is 1 and the effective batch comes from `--grad-accum`. That is the spec's own
recommendation for 16 GB at agent sequence lengths, and it also means no padding: a padded batch
needs a second mask that has to agree with this one, and two masks that can disagree is exactly
the bug class this file exists to avoid.

**Thermals.** This machine heat-soaks about eight minutes into unbroken Metal load and decays
badly past that, so `--throttle` duty-cycles the loop and `--stop-after` bounds how long the
machine is asked to work. They are not alternatives — use both. Progress prints every step with
an ETA, because a loop that goes silent for ten minutes gets killed.
"""

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load as load_mlx
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

from distill.prompt import Rendered, masked_preview, render
from xworld_env.tools import tool_schemas

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "data" / "sft"
RESULTS = ROOT / "results"
ADAPTERS = ROOT / "adapters"
RUNS_CSV = RESULTS / "runs.csv"

# 4-bit MLX conversions of the Part 3 leaderboard candidates. The 1.5B is the learning run; the
# spec calls 3B the sweet spot on 16 GB and 7B+ rented-GPU only at agent lengths.
DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

# Which projections LoRA adapts. `attn` is the cheap arm of the spec's sweep, `attn+mlp` the one
# with more capacity and more memory. Names are Qwen/Llama-style; a model that names them
# differently will raise from linear_to_lora_layers rather than silently adapt nothing.
TARGETS = {
    "attn": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
    "attn+mlp": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
}


@dataclass
class Example:
    """One rendered episode: the token ids, the loss mask, and where it came from."""

    task_id: str
    family: str
    model: str
    ids: list[int]
    mask: list[int]
    trained_fraction: float
    n_steps: int

    @property
    def n_tokens(self) -> int:
        return len(self.ids)


@dataclass
class RenderReport:
    """What rendering the split proved about the template, before any gradient is computed."""

    n: int = 0
    dropped_long: int = 0
    unaligned: list[str] = field(default_factory=list)
    untrained_terminator: list[str] = field(default_factory=list)
    tokens: int = 0
    trained_tokens: int = 0

    @property
    def trained_fraction(self) -> float:
        return self.trained_tokens / max(1, self.tokens)


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path}: not found — run `make dataset` first")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def render_split(records: list[dict], tok, schemas, *, max_seq: int
                 ) -> tuple[list[Example], RenderReport]:
    """Render every record to ids+mask, and collect what the template proved while doing it.

    Long episodes are dropped rather than truncated: truncating an agent episode cuts it
    mid-trajectory and trains the model to stop in the middle of a tool call, which is the
    `step_cap` failure the spec warns about, manufactured by the trainer instead of the model.
    """
    out: list[Example] = []
    rep = RenderReport()
    for rec in records:
        r: Rendered = render(rec["messages"], tok=tok, tools=schemas, for_training=True)
        rep.n += 1
        if not r.aligned:
            rep.unaligned.append(rec["task_id"])
        if not r.terminators_trained:
            rep.untrained_terminator.append(rec["task_id"])
        if len(r.ids) > max_seq:
            rep.dropped_long += 1
            continue
        rep.tokens += len(r.ids)
        rep.trained_tokens += r.trained_tokens
        out.append(Example(task_id=rec["task_id"], family=rec["family"], model=rec["model"],
                           ids=r.ids, mask=r.mask, trained_fraction=r.trained_fraction,
                           n_steps=rec.get("n_steps", 0)))
    return out, rep


def loss_and_tokens(model, ex: Example) -> tuple[mx.array, mx.array]:
    """Masked next-token cross entropy, summed — plus the number of tokens it was summed over.

    Returned as a sum rather than a mean because gradient accumulation has to average over the
    tokens in the whole effective batch, not over each micro-batch equally: episodes differ in
    length by 4x here, and a per-episode mean would silently weight a 3-step episode the same as
    a 9-step one.

    Position t-1's logits predict token t, so the weight on position t-1 is `mask[t]`. Getting
    this off by one trains the model on the last token of every tool result and stops one token
    short of the terminator — both invisible in the loss curve.
    """
    ids = mx.array(ex.ids)[None]
    logits = model(ids[:, :-1]).astype(mx.float32)
    targets = ids[:, 1:]
    weights = mx.array(ex.mask, dtype=mx.float32)[None, 1:]
    losses = nn.losses.cross_entropy(logits, targets, reduction="none")
    return (losses * weights).sum(), weights.sum()


def evaluate(model, examples: list[Example]) -> float:
    """Token-weighted validation loss.

    A caution the spec is explicit about and this number cannot express: validation loss is a bad
    proxy for task success here. It measures token agreement with the teacher, and many different
    tool sequences reach the same correct database state. `make eval` is the metric that counts;
    this is the curve that tells you whether the optimizer is working.
    """
    if not examples:
        return float("nan")
    total, ntok = 0.0, 0.0
    for ex in examples:
        loss, n = loss_and_tokens(model, ex)
        mx.eval(loss, n)
        total += float(loss)
        ntok += float(n)
    return total / max(ntok, 1.0)


def peak_gb() -> float:
    for name in ("get_peak_memory", "get_peak_memory_size"):
        if hasattr(mx, name):
            return getattr(mx, name)() / 1e9
    if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
        return mx.metal.get_peak_memory() / 1e9
    return float("nan")


def fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def append_run(row: dict) -> None:
    """One row per run in results/runs.csv — the Part 4 deliverable.

    Appended, never rewritten: the sweep's value is the comparison across rows, and a file that
    gets overwritten by the next run is a file with one row in it.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    exists = RUNS_CSV.exists()
    with RUNS_CSV.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="MLX (4-bit) student to adapt")
    ap.add_argument("--tag", default="train", help="dataset tag: reads data/sft/<tag>.fit.jsonl")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank (sweep: 8, 16, 32)")
    ap.add_argument("--alpha", type=float, default=None,
                    help="LoRA alpha; default 2x rank, held fixed relative to rank by convention")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=-1,
                    help="adapt the last N blocks; -1 for all of them")
    ap.add_argument("--target", choices=sorted(TARGETS), default="attn",
                    help="which projections LoRA adapts (sweep: attn vs attn+mlp)")
    ap.add_argument("--lr", type=float, default=1e-4, help="sweep: 5e-5, 1e-4, 2e-4")
    ap.add_argument("--epochs", type=int, default=2, help="sweep: 1, 2, 3")
    ap.add_argument("--grad-accum", type=int, default=8,
                    help="micro-batches per optimizer step; physical batch is always 1")
    ap.add_argument("--max-seq", type=int, default=6144,
                    help="episodes longer than this are dropped, never truncated")
    ap.add_argument("--warmup", type=int, default=5, help="optimizer steps of linear warmup")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute activations instead of storing them — numerically identical, "
                         "and the difference between a 7-minute epoch and a swap-thrashing one")
    ap.add_argument("--throttle", type=float, default=0.0, metavar="FRAC",
                    help="sleep FRAC x the last step's duration between steps. This machine "
                         "heat-soaks ~8 min into unbroken Metal load; the 1.5x this costs on "
                         "paper buys back a 20x it prevents. Try 0.5.")
    ap.add_argument("--stop-after", type=int, default=0, metavar="STEPS",
                    help="stop cleanly after N optimizer steps, saving the adapter. Bounds how "
                         "long the machine is asked to work; stack with --throttle, never trade.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", action="store_true",
                    help="print the masked sequence for one real multi-turn example and exit")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--note", default="", help="free text recorded in results/runs.csv")
    args = ap.parse_args()

    alpha = args.alpha if args.alpha is not None else 2.0 * args.rank
    mx.random.seed(args.seed)

    print(f"student   {args.model}")
    model, tok = load_mlx(args.model)

    # The tool schemas the training prompt advertises. `exclude_held_out=True` matches what
    # build_sft_dataset put in the messages — a trainer that rendered the full registry would
    # advertise tools no kept episode ever calls, and the student would learn they are never used.
    schemas = tool_schemas(exclude_held_out=True)

    fit_recs = read_records(SFT / f"{args.tag}.fit.jsonl")
    val_recs = read_records(SFT / f"{args.tag}.val.jsonl")
    print(f"dataset   {len(fit_recs)} fit / {len(val_recs)} val  ({args.tag}), "
          f"{len(schemas)} tools in the prompt")

    fit, rep = render_split(fit_recs, tok, schemas, max_seq=args.max_seq)
    val, vrep = render_split(val_recs, tok, schemas, max_seq=args.max_seq)

    if args.preview:
        longest = max(fit, key=lambda e: e.n_steps)
        r = render(next(x for x in fit_recs if x["task_id"] == longest.task_id)["messages"],
                   tok=tok, tools=schemas, for_training=True)
        print(f"\n─── masked sequence, {longest.task_id} ({longest.family}, "
              f"{longest.n_steps} steps) ─── «trained» / not scored\n")
        print(masked_preview(r, tok))
        return

    # Rule 3 and rule 4 are training bugs, not statistics. Refuse rather than report.
    if rep.unaligned or rep.untrained_terminator:
        raise SystemExit(
            f"refusing to train: {len(rep.unaligned)} unaligned assistant span(s) "
            f"{rep.unaligned[:3]}, {len(rep.untrained_terminator)} untrained terminator(s) "
            f"{rep.untrained_terminator[:3]}. Both are invisible in the loss curve — inspect with "
            f"--preview before changing anything else.")
    if not fit:
        raise SystemExit("nothing to train on")

    print(f"rendered  {rep.n} episodes, {rep.tokens} tokens, "
          f"{100 * rep.trained_fraction:.1f}% trained"
          + (f", {rep.dropped_long} dropped over --max-seq {args.max_seq}"
             if rep.dropped_long else "")
          + f"  (val {vrep.tokens} tokens, {100 * vrep.trained_fraction:.1f}% trained)")
    if not 0.05 < rep.trained_fraction < 0.45:
        print(f"  ! trained fraction {100 * rep.trained_fraction:.1f}% is far from the ~20% a "
              f"5-step episode should give — the mask may be masking the wrong thing")

    model.freeze()
    linear_to_lora_layers(
        model,
        len(model.layers) if args.layers < 0 else args.layers,
        {"rank": args.rank, "scale": alpha / args.rank, "dropout": args.dropout,
         "keys": TARGETS[args.target]},
    )
    if args.grad_checkpointing:
        for layer in model.layers:
            grad_checkpoint(layer)
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    total = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"lora      r={args.rank} alpha={alpha:g} {args.target} "
          f"layers={'all' if args.layers < 0 else args.layers} — "
          f"{trainable / 1e6:.2f}M trainable of {total / 1e6:.0f}M ({100 * trainable / total:.3f}%)")

    steps_per_epoch = math.ceil(len(fit) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.stop_after:
        total_steps = min(total_steps, args.stop_after)
    opt = optim.AdamW(learning_rate=args.lr)
    loss_and_grad = nn.value_and_grad(model, loss_and_tokens)

    print(f"schedule  {args.epochs} epoch(s), {steps_per_epoch} steps/epoch, "
          f"effective batch {args.grad_accum} x 1, lr {args.lr:g}"
          + (f", stopping after {args.stop_after}" if args.stop_after else "")
          + (f", throttle {args.throttle:g}" if args.throttle else ""))
    # The untrained student's val loss, measured once and reused: it is the only thing that makes
    # the trained number mean anything, and evaluating twice would just spend a forward pass.
    base_val = evaluate(model, val)
    print(f"val loss  {base_val:.4f}  (base, before any training)\n", flush=True)

    history: list[dict] = []
    step = 0
    started = time.time()
    stop = False

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(fit)))
        mx.random.seed(args.seed + epoch)
        # A fixed shuffle per epoch: reproducible from --seed, and different across epochs so the
        # accumulation groups are not the same 8 episodes every time.
        order = [order[int(i)] for i in mx.random.permutation(len(order)).tolist()]
        run_loss, run_tok = 0.0, 0.0

        for start in range(0, len(order), args.grad_accum):
            t0 = time.time()
            group = [fit[i] for i in order[start:start + args.grad_accum]]
            grads, gloss, gtok = None, 0.0, 0.0

            for ex in group:
                (loss, ntok), g = loss_and_grad(model, ex)
                mx.eval(loss, ntok)
                gloss += float(loss)
                gtok += float(ntok)
                grads = g if grads is None else _tree_add(grads, g)
                # Force the running sum now. MLX is lazy and `mx.eval(loss, ntok)` above only
                # forces the forward pass, so without this the backward graphs of all
                # --grad-accum micro-batches stay live until opt.update and peak memory scales
                # with the accumulation depth rather than staying flat. Numerically identical:
                # this evaluates a sum that was going to be evaluated anyway, just later.
                mx.eval(grads)

            if gtok <= 0:
                continue
            # Average over the tokens in the whole effective batch, matching the summed loss.
            grads = _tree_scale(grads, 1.0 / gtok)
            step += 1
            if args.warmup and step <= args.warmup:
                opt.learning_rate = args.lr * step / args.warmup
            else:
                opt.learning_rate = args.lr
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)

            run_loss += gloss
            run_tok += gtok
            dt = time.time() - t0
            eta = (total_steps - step) * (time.time() - started) / max(step, 1)
            print(f"  ep{epoch} step {step}/{total_steps}  loss {gloss / gtok:.4f}  "
                  f"{len(group)} eps / {int(gtok)} trained tok  {dt:.1f}s  "
                  f"peak {peak_gb():.1f}GB  ETA {fmt_eta(eta)}", flush=True)

            if args.throttle > 0:
                time.sleep(dt * args.throttle)
            if args.stop_after and step >= args.stop_after:
                stop = True
                break

        vloss = evaluate(model, val)
        tloss = run_loss / max(run_tok, 1.0)
        history.append({"epoch": epoch, "step": step, "train_loss": round(tloss, 4),
                        "val_loss": round(vloss, 4)})
        print(f"  ── epoch {epoch}: train {tloss:.4f}  val {vloss:.4f}"
              f"  ({fmt_eta(time.time() - started)} elapsed)\n", flush=True)
        if stop:
            print(f"  stopped after {step} steps as asked (--stop-after)\n")
            break

    wall = time.time() - started
    adapter_dir = args.adapter_dir or (
        ADAPTERS / f"{args.tag}_r{args.rank}_{args.target}_lr{args.lr:g}_e{args.epochs}")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(adapter_dir / "adapters.safetensors"),
                        dict(tree_flatten(model.trainable_parameters())))
    (adapter_dir / "adapter_config.json").write_text(json.dumps({
        "model": args.model, "tag": args.tag, "rank": args.rank, "alpha": alpha,
        "dropout": args.dropout, "target": args.target, "keys": TARGETS[args.target],
        "layers": args.layers, "lr": args.lr, "epochs": args.epochs,
        "grad_accum": args.grad_accum, "seed": args.seed, "history": history,
    }, indent=2) + "\n")

    final = history[-1] if history else {"train_loss": float("nan"), "val_loss": float("nan")}
    append_run({
        "run": adapter_dir.name,
        "model": args.model,
        "tag": args.tag,
        "examples": len(fit),
        "val_examples": len(val),
        "rank": args.rank,
        "alpha": alpha,
        "target": args.target,
        "layers": args.layers,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "steps": step,
        "trained_fraction": round(rep.trained_fraction, 4),
        "base_val_loss": round(base_val, 4),
        "train_loss": final["train_loss"],
        "val_loss": final["val_loss"],
        # Left empty on purpose: task success comes from `make eval` against the real environment,
        # and the spec is explicit that val loss is a bad proxy for it. A number invented here
        # would be the one people quote.
        "subset_success": "",
        "wall_clock_s": round(wall, 1),
        "peak_gb": round(peak_gb(), 2),
        "throttle": args.throttle,
        "note": args.note,
    })

    print(f"adapter   {adapter_dir}")
    print(f"run       {RUNS_CSV}")
    print(f"           base val {base_val:.4f} → {final['val_loss']:.4f} in {step} steps, "
          f"{fmt_eta(wall)}, peak {peak_gb():.1f}GB")
    print("           task success is NOT in this file — run `make eval` for the metric that counts")


def _tree_add(a, b):
    return tree_map(lambda x, y: x + y, a, b)


def _tree_scale(a, s: float):
    return tree_map(lambda x: x * s, a)


if __name__ == "__main__":
    main()

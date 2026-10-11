"""Part 4 — the same LoRA SFT on CUDA, with PyTorch + transformers + peft.

`train_sft_mlx.py` is the reference and this file mirrors it rather than re-deciding anything: the
mask is `distill.prompt.render`'s, the loss is summed over trained tokens and averaged across the
whole effective batch, physical batch is 1, episodes over `--max-seq` are dropped and never
truncated, and the same two template defects are refused before a gradient is computed. What is
different is the stack, and three places where the stacks disagree by default — each one pinned
here to what the MLX runs actually did, because a CUDA row that differs on them is not a second
measurement of the same configuration:

  1. **The chat template comes from the MLX twin, not the HF repo.** `Qwen/Qwen2.5-1.5B-Instruct`
     ships a corrected template; `mlx-community/Qwen2.5-1.5B-Instruct-4bit` ships the older one
     (`{{"name": ...}}`, doubled braces, in the tool preamble). Vocabularies are identical, the
     rendered ids are not — every one of the 400 train/train_canon episodes differs. The MLX
     adapters were trained on the old text and `distill/local.py` evaluates on it, so the tokenizer
     is loaded from the twin. With it, ids and mask match the MLX render on all 400.

  2. **Adam without bias correction.** `mlx.optimizers.AdamW` defaults to `bias_correction=False`;
     `torch.optim.AdamW` always corrects. Over a 40-step run the uncorrected update is ~3–6x the
     corrected one at the same `lr`, so `--adam mlx` (the default) is MLX's update rule written out
     in torch, and `--adam torch` is the stock optimizer for the run that asks what a standard
     setup would have done. Same weight decay (0.01) and the same decay-then-step order either way.

  3. **The base is bf16, not 4-bit.** bitsandbytes is not needed at 1.5–3B on a 16 GB card, and a
     bf16 base is the cleaner reference. The adapter is exported in MLX's layout as well, so
     `make eval-dev STUDENT_MODEL=adapters/<run>` scores it on this project's 4-bit twin — which is
     a bf16-trained adapter on a 4-bit base, the reverse of QLoRA, and gets its own row.

Not bitwise-reproducible against MLX: LoRA init and the epoch shuffle come from different RNGs.

**Memory.** Logits are computed only at trained positions. The loss at a masked position is
multiplied by zero anyway, so this is the same number — and at 6k tokens x 152k vocab the fp32
logits of a whole episode are ~3.7 GB before their gradient, which is most of a laptop card.

The output is one directory, `adapters/cuda_<run>/`, that carries everything back:
`adapters.safetensors` + `adapter_config.json` in MLX's layout (what `distill/local.py` reads),
`peft/` for vLLM in Part 8, `run.json` (this run's `results/runs.csv` row) and `log.txt`.
"""

import argparse
import csv
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from distill.prompt import Rendered, masked_preview, render
from xworld_env.tools import tool_schemas

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "data" / "sft"
RESULTS = ROOT / "results"
ADAPTERS = ROOT / "adapters"
RUNS_CSV = RESULTS / "runs.csv"

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# HF base → the MLX conversion this project evaluates on. The twin supplies the chat template
# (decision 1) and is the base the exported adapter names, so local.py loads the right model.
MLX_TWIN = {
    "Qwen/Qwen2.5-1.5B-Instruct": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "Qwen/Qwen2.5-3B-Instruct": "mlx-community/Qwen2.5-3B-Instruct-4bit",
}

# Same names as train_sft_mlx.TARGETS; peft matches the last component, MLX the dotted suffix.
TARGETS = {
    "attn": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
    "attn+mlp": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
}


@dataclass
class Example:
    task_id: str
    family: str
    ids: list[int]
    mask: list[int]
    n_steps: int


@dataclass
class RenderReport:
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
        raise SystemExit(f"{path}: not found — data/sft/ is gitignored, copy it from the Mac")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def render_split(records, tok, schemas, *, max_seq: int) -> tuple[list[Example], RenderReport]:
    """train_sft_mlx.render_split, minus mlx. Long episodes are dropped, never truncated."""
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
        if not set(r.mask) <= {0, 1}:
            raise SystemExit(f"{rec['task_id']}: mask is not 0/1 — the trained-position loss "
                             f"below assumes it is")
        rep.tokens += len(r.ids)
        rep.trained_tokens += r.trained_tokens
        out.append(Example(task_id=rec["task_id"], family=rec["family"], ids=r.ids,
                           mask=r.mask, n_steps=rec.get("n_steps", 0)))
    return out, rep


def loss_and_tokens(model, ex: Example, device) -> tuple[torch.Tensor, int]:
    """Masked next-token cross entropy, summed, and the token count — train_sft_mlx's contract.

    Position t-1 predicts token t, so the weight on position t-1 is `mask[t]`. Only those
    positions go through the LM head; see the module docstring for why that is the same loss.
    """
    base = model.get_base_model()
    ids = torch.tensor(ex.ids, device=device)
    pos = torch.tensor(ex.mask[1:], device=device).nonzero().squeeze(-1)
    hidden = base.model(input_ids=ids[None, :-1], use_cache=False).last_hidden_state[0]
    logits = base.lm_head(hidden[pos]).float()
    return F.cross_entropy(logits, ids[1:][pos], reduction="sum"), int(pos.numel())


@torch.no_grad()
def evaluate(model, examples: list[Example], device) -> float:
    if not examples:
        return float("nan")
    total, ntok = 0.0, 0
    for ex in examples:
        loss, n = loss_and_tokens(model, ex, device)
        total += float(loss)
        ntok += n
    return total / max(ntok, 1)


class MLXAdamW(torch.optim.Optimizer):
    """`mlx.optimizers.AdamW` at its defaults, step for step: decay first, no bias correction."""

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                p.mul_(1 - g["lr"] * g["weight_decay"])
                st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.addcdiv_(st["m"], st["v"].sqrt().add_(g["eps"]), value=-g["lr"])


def mlx_state_dict(model) -> dict[str, torch.Tensor]:
    """peft's LoRA weights in the layout `distill/local.py` loads.

    peft stores `lora_A.weight` as (r, in) and `lora_B.weight` as (out, r) and applies them as
    Linear layers; MLX stores `lora_a` as (in, r) and `lora_b` as (r, out) and matmuls. Same
    scale (alpha / r) on both sides, so the conversion is a rename and a transpose.
    """
    out = {}
    for key, w in get_peft_model_state_dict(model).items():
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", key)
        if not m:
            raise SystemExit(f"unexpected peft key {key!r}; refusing to export a partial adapter")
        out[f"{m[1]}.lora_{m[2].lower()}"] = w.detach().float().T.contiguous().cpu()
    return out


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def peak_gb(device: str) -> float:
    return torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan")


def fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def append_run(row: dict) -> None:
    """Same columns as train_sft_mlx.append_run, so both stacks share one results/runs.csv."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    exists = RUNS_CSV.exists()
    with RUNS_CSV.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


class Tee:
    """stdout to the terminal and to the run's log.txt, so the directory carries its own log."""

    def __init__(self, path: Path):
        self.fh = path.open("a")
        self.term = sys.stdout

    def write(self, s):
        self.term.write(s)
        self.fh.write(s)

    def flush(self):
        self.term.flush()
        self.fh.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MLX_TWIN),
                    help="HF (bf16) student to adapt")
    ap.add_argument("--tag", default="train", help="dataset tag: reads data/sft/<tag>.fit.jsonl")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default 2x rank")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=8,
                    help="adapt the last N blocks; -1 for all. 8 is what the MLX runs used")
    ap.add_argument("--target", choices=sorted(TARGETS), default="attn")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=6144)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--adam", choices=["mlx", "torch"], default="mlx",
                    help="mlx: no bias correction, as the MLX runs trained (decision 2)")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="numerically identical; needed on 8 GB cards (a laptop 4060) at 6k "
                         "tokens, optional on 16 GB")
    ap.add_argument("--throttle", type=float, default=0.0, metavar="FRAC",
                    help="sleep FRAC x the last step between steps; laptops heat-soak too")
    ap.add_argument("--stop-after", type=int, default=0, metavar="STEPS")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto: cuda, else mps, else cpu")
    ap.add_argument("--preview", action="store_true",
                    help="print the masked sequence for one real multi-turn example and exit")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    alpha = args.alpha if args.alpha is not None else 2.0 * args.rank
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    size = "" if args.model == DEFAULT_MODEL else "_" + args.model.split("-")[1].lower()
    adam = "" if args.adam == "mlx" else "_torchadam"
    adapter_dir = args.adapter_dir or (
        ADAPTERS / f"cuda{size}_{args.tag}_r{args.rank}_{args.target}_lr{args.lr:g}_e{args.epochs}{adam}")
    if not args.preview:
        if (adapter_dir / "run.json").exists():
            raise SystemExit(f"{adapter_dir} already holds a finished run; pass --adapter-dir")
        adapter_dir.mkdir(parents=True, exist_ok=True)
        sys.stdout = Tee(adapter_dir / "log.txt")

    twin = MLX_TWIN[args.model]
    gpu = torch.cuda.get_device_name() if device == "cuda" else device
    print(f"student   {args.model} (bf16, {gpu}), template from {twin}")
    tok = AutoTokenizer.from_pretrained(twin)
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

    if rep.unaligned or rep.untrained_terminator:
        raise SystemExit(
            f"refusing to train: {len(rep.unaligned)} unaligned assistant span(s) "
            f"{rep.unaligned[:3]}, {len(rep.untrained_terminator)} untrained terminator(s) "
            f"{rep.untrained_terminator[:3]}. Inspect with --preview.")
    if not fit:
        raise SystemExit("nothing to train on")
    print(f"rendered  {rep.n} episodes, {rep.tokens} tokens, "
          f"{100 * rep.trained_fraction:.1f}% trained"
          + (f", {rep.dropped_long} dropped over --max-seq {args.max_seq}"
             if rep.dropped_long else "")
          + f"  (val {vrep.tokens} tokens, {100 * vrep.trained_fraction:.1f}% trained)")

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device)
    n_layers = model.config.num_hidden_layers
    first = 0 if args.layers < 0 else n_layers - args.layers
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=alpha, lora_dropout=args.dropout, bias="none",
        target_modules=[k.split(".")[-1] for k in TARGETS[args.target]],
        layers_to_transform=list(range(first, n_layers)), task_type="CAUSAL_LM"))
    if args.grad_checkpointing:
        # Non-reentrant, and deliberately without peft's enable_input_require_grads(): that hook
        # makes the embeddings require grad, which drags backward through the frozen blocks below
        # the first LoRA layer. Non-reentrant checkpointing reaches the LoRA weights without it.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    total = sum(p.numel() for p in model.parameters())
    print(f"lora      r={args.rank} alpha={alpha:g} {args.target} layers {first}–{n_layers - 1} "
          f"— {trainable / 1e6:.2f}M trainable of {total / 1e6:.0f}M, "
          f"adapter dtype {params[0].dtype}")

    steps_per_epoch = math.ceil(len(fit) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.stop_after:
        total_steps = min(total_steps, args.stop_after)
    opt = (MLXAdamW(params, lr=args.lr) if args.adam == "mlx"
           else torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01))
    print(f"schedule  {args.epochs} epoch(s), {steps_per_epoch} steps/epoch, effective batch "
          f"{args.grad_accum} x 1, lr {args.lr:g}, adam={args.adam}"
          + (f", stopping after {args.stop_after}" if args.stop_after else "")
          + (f", throttle {args.throttle:g}" if args.throttle else ""))

    model.eval()
    base_val = evaluate(model, val, device)
    print(f"val loss  {base_val:.4f}  (base, before any training)\n", flush=True)

    history: list[dict] = []
    step = 0
    started = time.time()
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        gen = torch.Generator().manual_seed(args.seed + epoch)
        order = torch.randperm(len(fit), generator=gen).tolist()
        run_loss, run_tok = 0.0, 0

        for start in range(0, len(order), args.grad_accum):
            t0 = time.time()
            group = [fit[i] for i in order[start:start + args.grad_accum]]
            gloss, gtok = 0.0, 0
            for ex in group:
                loss, n = loss_and_tokens(model, ex, device)
                loss.backward()
                gloss += float(loss)
                gtok += n
            if gtok <= 0:
                opt.zero_grad(set_to_none=True)
                continue
            for p in params:
                if p.grad is not None:
                    p.grad.div_(gtok)
            step += 1
            lr = args.lr * step / args.warmup if args.warmup and step <= args.warmup else args.lr
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)

            run_loss += gloss
            run_tok += gtok
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            eta = (total_steps - step) * (time.time() - started) / max(step, 1)
            print(f"  ep{epoch} step {step}/{total_steps}  loss {gloss / gtok:.4f}  "
                  f"{len(group)} eps / {gtok} trained tok  {dt:.1f}s  "
                  f"peak {peak_gb(device):.1f}GB  ETA {fmt_eta(eta)}", flush=True)
            if args.throttle > 0:
                time.sleep(dt * args.throttle)
            if args.stop_after and step >= args.stop_after:
                stop = True
                break

        model.eval()
        vloss = evaluate(model, val, device)
        tloss = run_loss / max(run_tok, 1)
        history.append({"epoch": epoch, "step": step, "train_loss": round(tloss, 4),
                        "val_loss": round(vloss, 4)})
        print(f"  ── epoch {epoch}: train {tloss:.4f}  val {vloss:.4f}"
              f"  ({fmt_eta(time.time() - started)} elapsed)\n", flush=True)
        if stop:
            print(f"  stopped after {step} steps as asked (--stop-after)\n")
            break

    wall = time.time() - started
    model.save_pretrained(adapter_dir / "peft")
    save_file(mlx_state_dict(model), str(adapter_dir / "adapters.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(json.dumps({
        "model": twin, "trained_on": args.model, "backend": f"cuda-bf16 ({gpu})",
        "adam": args.adam, "tag": args.tag, "rank": args.rank, "alpha": alpha,
        "dropout": args.dropout, "target": args.target, "keys": TARGETS[args.target],
        "layers": args.layers, "lr": args.lr, "epochs": args.epochs,
        "grad_accum": args.grad_accum, "seed": args.seed, "history": history,
    }, indent=2) + "\n")

    final = history[-1] if history else {"train_loss": float("nan"), "val_loss": float("nan")}
    row = {
        "run": adapter_dir.name, "model": args.model, "tag": args.tag, "examples": len(fit),
        "val_examples": len(val), "rank": args.rank, "alpha": alpha, "target": args.target,
        "layers": args.layers, "lr": args.lr, "epochs": args.epochs,
        "grad_accum": args.grad_accum, "steps": step,
        "trained_fraction": round(rep.trained_fraction, 4), "base_val_loss": round(base_val, 4),
        "train_loss": final["train_loss"], "val_loss": final["val_loss"], "subset_success": "",
        "wall_clock_s": round(wall, 1), "peak_gb": round(peak_gb(device), 2),
        "throttle": args.throttle,
        "note": "; ".join(x for x in (f"cuda bf16 on {gpu}, adam={args.adam}", args.note) if x),
    }
    (adapter_dir / "run.json").write_text(json.dumps(row, indent=2) + "\n")
    append_run(row)

    print(f"adapter   {adapter_dir}")
    print(f"           base val {base_val:.4f} → {final['val_loss']:.4f} in {step} steps, "
          f"{fmt_eta(wall)}, peak {peak_gb(device):.1f}GB")
    print(f"           send back the whole {adapter_dir.name}/ directory")


if __name__ == "__main__":
    main()

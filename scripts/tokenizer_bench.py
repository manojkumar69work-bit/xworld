"""Part 3 measurement 3: what this environment's tool-call syntax costs, per candidate tokenizer.

Run: `python -m scripts.tokenizer_bench`. Local, free, no API calls, no GPU. Downloads tokenizer
files only (a few MB each) — never model weights.

Why this is a whole script rather than the spec's two lines. The spec gives the shape:

    tokens_per_call  = len(tok.encode(json.dumps(call)))
    schema_overhead  = len(tok.encode(json.dumps(TOOLS)))

Both are measured here, and both are *lower bounds on the wrong thing*. What the model is actually
billed for is the model's own chat template rendering those schemas — Jinja wrapping, role headers,
tool-call delimiters — and that runs 2,200-2,900 tokens for 19 tools depending on the family. Every
step of every episode pays it again. So each number is reported twice, `raw_json` beside
`chat_template`, because quoting the raw figure in the leaderboard would understate the binding
constraint on a 16 GB machine by roughly a third.

Four things this measures that the two-liner cannot:

  1. **Tool results, not just calls.** A call is ~20 tokens; `get_deploy_history` returning 20 rows
     is hundreds. Tool results dominate episode length, and they are the first thing
     `context_overflow_policy` throws away — so their size is what decides whether the policy ever
     fires.
  2. **Whole episodes against the real window.** Measured by replaying each task's canonical
     solution through the actual World and rendering the result, so the distribution is the one the
     student will see rather than a guess about it. Reported as the count over 4096 / 8192 / 16384,
     which is the number that picks the sequence-length budget.
  3. **The calibration `agent.py` asks for.** `_CHARS_PER_TOKEN = 3.5` carries the comment "Part 3
     measures real tokenizer efficiency per candidate model and hands the real counter in". This is
     that measurement: `chars_per_token` per candidate, plus the signed error `estimate_tokens`
     makes on real episodes. An estimator that runs optimistic is the dangerous direction — it lets
     an episode sail past the real window while the policy believes there is room.
  4. **prompt.py's terminators, verified rather than assumed.** `TOOL_CALL_END` and `EOS` there are
     marked "verify against the chosen base model's template". A mismatch is the failure mode that
     module exists to prevent, and it is silent: training text that ends on a terminator the model
     does not emit produces a good loss curve and a model that never stops.

**What the episode numbers are not.** Every episode here is a *canonical* solution replayed
straight through: no malformed calls, no refused writes retried, no error-recovery overlay firing,
and exactly as many steps as the task needs rather than the ten the loop allows. So the episode
distribution is a **floor** on what a real rollout costs, not a ceiling, and the `episodes_over_*`
counts are the optimistic end. Read them as "even doing everything right, this many episodes clear
4096". The matching ceiling has to come from real trajectories — which is why spec Part 3 asks for
`context_overflow_policy` to be verified on 50 *collected* episodes and not on these.

Like `build_world.py`, this fails rather than reporting a bad number: a candidate whose tokenizer
will not load, or whose template will not render a tool call, is recorded as unavailable with the
reason, and the script raises if fewer than two candidates survive — two is what Part 3 carries
into SFT, so one usable candidate is not a bake-off.
"""

from __future__ import annotations

import argparse
import json
import statistics
import warnings
from pathlib import Path

from distill.agent import _CHARS_PER_TOKEN, estimate_tokens
from distill.prompt import EOS, TEMPLATE, TOOL_CALL_END, WIRE, terminators, to_messages
from xworld_env import tasks as T
from xworld_env.tools import TOOLS, tool_schemas
from xworld_env.world import World

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Candidates in the spec's 1.5-8B band, probed for availability on 2026-08-19 rather than taken on
# faith — the spec is explicit that a model name is "a starting point to check, not a fact".
# Chosen to span tokenizer families, because vocabulary size is the axis this bench exists to test:
# 32k (Mistral) through 151k (Qwen). All four load without an HF token.
#
# Verified and deliberately not in this list:
#   meta-llama/Llama-3.2-3B-Instruct  gated repo; `unsloth/` mirror below carries the same
#                                     tokenizer and needs no licence click, so an unattended run
#                                     works. Swap it back in with --models if you have the token.
#   HuggingFaceTB/SmolLM3-3B          loads and renders fine (128k vocab, <|im_end|>). A reasonable
#                                     fifth; left out because Part 3 says four candidates and the
#                                     bake-off is not where the time should go.
#   microsoft/Phi-4-mini-instruct     UNUSABLE, and worth knowing why: its chat template reads
#                                     `.content` off every message, so an assistant turn carrying
#                                     `tool_calls` and no content raises UndefinedError. It cannot
#                                     render an agent trajectory at all without a patched template.
CANDIDATES = [
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "unsloth/Llama-3.2-3B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
]

# The windows a 4-bit student on 16 GB actually has to fit inside (spec Part 3, memory budget).
WINDOWS = (4096, 8192, 16384)


def _pct(values: list[int], q: float) -> int:
    """Nearest-rank percentile. Small samples make numpy's interpolation misleading here — an
    interpolated p95 reports a token count no episode ever had."""
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


def _spread(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": round(statistics.fmean(values), 1),
            "p50": _pct(values, 0.50), "p95": _pct(values, 0.95), "max": max(values)}


# ── replaying the canonical solutions, once, for every candidate to share ──────────────────────
def episodes(n: int, task_seed: int, world_seed: int, split: str) -> list[dict]:
    """Replay each task's canonical solution through the real World and keep the message list.

    Replayed rather than synthesised because tool-result size is the thing being measured, and the
    only honest source for it is the tools themselves. `list_alerts` truncating at 20 rows and
    `get_runbook` returning full policy text are exactly the facts a hand-written fixture would
    get wrong.

    Two shapes come back per episode, and the difference between them is the point:
      `wire`     — what `models.py` POSTs and what `estimate_tokens` sees: `arguments` is a JSON
                   *string*, mirroring `agent.py::_assistant_message`.
      `template` — what `apply_chat_template` wants: `arguments` as a dict. Passing the wire shape
                   renders the JSON string quoted inside the template, inflating every count.
    Same conversation, two encodings; keeping both is what makes the estimator comparison valid.

    Both come from `prompt.to_messages`, not from a loop in here. This script used to serialize
    trajectories itself, which made it the second implementation of a thing `prompt.build()` also
    needs — and two serializers means the episode lengths measured below describe a sequence the
    trainer never sees, with nothing failing to say so.

    Uses the train split by default. The 300-task test set is frozen and is not read here — token
    counting would not tune anything against it, but "looked at it twice, max" is easier to keep
    when nothing casually opens it.
    """
    items = T.generate(seed=task_seed, n=n, split=split, world_seed=world_seed)
    world = World(seed=world_seed)
    out = []
    for task in items:
        world.reset()
        steps, calls, results = [], [], []
        for call in task.solution:
            args = call.get("arguments", {})
            result = world.step({"name": call["name"], "arguments": args})
            steps.append({"call": {"name": call["name"], "arguments": args}, "result": result})
            # Sorted keys so the per-call token count is a property of the call and not of the
            # order the generator happened to build its argument dict in.
            calls.append(json.dumps({"name": call["name"], "arguments": args}, sort_keys=True))
            results.append(json.dumps(result))
        out.append({"task_id": task.task_id, "family": task.family, "steps": len(task.solution),
                    "wire": to_messages(task, steps, encoding=WIRE),
                    "template": to_messages(task, steps, encoding=TEMPLATE),
                    "calls": calls, "results": results})
    world.close()
    return out


# ── one candidate ─────────────────────────────────────────────────────────────────────────────
def measure(repo: str, eps: list[dict], schemas: list[dict]) -> dict:
    from transformers import AutoTokenizer

    row: dict = {"model": repo}
    try:
        tok = AutoTokenizer.from_pretrained(repo)
    except Exception as e:  # noqa: BLE001 — any load failure is the same outcome: unusable
        return {**row, "available": False,
                "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}

    def n_tokens(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    def render(messages, **kw) -> str:
        return tok.apply_chat_template(messages, tokenize=False, **kw)

    # Does the template survive a tool-calling trajectory at all? Phi-4-mini does not.
    try:
        probe = render(eps[0]["template"], tools=schemas)
    except Exception as e:  # noqa: BLE001
        return {**row, "available": False, "vocab_size": len(tok),
                "error": f"chat template cannot render a tool call — "
                         f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}

    row.update(available=True, tokenizer_class=type(tok).__name__, vocab_size=len(tok),
               model_max_length=min(getattr(tok, "model_max_length", 0) or 0, 10**7))

    # Schema overhead, both ways. The spec's formula, then what the template really costs: the
    # same 19 schemas rendered by the model's own Jinja, isolated by rendering the opening two
    # messages with and without `tools`.
    opening = eps[0]["template"][:2]
    row["schema_overhead"] = {
        "raw_json": n_tokens(json.dumps(schemas)),
        "chat_template": n_tokens(render(opening, tools=schemas)) - n_tokens(render(opening)),
        "tools": len(schemas),
    }

    row["tokens_per_call"] = _spread([n_tokens(c) for ep in eps for c in ep["calls"]])
    row["tokens_per_tool_result"] = _spread([n_tokens(r) for ep in eps for r in ep["results"]])

    # Whole episodes, and how many clear each window. `add_generation_prompt` is off: these are
    # complete episodes, not prompts awaiting a reply.
    totals, bare_totals, err_bare, err_full = [], [], [], []
    by_depth: dict[int, list[int]] = {}
    for ep in eps:
        total = n_tokens(render(ep["template"], tools=schemas))
        bare = n_tokens(render(ep["template"]))
        est = estimate_tokens(ep["wire"])
        totals.append(total)
        bare_totals.append(bare)
        by_depth.setdefault(ep["steps"], []).append(total)
        err_bare.append(est - bare)
        err_full.append(est - total)
    row["episode_tokens"] = _spread(totals)
    row["episode_tokens_excluding_schemas"] = _spread(bare_totals)
    row["episode_tokens_by_step_depth"] = {
        str(d): _spread(v) for d, v in sorted(by_depth.items())}
    row["episodes_over_window"] = {str(w): sum(1 for t in totals if t > w) for w in WINDOWS}

    # The calibration agent.py asked for. Chars-per-token is measured on the rendered episodes,
    # not on prose: JSON is what this harness sends, and it tokenizes nothing like English.
    chars = sum(len(render(ep["template"], tools=schemas)) for ep in eps)
    row["chars_per_token"] = round(chars / max(1, sum(totals)), 3)
    # Two errors, not one, because they have different causes and different fixes.
    #
    # `vs_messages` grades the 3.5 constant on the job it was written for: counting the
    # conversation. It lands within a few percent, so the constant is fine.
    #
    # `vs_full_context` grades it against what the model is actually charged, and it is out by
    # roughly two thirds — because `estimate_tokens` is handed `self.messages` and never sees the
    # ~2,200-token tool schemas that ride along on every request. The constant is not the bug; the
    # missing schema term is. It is latent rather than live: no caller sets `context_limit` today
    # (only `tests/test_agent.py` does), so `context_overflow_policy` never runs. Whoever wires up
    # the window in Phase B has two correct options — add the schema overhead measured here to the
    # count, or subtract it from `context_limit` — and exactly one wrong one, which is to pass the
    # model's full window and trust this estimate.
    def _err(sample: list[int], reference: list[int]) -> dict:
        return {"mean_signed": round(statistics.fmean(sample), 1),
                "mean_pct": round(100 * statistics.fmean(sample) / statistics.fmean(reference), 1),
                # Optimistic is the unsafe direction: the estimator believes there is room, so the
                # policy holds its fire and the real window is blown mid-episode.
                "optimistic_episodes": sum(1 for e in sample if e < 0)}

    row["estimate_tokens_error"] = {
        "current_constant": _CHARS_PER_TOKEN,
        "episodes": len(err_full),
        "vs_messages": _err(err_bare, bare_totals),
        "vs_full_context": _err(err_full, totals),
    }

    # prompt.py's terminators against this template's reality. Discovered by `prompt.terminators`
    # rather than compared here, so the strings `stop_sequences()` will hand a serving stack are
    # the same strings this table reports as present.
    t = terminators(tok, rendered=probe)
    row["terminators"] = {
        "eos_token": t["eos_token"],
        "prompt_py_eos": EOS,
        "eos_matches": t["eos_matches_default"],
        "prompt_py_tool_call_end": TOOL_CALL_END,
        "tool_call_end_in_template": t["default_tool_call_end_in_template"],
        # What a caller should actually stop on for this family — None when the template uses no
        # tool-call delimiter at all, which is Llama 3.2's answer and is not a failure.
        "discovered_tool_call_end": t["tool_call_end"],
    }
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=CANDIDATES,
                    help="HF repo ids; tokenizer files only, weights are never fetched")
    ap.add_argument("--n", type=int, default=200,
                    help="tasks to replay (0 = the whole split)")
    ap.add_argument("--split", default="train", choices=T.SPLITS,
                    help="train by default; the test set stays frozen")
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--world-seed", type=int, default=T.DEFAULT_WORLD_SEED)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    schemas = tool_schemas()
    n = args.n or {"train": 600, "rl": 200, "test": 300}[args.split]
    eps = episodes(n, args.task_seed, args.world_seed, args.split)
    steps = sum(ep["steps"] for ep in eps)
    print(f"replayed {len(eps)} {args.split} episodes, {steps} tool calls, "
          f"{len(schemas)} tool schemas ({len(TOOLS)} in the registry)\n")

    rows = [measure(repo, eps, schemas) for repo in args.models]

    usable = [r for r in rows if r.get("available")]
    for r in rows:
        if not r["available"]:
            print(f"  UNAVAILABLE  {r['model']}: {r['error']}")
    assert len(usable) >= 2, (
        f"{len(usable)} usable candidate(s); Part 3 carries 2 into SFT, so this is not a bake-off. "
        f"Pass --models with ids that load.")

    header = (f"{'model':<38}{'vocab':>8}{'schema':>8}{'call':>7}{'result':>8}"
              f"{'ep p50':>8}{'ep p95':>8}{'>4k':>6}{'c/tok':>7}{'est msg':>9}{'est all':>9}")
    print(header)
    print("-" * len(header))
    for r in usable:
        print(f"{r['model']:<38}{r['vocab_size']:>8}"
              f"{r['schema_overhead']['chat_template']:>8}"
              f"{r['tokens_per_call']['mean']:>7.0f}"
              f"{r['tokens_per_tool_result']['mean']:>8.0f}"
              f"{r['episode_tokens']['p50']:>8}{r['episode_tokens']['p95']:>8}"
              f"{r['episodes_over_window']['4096']:>6}"
              f"{r['chars_per_token']:>7.2f}"
              f"{r['estimate_tokens_error']['vs_messages']['mean_pct']:>+9.1f}"
              f"{r['estimate_tokens_error']['vs_full_context']['mean_pct']:>+9.1f}")
    print("\nschema = tokens of tool schemas re-sent every step (chat_template, not raw JSON)")
    print("est msg = estimate_tokens() error vs the conversation alone — grades the 3.5 constant")
    print("est all = same estimate vs the real billed context; the gap is the tool schemas it\n         never sees. Negative is optimistic, and optimistic is the unsafe direction.")

    for r in usable:
        t = r["terminators"]
        if not t["eos_matches"] or not t["tool_call_end_in_template"]:
            print(f"\n  TERMINATOR MISMATCH  {r['model']}: template eos={t['eos_token']!r}, "
                  f"prompt.py EOS={t['prompt_py_eos']!r}, "
                  f"{t['prompt_py_tool_call_end']!r} in rendered call: "
                  f"{t['tool_call_end_in_template']}")
    print("\nprompt.py's TOOL_CALL_END/EOS hold only for the candidate that is finally chosen; the "
          "mismatches above are information, not failures.")

    payload = {"split": args.split, "episodes": len(eps), "tool_calls": steps,
               "task_seed": args.task_seed, "world_seed": args.world_seed,
               "tools_advertised": len(schemas), "windows": list(WINDOWS),
               "candidates": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tokenizer_bench.json").write_text(json.dumps(payload, indent=2) + "\n")

    # A flat CSV of the columns that become the package README's leaderboard. The remaining Part 3
    # measurements — zero-shot success, tool-call validity, RAM at 4-bit, tok/s — need weights and
    # land in results/base_models.csv from eval/run_eval.py; this is that table's tokenizer half.
    cols = ["model", "vocab_size", "tokenizer_class", "schema_overhead_chat_template",
            "schema_overhead_raw_json", "tokens_per_call_mean", "tokens_per_tool_result_mean",
            "episode_tokens_p50", "episode_tokens_p95", "episode_tokens_max",
            *(f"episodes_over_{w}" for w in WINDOWS),
            "chars_per_token", "estimate_error_pct_vs_messages",
            "estimate_error_pct_vs_full_context", "eos_matches_prompt_py"]
    lines = [",".join(cols)]
    for r in usable:
        lines.append(",".join(str(v) for v in [
            r["model"], r["vocab_size"], r["tokenizer_class"],
            r["schema_overhead"]["chat_template"], r["schema_overhead"]["raw_json"],
            round(r["tokens_per_call"]["mean"]), round(r["tokens_per_tool_result"]["mean"]),
            r["episode_tokens"]["p50"], r["episode_tokens"]["p95"], r["episode_tokens"]["max"],
            *(r["episodes_over_window"][str(w)] for w in WINDOWS),
            r["chars_per_token"],
            r["estimate_tokens_error"]["vs_messages"]["mean_pct"],
            r["estimate_tokens_error"]["vs_full_context"]["mean_pct"],
            r["terminators"]["eos_matches"]]))
    (args.out / "tokenizer_bench.csv").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {args.out / 'tokenizer_bench.json'} and {args.out / 'tokenizer_bench.csv'}")


if __name__ == "__main__":
    main()

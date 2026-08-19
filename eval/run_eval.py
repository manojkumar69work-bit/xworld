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
"""

from __future__ import annotations

import collections

from distill.trajectory import Trajectory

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
# tokenizer bench to these ids, or running these four locally under MLX. Recorded here so the gap
# is a known open decision and not a silent inconsistency in a published table.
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


def main() -> None:
    """The CLI. Lands with the run loop; the classification above is testable without it."""
    raise NotImplementedError


if __name__ == "__main__":
    main()

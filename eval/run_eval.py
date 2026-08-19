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


def main() -> None:
    """The CLI. Lands with the run loop; the classification above is testable without it."""
    raise NotImplementedError


if __name__ == "__main__":
    main()

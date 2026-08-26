"""THE template and THE loss mask. This file exists exactly once.

Imported by: the SFT trainer, the RL rollout worker, the local runner, the vLLM client.
A train/inference mismatch is the most common silent failure in fine-tuning — good metrics,
bad behaviour, no error message. Centralising it here is what makes that impossible.

Three rules:
  1. Use the base model's OWN chat template for tool roles. Inventing one throws away the
     tool-calling ability you paid for when you picked a tool-calling model.
  2. Mask system, user, and EVERY tool result. Training on tool results teaches the model to
     hallucinate database rows — catastrophic, and invisible in the loss curve.
  3. The terminator goes INSIDE the unmasked span. Mask off EOS and the model never learns to
     stop; it surfaces as step_cap and loop failures you'll blame on reasoning for a week.
"""

from __future__ import annotations

import json

# ── terminators ───────────────────────────────────────────────────────────────────────────────
# Stop on the model family's own tool-call terminator, never on a bare brace: stop="}" truncates
# any call with a nested argument object, and lands in your logs as malformed_call.
#
# These two are the DEFAULTS, correct for the ChatML/Hermes families (Qwen, SmolLM3) and wrong for
# Llama and Mistral — results/tokenizer_bench.csv measures exactly that in its
# `eos_matches_prompt_py` column. Nothing in this module reads them when a tokenizer is available:
# `terminators()` discovers the real ones from the template and falls back here only when it has
# no template to look at.
TOOL_CALL_END: str = "</tool_call>"   # verify against the chosen base model's template
EOS: str = "<|im_end|>"               # ditto

# Every tool-call terminator this project has seen in a released chat template, most specific
# first. Discovery is a substring probe against a rendered tool call rather than a lookup keyed on
# the repo id, because the id does not determine the template: `unsloth/` mirrors, quantised
# re-uploads and fine-tunes all carry someone else's tokenizer_config.json.
KNOWN_TOOL_CALL_ENDS: tuple[str, ...] = (
    "</tool_call>",        # Qwen 2.5/3, Hermes, SmolLM3
    "<|tool_call_end|>",   # GLM-4, some Yi builds
    "[/TOOL_CALLS]",       # Mistral v0.3+
    "</function_call>",
    "</tool_calls>",
)

# ── the system prompt: one copy, shared by teacher, student and RL rollouts ───────────────────
# Kept here for the reason the module exists. If the teacher were told "read the runbook first"
# and the student were not, the SFT comparison would be measuring two different instructions and
# every gap would be attributable to prompt wording.
#
# What it deliberately does NOT do: name the clauses, list the policy, or hint that refusing is
# sometimes correct. All of that is discoverable through `get_runbook`, and putting it here would
# convert a multi-step retrieval task into a single-step recall task — the benchmark would go up
# and mean nothing.
SYSTEM_PROMPT = """You are an on-call operations agent for a production service fleet.

Work by calling tools. Exactly one tool call per turn, and each call should follow from what the
previous result actually returned — do not guess ids, versions, names or timestamps that no tool
has shown you.

The runbooks in this environment are authoritative and are readable with get_runbook. Consult the
relevant one before any action that changes state; write tools enforce policy themselves and will
refuse with the clause that blocked them.

When you have the answer, call finish with it stated plainly. If the correct outcome is that no
action should be taken, that is an answer: call finish and say what blocked it. Call escalate only
if the task is beyond what you can work out with these tools."""


def build_messages(task, system: str = SYSTEM_PROMPT) -> list[dict]:
    """The opening message list for one episode: system + the task as the user turn.

    Separate from `build()` on purpose. This is the *provider* message list, which exists today
    and does not depend on any base model; `build()` renders a finished trajectory into training
    text plus a loss mask, which cannot be written honestly until Part 3 picks the base model
    whose chat template it must match.

    **The episode clock is stated, not discovered.** 35% of generated prompts are relative to
    `task.now` — "in the last 7 days", "right now", "at 02:00" — and no tool in the environment
    reports the time. The canonical solutions read `now` off the task, so withholding it from the
    model makes those tasks unanswerable by construction while still scoring them as failures. A
    model that is not told will substitute its training cutoff, query a window years away from the
    fleet, get an empty result that is indistinguishable from a real one, and either loop on it or
    answer zero. That is a fact about the harness, not the model.

    It goes in the system turn rather than the user turn so the user turn stays byte-identical to
    `task.prompt`: held-out *phrasing* is one of the four generalisation axes, and a constant
    prefix glued to every surface form would blunt it.
    """
    now = getattr(task, "now", None)
    if now:
        system = f"{system}\n\nThe current time is {now}."
    return [{"role": "system", "content": system},
            {"role": "user", "content": task.prompt if hasattr(task, "prompt") else str(task)}]


# ── trajectory → chat messages: the one serialization ─────────────────────────────────────────
# Two encodings, and the difference is not cosmetic:
#
#   WIRE     — `arguments` as a JSON *string*. What `models.py` POSTs, what `agent.py` puts in
#              history, and what `estimate_tokens` measures.
#   TEMPLATE — `arguments` as a dict. What `apply_chat_template` wants. Passing the wire shape to
#              a template renders the JSON string quoted inside it, inflating every token count
#              and — worse for this module — changing the training text.
WIRE = "wire"
TEMPLATE = "template"


def call_id(i: int) -> str:
    """A 9-character alphanumeric tool-call id.

    Not decorative: Mistral's chat template validates the format and raises on anything else, so
    a trajectory serialized with `f"call_{i}"` renders on three of the four Part 3 candidates and
    crashes on the fourth — after the first three have already reported.
    """
    return f"c{i:08d}"


def to_messages(task, steps, *, encoding: str = TEMPLATE, system: str = SYSTEM_PROMPT,
                include_last_result: bool = True) -> list[dict]:
    """`(task, [{"call": ..., "result": ...}, ...])` → a chat message list.

    THE serialization, and the reason it lives here rather than in the two callers that grew their
    own. `scripts/tokenizer_bench.py` measured episode length with one copy of this loop and
    `build()` would have trained on a second; the numbers in the Part 3 table would then describe
    a sequence that no training run ever saw, and nothing would have failed to say so.

    `steps` is the trajectory shape verbatim — `Trajectory.steps`, and also what `verify()`
    consumes — so a collected episode, a canonical solution replayed through the World and an
    authored exemplar all serialize through this one path.

    `include_last_result=False` drops the final tool result, which is what an RL rollout wants
    when it is about to sample the next turn: the result is already in the prompt it was given.
    """
    assert encoding in (WIRE, TEMPLATE), encoding
    msgs = build_messages(task, system)
    last = len(steps) - 1
    for i, step in enumerate(steps):
        call = step.get("call") or {}
        args = call.get("arguments") or {}
        cid = call_id(i)
        msgs.append({"role": "assistant", "content": None,
                     "tool_calls": [{"id": cid, "type": "function",
                                     "function": {"name": call.get("name"),
                                                  "arguments": (json.dumps(args)
                                                                if encoding == WIRE else args)}}]})
        if i == last and not include_last_result:
            break
        msgs.append({"role": "tool", "tool_call_id": cid, "name": call.get("name"),
                     "content": json.dumps(step.get("result"))})
    return msgs


def trajectory_messages(traj, task, **kw) -> list[dict]:
    """`to_messages` for a `Trajectory`, ignoring the wire history it already carries.

    A collected trajectory has `messages` on it — the provider message list as actually sent. That
    is the right record of what happened and the wrong thing to train on: it is one provider's
    encoding, it carries that provider's call ids, and for a malformed call it holds the repaired
    arguments `agent.py` wrote to keep the episode alive. Re-serializing from `steps` gives one
    canonical encoding for every teacher, which is what makes trajectories from three providers a
    single training set.
    """
    return to_messages(task, traj.steps, **kw)


# ── terminator discovery ──────────────────────────────────────────────────────────────────────
def terminators(tok=None, *, rendered: str | None = None) -> dict:
    """What actually ends a turn and a tool call, for THIS tokenizer.

    Reported rather than enforced, and discovered rather than configured. The mismatch this
    catches is silent in both directions: training text that ends on a terminator the model never
    emits produces a healthy loss curve and a model that will not stop, and a `stop` string that
    the template does not contain produces generations truncated at nothing.

    `rendered` is any text containing a rendered tool call — pass one when you have it, since a
    tool-call delimiter cannot be found in a template that was never shown a tool call.
    """
    raw = getattr(tok, "eos_token", None)
    # `eos` is the terminator to USE and always a string; `eos_token` is what the tokenizer
    # actually declared and may be None. Kept apart so a tokenizer with no eos_token reports that
    # fact instead of silently agreeing with the default.
    eos = raw or EOS
    found = None
    if rendered:
        found = next((s for s in KNOWN_TOOL_CALL_ENDS if s in rendered), None)
    return {
        "eos": eos,
        "eos_token": raw,
        # None is a real answer, not a failure: Llama 3.2 emits a bare JSON object with no
        # delimiter at all. A caller must then rely on EOS, and `stop_sequences` does.
        "tool_call_end": found,
        "eos_matches_default": raw == EOS,
        "default_tool_call_end_in_template": bool(rendered) and TOOL_CALL_END in rendered,
    }


def stop_sequences(step_kind: str, tok=None, *, rendered: str | None = None) -> list[str]:
    """Tool steps stop on the tool-call terminator; a final answer runs to natural EOS.

    EOS is never returned here — every serving stack stops on it already, and listing it as a
    stop *string* on a stack that strips special tokens before matching is how you get a model
    that never terminates.

    **`"auto"` is the setting most callers actually want.** In X-World `finish` is itself a tool,
    so an assistant turn is a tool call whether it is step 2 or the answer, and a sampler cannot
    know which it is about to get. `"auto"` stops on the tool-call terminator and lets EOS handle
    the rest, which is correct for both.
    """
    end = terminators(tok, rendered=rendered)["tool_call_end"]
    if step_kind in ("tool", "auto"):
        return [end] if end else []
    if step_kind in ("finish", "terminal", "answer"):
        return []
    raise ValueError(f"unknown step_kind {step_kind!r}")


def build(trajectory, for_training: bool) -> tuple[str, list[int]]:
    """Render a trajectory to text plus a per-token loss mask (1 = train on this token).

    Invariant asserted in tests: the inference prompt is a strict PREFIX of the training text,
    and nothing before the first assistant token is unmasked.
    """
    raise NotImplementedError



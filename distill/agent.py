"""ONE step loop, shared by teacher, student and RL rollouts.

If they differ you are not comparing models, you are comparing harnesses, and every number in
the README is wrong.

Four decisions in here change what the benchmark measures, so each one is argued rather than
assumed:

  1. **No nudging.** If the model returns prose instead of a tool call, the episode ends. It does
     not get a "please emit a tool call" reminder. A nudge is a harness intervention, and a
     harness that rescues weak formatters reports a tool-call validity number that belongs to the
     harness. `formatting_failure` is a real failure mode of small models and Part 5 measures it.
  2. **One call per turn.** A model that emits parallel calls has the first executed and the rest
     recorded as dropped. This environment's steps are sequential by construction — step N+1 is
     chosen from what step N returned — so honouring parallel calls would make step counts
     incomparable between a model that batches and one that does not.
  3. **A malformed call is a step, not a crash.** Unparseable arguments produce a structured
     error that goes back to the model as the tool result. That is the same shape a policy refusal
     takes, and it is the error-recovery signal the data architecture is built on.
  4. **The clean history lives here**, not in `router.py`. Part 7's step-level handoff forwards
     established facts to the teacher; if that view were derived somewhere else the two would
     drift, and a handoff that forwarded the model's own confusion scores *worse* than a
     from-scratch rerun while costing tokens to set up.
"""

from __future__ import annotations

import json
import time

from distill.prompt import SYSTEM_PROMPT, build_messages
from distill.trajectory import Trajectory
from xworld_env.tools import TERMINAL_TOOLS, tool_schemas

# Rough characters-per-token for the default budget check. Deliberately crude and deliberately
# injectable: Part 3 measures real tokenizer efficiency per candidate model and hands the real
# counter in. A wrong constant here makes the loop terminate early, never silently mis-train.
_CHARS_PER_TOKEN = 3.5


def estimate_tokens(messages) -> int:
    return int(len(json.dumps(messages)) / _CHARS_PER_TOKEN)


class Agent:
    """Step until finish(), escalate(), or the step cap."""

    def __init__(self, model, tools=None, max_steps: int = 10, *,
                 context_limit: int | None = None, count_tokens=estimate_tokens,
                 system: str = SYSTEM_PROMPT, source: str = "teacher"):
        self.model = model
        self.tools = tools if tools is not None else tool_schemas()
        self.max_steps = max_steps
        self.context_limit = context_limit
        self.count_tokens = count_tokens
        self.system = system
        self.source = source
        self.messages: list[dict] = []
        self.steps: list[dict] = []

    # ── the loop ─────────────────────────────────────────────────────────────────────────────
    def run(self, task, world) -> Trajectory:
        """Run one episode. The caller resets the world; this never does.

        Reset is the caller's job because `arm_failures` has to happen between the reset and the
        first step, and a loop that reset internally would disarm the injected failures that the
        environment-caused half of the error-recovery overlay depends on.
        """
        self.messages = build_messages(task, self.system)
        self.steps = []
        usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model_calls": 0}
        stop = None
        started = time.perf_counter()

        for _ in range(self.max_steps):
            overflowed = self._fit_context()
            if overflowed:
                stop = "context_overflow"
                break

            reply = self.model.complete(self.messages, self.tools)
            _accumulate(usage, reply.usage)
            self.messages.append(_assistant_message(reply))

            if not reply.tool_calls:
                stop = "no_tool_call"          # see decision 1; the prose is kept in `messages`
                break

            call, dropped = self._parse(reply.tool_calls)
            result = (call["result"] if "result" in call
                      else world.step({"name": call["name"], "arguments": call["arguments"]}))
            step = {"call": {"name": call["name"], "arguments": call["arguments"]},
                    "result": result}
            if dropped:
                step["dropped_parallel_calls"] = dropped
            self.steps.append(step)
            self.messages.append(_tool_message(reply.tool_calls[0], call["name"], result))

            if call["name"] in TERMINAL_TOOLS and result.get("ok"):
                stop = call["name"]
                break
        else:
            stop = "step_cap"

        usage["seconds"] = round(time.perf_counter() - started, 3)
        usage["stop"] = stop
        return Trajectory(task_id=getattr(task, "task_id", ""), source=self.source,
                          steps=self.steps, diff=world.diff(),
                          model=getattr(self.model, "name", None),
                          messages=self.messages, usage=usage)

    # ── parsing ──────────────────────────────────────────────────────────────────────────────
    def _parse(self, tool_calls) -> tuple[dict, int]:
        """First call only, arguments parsed leniently, failures turned into tool results.

        Note what is NOT validated here: unknown tool names and bad argument types go straight to
        `world.step`, which already returns the structured error for both. Re-checking them here
        would be a second copy of the tool registry's rules.
        """
        first = tool_calls[0]
        raw = first.get("arguments")
        if isinstance(raw, dict):
            return {"name": first["name"], "arguments": raw}, len(tool_calls) - 1
        try:
            args = json.loads(raw or "{}")
            assert isinstance(args, dict), "arguments must be a JSON object"
        except Exception as e:  # noqa: BLE001 — anything a provider can emit becomes a step
            return ({"name": first["name"], "arguments": {},
                     "result": {"ok": False, "error": {
                         "code": "malformed_call",
                         "message": f"could not parse arguments as a JSON object: {e}",
                         "received": str(raw)[:200]}}},
                    len(tool_calls) - 1)
        return {"name": first["name"], "arguments": args}, len(tool_calls) - 1

    # ── context ──────────────────────────────────────────────────────────────────────────────
    def _fit_context(self) -> bool:
        if not self.context_limit:
            return False
        self.messages, overflowed = context_overflow_policy(
            self.messages, self.context_limit, self.count_tokens)
        return overflowed

    # ── the clean view, for Part 7's step-level handoff ──────────────────────────────────────
    def clean_history(self, steps=None) -> list[dict]:
        """Established facts only — failed calls and their retries dropped.

        Never forward raw token history to the teacher on escalation: frontier models condition
        on the mess and inherit the confusion, and a step-level handoff can score *worse* than a
        from-scratch rerun while costing tokens to set up.

        "Established" means the environment accepted the call and returned a result. A refused
        write is dropped even though its structured error is informative, because what it
        establishes is a fact about the *policy*, which the teacher can read from the runbook, and
        forwarding attempted writes invites the teacher to complete them.
        """
        out = []
        for step in (self.steps if steps is None else steps):
            if not (step.get("result") or {}).get("ok"):
                continue
            if step["call"]["name"] in TERMINAL_TOOLS:
                continue
            out.append({"call": step["call"], "result": step["result"]})
        return out


def context_overflow_policy(history, limit: int, count_tokens=estimate_tokens):
    """Drop oldest tool results first, keep all assistant turns, else terminate as
    context_overflow (its own taxonomy category, not a mystery failure).

    Returns `(history, overflowed)`. Tool results are replaced by a stub rather than deleted: a
    removed tool message orphans the assistant tool_call it answers, which most providers reject
    outright, and the stub also keeps the model aware that it *did* look something up.

    Assistant turns survive because they are the model's own plan. Dropping those is how a loop
    starts repeating calls it already made, which then shows up in the taxonomy as `loop` and gets
    blamed on the model.
    """
    history = list(history)
    if count_tokens(history) <= limit:
        return history, False
    for i, msg in enumerate(history):
        if msg.get("role") != "tool" or msg.get("content", "").startswith("[dropped"):
            continue
        history[i] = {**msg, "content": "[dropped to fit the context window]"}
        if count_tokens(history) <= limit:
            return history, False
    return history, True


def _assistant_message(reply) -> dict:
    """The assistant turn as it goes into history — carrying only the call that was executed.

    Decision 2 runs the first of a batch and records the rest as dropped. Dropping them from the
    *log* while replaying the provider's original message into *history* leaves an assistant turn
    advertising N tool_calls with one tool result answering it, and the OpenAI-compatible APIs
    reject the next request outright: "the following tool_call_ids did not have response
    messages". That is a hard 400 mid-episode — no verdict, no trajectory, and on a paid teacher
    every token up to that point is billed for nothing.

    Trimming rather than answering the extras with synthetic "dropped" results is the choice that
    keeps decision 2 intact: a tool message saying "this call was dropped" is feedback the harness
    invented, and a model that learns to batch and get told off is being trained by the loop.
    Here the model simply sees the single call it is credited with.
    """
    if not reply.raw_message:
        return {"role": "assistant", "content": reply.text}
    msg = dict(reply.raw_message)
    if len(msg.get("tool_calls") or []) > 1:
        msg["tool_calls"] = msg["tool_calls"][:1]
    return msg


def _tool_message(provider_call, name: str, result: dict) -> dict:
    """The tool result, as the provider expects to see it echoed back."""
    return {"role": "tool", "tool_call_id": provider_call.get("id", name),
            "name": name, "content": json.dumps(result)}


def _accumulate(usage: dict, reported: dict) -> None:
    """Sum what the provider actually reported. Never recompute cost from a price table — the
    table drifts, the provider's own number does not, and Part 2's extrapolation is only a
    measurement if it is measured.

    `priced` carries that last point into the record. NVIDIA NIM and Groq return no `cost` field
    at all, and summing their silence into `cost_usd` produces a confident $0.00000/task that
    reads as "this teacher is free" rather than "this provider did not say". The flag is what lets
    the summary tell those apart.
    """
    usage["model_calls"] += 1
    usage["input_tokens"] += reported.get("prompt_tokens") or 0
    usage["output_tokens"] += reported.get("completion_tokens") or 0
    usage["cost_usd"] += float(reported.get("cost") or 0.0)
    usage["priced"] = usage.get("priced", True) and reported.get("priced", True)
    cached = ((reported.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    if cached:
        usage["cached_tokens"] = usage.get("cached_tokens", 0) + cached

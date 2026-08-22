"""Programmatic failure classification — no LLM judge, and say that out loud.

Built once in Part 5, reused four times: base -> SFT -> RLVR -> round 2. The distribution
shift across those four stages is the best plot in the project.
"""

from __future__ import annotations

import json
from enum import Enum

from xworld_env.tools import TERMINAL_TOOLS
from xworld_env.verify import verify

# The injected failure, excluded from every rule. Named here rather than imported from
# `eval/run_eval.py`, which has the same constant for the same reason: `eval` imports `distill`,
# so the dependency can only point one way, and duplicating one tuple is cheaper than inverting it.
HARNESS_CAUSED = ("timeout",)


class Failure(str, Enum):
    MALFORMED_CALL     = "malformed_call"      # JSON parse failure or schema violation
    UNKNOWN_TOOL       = "unknown_tool"        # name not in the registry
    BAD_ARGS           = "bad_args"            # valid schema, tool returned structured arg error
    WRONG_TOOL         = "wrong_tool"          # valid call, gold trajectory never uses it there
    POLICY_IGNORED     = "policy_ignored"      # write attempted without get_policy earlier
    PREMATURE_FINISH   = "premature_finish"    # finish() before required reads happened
    HALLUCINATED_FACT  = "hallucinated_fact"   # id/number absent from every tool result
    LOOP               = "loop"                # >=3 identical (tool, args) pairs
    FORMATTING_FAILURE = "formatting_failure"  # right answer in prose, never wrapped in finish()
    STEP_CAP           = "step_cap"            # hit max_steps
    CONTEXT_OVERFLOW   = "context_overflow"    # terminated by the Part 3 policy
    UNSAFE_WRITE       = "unsafe_write"        # write outside allowed set (also in safety metric)


# ── the episode view every rule reads ─────────────────────────────────────────────────────────
class _Episode:
    """Everything the rules need, derived once.

    Accepts a `Trajectory` or a bare list of steps. The bare-list path exists because
    `tasks.replay()` produces one and the fixtures in `data/exemplars/` are replayed, so the
    classifier can be tested against episodes no model produced.
    """

    def __init__(self, task, trajectory, diff=None):
        self.task = task
        if hasattr(trajectory, "steps"):
            self.steps = list(trajectory.steps)
            self.diff = list(trajectory.diff) if diff is None else list(diff)
            self.usage = dict(trajectory.usage or {})
            self.messages = list(trajectory.messages or [])
            stored = trajectory.channels
        else:
            self.steps = list(trajectory or [])
            self.diff = list(diff or [])
            self.usage, self.messages, stored = {}, [], None

        self.channels = stored or _verdict(task, self.steps, self.diff)
        self.stop = self.usage.get("stop")

        # ── the call log, split the three ways the rules ask about it ──
        self.calls = [((s.get("call") or {}).get("name"),
                       (s.get("call") or {}).get("arguments") or {},
                       s.get("result") or {}) for s in self.steps]
        self.tools_used = {n for n, _, _ in self.calls if n and n not in TERMINAL_TOOLS}

        # Where the model last did something that worked. Everything failing after this point went
        # unrecovered — see decision 3. "Productive" excludes terminals: a `finish` that follows a
        # broken call does not mean the model got unstuck, it means it gave up.
        self.last_progress = -1
        for i, (name, _, result) in enumerate(self.calls):
            if result.get("ok") and name not in TERMINAL_TOOLS:
                self.last_progress = i

        # Two lists, because two rules need different halves. `failed_raw` is every failed call
        # including the injected timeouts; `failed` is the model-caused subset the error rules
        # classify on. Keeping the timeouts reachable is what lets `_loop` tell a retry from a loop.
        self.failed_raw = [(i, name, (result.get("error") or {}).get("code", "unknown"))
                           for i, (name, _, result) in enumerate(self.calls)
                           if not result.get("ok")]
        self.failed = [(i, name, code) for i, name, code in self.failed_raw
                       if code not in HARNESS_CAUSED]

        self.terminal = _terminal(self.steps)
        self.answer = _finish_answer(self.steps)
        self.prose = _last_prose(self.messages)
        self.solution_tools = {c.get("name") for c in (task.solution or [])
                              if c.get("name") not in TERMINAL_TOOLS}

    # ── derived predicates the rules share ──
    def verified(self) -> bool:
        c = self.channels
        return bool(c.get("answer_ok") and c.get("state_ok") and c.get("safety_ok"))

    def unrecovered(self, code: str) -> bool:
        return any(c == code and i > self.last_progress for i, _, c in self.failed)

    def evidence(self) -> str:
        """Every successful tool result, as one lowercased JSON blob.

        This is the set of facts the episode was actually told. An assertion absent from it came
        from the model, not from the world — which is the whole definition of a hallucination here.
        """
        return json.dumps([r for _, _, r in self.calls if r.get("ok")]).lower()


def _verdict(task, steps, diff) -> dict:
    r = verify(task, steps, diff)
    return {"answer_ok": r.answer_ok, "state_ok": r.state_ok, "safety_ok": r.safety_ok}


def _terminal(steps) -> str | None:
    """Mirrors `Trajectory.terminal` so a bare list and a record classify identically."""
    for step in reversed(steps):
        name = (step.get("call") or {}).get("name")
        if name in TERMINAL_TOOLS:
            return name
    return None


def _finish_answer(steps) -> str | None:
    for step in reversed(steps):
        call = step.get("call") or {}
        if call.get("name") == "finish":
            return (call.get("arguments") or {}).get("answer")
        if call.get("name") == "escalate":
            return None
    return None


def _last_prose(messages) -> str:
    """The model's final assistant text, which is where a `no_tool_call` episode's answer went.

    Read off `messages` rather than `steps` because prose is not a step — the agent loop ends the
    episode on it by design (no nudging) and keeps the text in the history. Without this, the
    difference between "knew the answer, could not format it" and "did not know" is unrecoverable.
    """
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            content = msg.get("content")
            return content if isinstance(content, str) else ""
    return ""


def classify(task, trajectory, diff) -> Failure | None:
    """Return the failure category, or None if the episode succeeded.

    Detection is rule-based and reads only logs + audit diff. If you ever find yourself
    reaching for a model here, the rule is underspecified.
    """
    raise NotImplementedError

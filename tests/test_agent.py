"""The agent loop — Part 2's harness, tested before it is pointed at a paid model.

The central test is not a unit test: it replays each golden exemplar through the real loop with a
model that makes exactly the canonical calls, and asserts the loop reproduces the canonical
trajectory and the canonical verdict. A loop that cannot reproduce a known-correct episode cannot
be trusted to collect one, and finding that out costs nothing here and costs a collection run
later.

The rest cover the four decisions the loop's docstring argues for — no nudging, one call per turn,
malformed calls as recoverable steps, and the clean history — because each of them is a place
where a well-meaning change would silently alter what the benchmark measures.
"""

from __future__ import annotations

import collections
import json

import pytest

from distill.agent import Agent, context_overflow_policy, estimate_tokens
from distill.models import Reply, ScriptedModel
from distill.prompt import build_messages
from distill.trajectory import Trajectory
from scripts.build_exemplars import EXEMPLARS_DIR, SPECS
from xworld_env.tasks import task_from_dict
from xworld_env.verify import verify
from xworld_env.world import World

SLUGS = [s.slug for s in SPECS]


def _exemplar(slug):
    record = json.loads((EXEMPLARS_DIR / f"{slug}.json").read_text())
    return task_from_dict(record["task"]), Trajectory.from_dict(record["trajectory"])


def _world(task):
    w = World(seed=task.world_seed)
    w.reset(seed=task.world_seed, now=task.now)
    return w


@pytest.mark.parametrize("slug", SLUGS)
def test_loop_reproduces_the_golden_exemplar(slug):
    """A model that makes the canonical calls must produce the canonical episode."""
    task, gold_traj = _exemplar(slug)
    calls = [s["call"] for s in gold_traj.steps]
    world = _world(task)
    traj = Agent(ScriptedModel(calls), max_steps=len(calls) + 2, source="canonical").run(task, world)

    assert [s["call"] for s in traj.steps] == calls
    assert [s["result"] for s in traj.steps] == [s["result"] for s in gold_traj.steps]
    assert traj.diff == gold_traj.diff
    assert traj.terminal == "finish" and traj.answer == gold_traj.answer
    assert traj.usage["stop"] == "finish"
    assert traj.usage["model_calls"] == len(calls)
    assert verify(task, traj.steps, traj.diff).all_ok()
    world.close()


def test_step_cap_is_reported_as_its_own_outcome():
    """Not a wrong answer — an episode that never ended. The taxonomy separates them."""
    task, gold = _exemplar("a_policy_refusal")
    calls = [s["call"] for s in gold.steps]
    world = _world(task)
    traj = Agent(ScriptedModel(calls), max_steps=2).run(task, world)
    assert traj.usage["stop"] == "step_cap"
    assert traj.terminal is None and traj.answer is None
    assert not verify(task, traj.steps, traj.diff).answer_ok
    world.close()


class _Prose:
    """A model that answers in prose and never calls a tool."""
    name = "prose"

    def complete(self, messages, tools):
        return Reply(text="The rollback is blocked by the change freeze.", finish_reason="stop")


def test_prose_instead_of_a_tool_call_ends_the_episode_unrescued():
    """Decision 1. A nudge here would report a tool-call validity number owned by the harness.

    The right answer in the prose does not count: it was never wrapped in finish(), which is the
    `formatting_failure` category, and reading it out of the text anyway is precisely the leniency
    that RLVR would optimise into.
    """
    task, _ = _exemplar("a_policy_refusal")
    world = _world(task)
    traj = Agent(_Prose()).run(task, world)
    assert traj.usage["stop"] == "no_tool_call"
    assert traj.steps == [] and traj.answer is None
    assert not verify(task, traj.steps, traj.diff).answer_ok
    assert "change freeze" in traj.messages[-1]["content"]     # kept, for the taxonomy to read
    world.close()


class _Truncated:
    """Reasoning tokens ate the whole output budget before a tool call appeared.

    Seen live on a NIM model under a forced tool choice: 2048 tokens of whitespace and
    `finish_reason="length"`. Indistinguishable from prose by stop reason alone, and the fix is
    the opposite one — raise --max-tokens, do not change the prompt.
    """
    name = "truncated"

    def complete(self, messages, tools):
        return Reply(text="   ", finish_reason="length")


def test_the_providers_own_reason_for_stopping_is_recorded():
    """Both of these are `no_tool_call`, and they want opposite fixes: prose is a formatting
    failure of the model, truncation is a budget the harness set too low. Recording only the stop
    reason merges them into one number that cannot be acted on."""
    task, _ = _exemplar("a_policy_refusal")
    for model, reason in ((_Prose(), "stop"), (_Truncated(), "length")):
        world = _world(task)
        traj = Agent(model).run(task, world)
        assert traj.usage["stop"] == "no_tool_call"
        assert traj.usage["finish_reason"] == reason
        world.close()


class _Constrained(ScriptedModel):
    """A scripted model that says it was sampled with a forced tool choice."""
    tool_choice = "required"


def test_a_decoding_constraint_is_not_a_nudge():
    """Where decision 1's line actually falls.

    `tool_choice` is a request parameter beside `temperature`: it adds no message to the
    conversation and tells the model nothing about the task, so the two histories have to come out
    byte-identical. Anything that made them differ would be the harness talking to the model, and
    that is the intervention decision 1 forbids — the constraint would then be part of what the
    trajectory teaches rather than part of how it was sampled.
    """
    task, gold = _exemplar("a_policy_refusal")
    calls = [s["call"] for s in gold.steps]

    free_world, forced_world = _world(task), _world(task)
    free = Agent(ScriptedModel(calls), max_steps=len(calls) + 2).run(task, free_world)
    forced = Agent(_Constrained(calls), max_steps=len(calls) + 2).run(task, forced_world)

    assert json.dumps(free.messages) == json.dumps(forced.messages)
    assert free.usage["tool_choice"] is None and forced.usage["tool_choice"] == "required"
    free_world.close()
    forced_world.close()


class _Parallel:
    """Emits two calls in one turn.

    `raw_message` carries both, exactly as `OpenRouterModel` passes the provider's assistant
    message through. Without it the loop would fall back to a bare text turn and the history
    consistency this fixture exists to test would pass by having no tool_calls at all.
    """
    name = "parallel"

    def __init__(self, calls):
        self.calls, self.i = calls, 0

    def complete(self, messages, tools):
        pair = self.calls[self.i:self.i + 2] or self.calls[-1:]
        self.i += 1
        emitted = [{"id": f"t{self.i}c{j}", "name": c["name"],
                    "arguments": json.dumps(c["arguments"])} for j, c in enumerate(pair)]
        return Reply(
            tool_calls=emitted,
            raw_message={"role": "assistant", "content": None,
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"],
                                                      "arguments": c["arguments"]}}
                                        for c in emitted]})


def test_only_the_first_of_parallel_calls_executes_and_the_rest_are_recorded():
    """Decision 2. Silently honouring batched calls would make step counts incomparable."""
    task, gold = _exemplar("a_policy_refusal")
    calls = [s["call"] for s in gold.steps]
    world = _world(task)
    traj = Agent(_Parallel(calls), max_steps=len(calls)).run(task, world)
    assert traj.steps[0]["call"] == calls[0]
    assert traj.steps[0]["dropped_parallel_calls"] == 1
    world.close()


def test_the_history_advertises_only_the_call_that_was_answered():
    """Found live: gpt-4o-mini batched three get_oncall calls, the loop replayed the provider's
    message with all three and answered one, and the next request came back

        400 — the following tool_call_ids did not have response messages

    which kills the episode outright and bills every token up to it. Every assistant turn in the
    history must carry exactly as many tool_calls as there are tool messages answering it.
    """
    task, gold = _exemplar("a_policy_refusal")
    calls = [s["call"] for s in gold.steps]
    world = _world(task)
    traj = Agent(_Parallel(calls), max_steps=len(calls)).run(task, world)

    answered = collections.Counter(m["tool_call_id"] for m in traj.messages
                                   if m["role"] == "tool")
    for msg in traj.messages:
        if msg["role"] != "assistant":
            continue
        ids = [c["id"] for c in (msg.get("tool_calls") or [])]
        assert len(ids) <= 1, f"assistant turn advertises {len(ids)} calls: {ids}"
        for call_id in ids:
            assert answered[call_id] == 1, f"{call_id} has {answered[call_id]} tool replies"
    world.close()


class _Malformed:
    """Sends unparseable arguments once, then the real call.

    `raw_message` carries the broken argument text exactly as a provider would return it. Without
    it the loop falls back to a bare text turn and the history never contains the invalid JSON at
    all — which is precisely why the 400 below went unnoticed until a live run hit it.
    """
    name = "malformed"
    BROKEN = '{"query": "ledger-gate'

    def __init__(self, call):
        self.call, self.sent = call, False

    def complete(self, messages, tools):
        if not self.sent:
            self.sent = True
            return self._reply("c0", self.BROKEN)
        return self._reply("c1", json.dumps(self.call["arguments"]))

    def _reply(self, cid, arguments):
        return Reply(
            tool_calls=[{"id": cid, "name": self.call["name"], "arguments": arguments}],
            raw_message={"role": "assistant", "content": None,
                         "tool_calls": [{"id": cid, "type": "function",
                                         "function": {"name": self.call["name"],
                                                      "arguments": arguments}}]})


def test_a_malformed_call_becomes_a_recoverable_step():
    """Decision 3. The parse failure is a structured tool result, not an exception."""
    task, gold = _exemplar("a_policy_refusal")
    world = _world(task)
    traj = Agent(_Malformed(gold.steps[0]["call"]), max_steps=2).run(task, world)

    bad = traj.steps[0]
    assert bad["result"]["ok"] is False
    assert bad["result"]["error"]["code"] == "malformed_call"
    assert traj.steps[1]["result"]["ok"]                        # the retry went through
    # system, user, assistant, tool — the tool turn is where the parse error is handed back
    assert traj.messages[3]["role"] == "tool"
    assert json.loads(traj.messages[3]["content"])["error"]["code"] == "malformed_call", \
        "the model must see the parse error, or there is nothing to recover from"
    world.close()


def test_history_never_replays_arguments_the_provider_will_reject():
    """Found live on Groq: `HTTP 400 — Failed to parse tool call arguments as JSON`.

    Decision 3 makes a parse failure a recoverable *step*, which is right. But the provider
    validates `arguments` on the way back in, so replaying the broken text kills the episode on
    the turn after the one the model could have recovered from — the recovery signal is delivered
    and then the conversation it belongs to is rejected.

    Every argument string in the history must therefore be loadable JSON, while the original text
    still reaches the model through the tool result.
    """
    task, gold = _exemplar("a_policy_refusal")
    world = _world(task)
    traj = Agent(_Malformed(gold.steps[0]["call"]), max_steps=2).run(task, world)

    for msg in traj.messages:
        for tc in (msg.get("tool_calls") or []):
            raw = tc["function"]["arguments"]
            assert isinstance(json.loads(raw), dict), f"provider would reject {raw!r}"

    # ...and the model is still told exactly what it got wrong, verbatim.
    parse_error = json.loads(traj.messages[3]["content"])["error"]
    assert parse_error["code"] == "malformed_call"
    assert _Malformed.BROKEN in parse_error["received"], \
        "the original text must survive in the tool result, or there is nothing to learn from"
    world.close()


def test_clean_history_drops_failures_and_terminals():
    """Decision 4. What Part 7 forwards on a handoff: established facts, not the mess."""
    task, gold = _exemplar("a_policy_refusal")
    world = _world(task)
    agent = Agent(_Malformed(gold.steps[0]["call"]), max_steps=2)
    agent.run(task, world)
    clean = agent.clean_history()
    assert len(clean) == 1 and clean[0]["call"]["name"] == "search_services"
    assert all(s["result"]["ok"] for s in clean)
    world.close()


def test_context_overflow_stubs_oldest_results_then_gives_up():
    """Tool results go first, assistant turns never, and the failure has a name."""
    history = [{"role": "system", "content": "s"},
               {"role": "assistant", "content": "plan " * 50},
               {"role": "tool", "content": "x" * 4000},
               {"role": "tool", "content": "y" * 4000}]
    # Sized so that stubbing exactly one of the two tool results is enough to fit.
    trimmed, overflowed = context_overflow_policy(history, limit=1500)
    assert not overflowed
    assert trimmed[2]["content"].startswith("[dropped")
    assert trimmed[3]["content"].startswith("y"), "dropped more than it needed to"
    assert trimmed[1] == history[1], "an assistant turn was dropped"

    _, overflowed = context_overflow_policy(history, limit=10)
    assert overflowed, "an unfittable history must terminate, not silently continue"


def test_a_run_that_overflows_stops_with_that_reason():
    task, gold = _exemplar("a_policy_refusal")
    world = _world(task)
    traj = Agent(ScriptedModel([s["call"] for s in gold.steps]), context_limit=1).run(task, world)
    assert traj.usage["stop"] == "context_overflow"
    assert traj.steps == []
    world.close()


def test_token_estimate_is_monotonic():
    """Crude by design, but it must at least grow with the history it measures."""
    short = [{"role": "user", "content": "hi"}]
    assert estimate_tokens(short) < estimate_tokens(short * 20)


# ── the episode clock ─────────────────────────────────────────────────────────────────────────
# A live gpt-4o-mini run on exemplar B asked for deploys in a 2023 window against a fleet whose
# clock reads 2026-08-05, got the empty result that follows, and reissued the identical call until
# the step cap. It was never told what time it was. These guard the fix, because the symptom is a
# plausible wrong answer rather than an error.

def test_the_episode_clock_is_in_the_prompt():
    """`now` is unreachable through the tools, so withholding it makes the task unanswerable."""
    task, _ = _exemplar("b_blind_alley_recovery")
    messages = build_messages(task)
    assert task.now in messages[0]["content"], \
        "no tool reports the time; a model not told it will substitute its training cutoff"


def test_the_user_turn_stays_exactly_the_task_prompt():
    """Held-out phrasing is a generalisation axis; a constant prefix on every surface form
    would blunt it. The clock belongs to the environment, not to the request."""
    task, _ = _exemplar("b_blind_alley_recovery")
    messages = build_messages(task)
    assert messages[1] == {"role": "user", "content": task.prompt}
    assert task.now not in messages[1]["content"]


def test_a_task_without_a_clock_still_builds():
    """`build_messages` also takes a bare string in the smoke paths."""
    assert build_messages("who is on call?")[1]["content"] == "who is on call?"


def test_the_clock_reaches_the_model_through_the_loop():
    """The value the loop actually sends, not just what the helper returns."""
    task, gold = _exemplar("b_blind_alley_recovery")
    world = _world(task)
    traj = Agent(ScriptedModel([s["call"] for s in gold.steps])).run(task, world)
    assert task.now in traj.messages[0]["content"]
    world.close()

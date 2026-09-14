"""Part 2's collector, tested offline before it is pointed at a paid model.

Everything here runs against a scripted model. That is the whole point: the properties that
matter about a collection run — that it resumes without re-billing, that it stops before it
overspends, that a provider outage does not end the run or get recorded as a model failure — are
exactly the ones you cannot afford to discover halfway through a 600-task run against a teacher.

The canonical solutions are the script. A run in which every episode replays its own ground truth
must come out fully verified, which makes the collector's own bookkeeping the only thing under
test rather than a model's competence.
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

import xworld_env.tasks as T
from distill.models import (
    FATAL_HTTP,
    PROVIDERS,
    ChatModel,
    FatalProviderError,
    OpenRouterModel,
    RateLimiter,
    Reply,
    ScriptedModel,
    ToolUseFailed,
    exhausted_quota,
    tool_use_failed,
)
from distill.trajectory import Trajectory
from scripts.collect_teacher import (
    WorldPool,
    already_done,
    collect_one,
    pilot_scope,
    repeated_call,
    run_tag,
    slugify,
    summarise,
)
from xworld_env.verify import verify
from xworld_env.world import World


@pytest.fixture(scope="module")
def tasks():
    """Only the tasks with no failure overlay.

    A `ScriptedModel` is deliberately blind to what the world says back, so it cannot recover from
    an injected transient failure the way a real teacher would. Arming these tasks would make the
    canonical replay fail for a reason that has nothing to do with the collector. The overlay is
    covered on its own below.
    """
    return [t for t in T.generate(seed=1, n=40, split="train") if not t.failure_rate]


@pytest.fixture
def world():
    w = World(seed=T.DEFAULT_WORLD_SEED)
    yield w
    w.close()


def _canonical(task):
    """The canonical solution as a model. `task.solution` stops short of the terminal call — the
    generator appends `finish(render_gold(task))` at replay time — so the script has to as well,
    or the episode never terminates and every channel fails on an episode that was correct."""
    finish = {"name": "finish", "arguments": {"answer": T.render_gold(task)}}
    return ScriptedModel(list(task.solution) + [finish], name="canonical")


def _steps(task) -> int:
    return len(task.solution) + 3


# ── one episode ───────────────────────────────────────────────────────────────────────────────

def test_replaying_the_canonical_solution_verifies(tasks, world):
    """If ground truth replayed through the collector does not pass, nothing it collects means
    anything."""
    for task in tasks[:6]:
        traj = collect_one(task, _canonical(task), world, max_steps=_steps(task))
        assert traj.verified(), f"{task.task_id}: {traj.reasons}"
        assert traj.source == "teacher"
        assert traj.channels == {"answer_ok": True, "state_ok": True, "safety_ok": True}


def test_the_verdict_is_stored_on_the_record(tasks, world):
    """Part 4 reads `verified()` off the file; it must not have to re-verify."""
    task = tasks[0]
    traj = collect_one(task, _canonical(task), world, max_steps=_steps(task))
    assert Trajectory.from_dict(json.loads(json.dumps(traj.to_dict()))).verified()


def test_each_episode_starts_from_a_clean_world(tasks, world):
    """A rollback in one episode must not be visible to the next — the same task collected twice
    in a row has to produce the identical diff."""
    task = next(t for t in tasks if t.expected_writes)
    first = collect_one(task, _canonical(task), world, max_steps=_steps(task))
    second = collect_one(task, _canonical(task), world, max_steps=_steps(task))
    assert first.diff == second.diff
    assert first.verified() and second.verified()


def test_failures_are_armed_only_where_the_task_asks(tasks, world):
    """The overlay is per-task. Arming a task with rate 0 would inject the environment-caused
    recovery signal into episodes the data mix counts as clean."""
    task = next(t for t in tasks if not t.failure_rate)
    collect_one(task, _canonical(task), world, max_steps=_steps(task))
    assert world._failure_rate == 0.0


def test_the_failure_overlay_is_armed_where_the_task_does_ask(world):
    """The other half. `reset` clears the armed rate, so arming has to happen after it — get the
    order wrong and the whole environment-caused recovery slice silently never fires."""
    task = next(t for t in T.generate(seed=1, n=40, split="train") if t.failure_rate)
    collect_one(task, ScriptedModel(task.solution[:1]), world, max_steps=1)
    assert world._failure_rate == task.failure_rate


# ── bookkeeping ───────────────────────────────────────────────────────────────────────────────

def test_resume_skips_exactly_what_is_already_written(tmp_path, tasks, world):
    """The resume set comes from the output file, so a rerun of the same command re-bills
    nothing."""
    out = tmp_path / "teacher.jsonl"
    assert already_done(out) == set()

    written = []
    with out.open("a") as sink:
        for task in tasks[:4]:
            traj = collect_one(task, _canonical(task), world, max_steps=_steps(task))
            sink.write(json.dumps(traj.to_dict()) + "\n")
            written.append(task.task_id)

    assert already_done(out) == set(written)
    assert [t.task_id for t in tasks if t.task_id not in already_done(out)][:1] == [tasks[4].task_id]


def test_each_candidate_gets_its_own_output_file():
    """A teacher bake-off shares a task set, never a file.

    Resume keys on task ids alone, so two candidates writing to one file would have the second
    skip everything the first collected and report a comparison of nothing — silently, because
    skipping already-done work is exactly what resume is supposed to do.

    The provider is part of the key, not decoration: `openai/gpt-oss-120b` is genuinely served by
    both NVIDIA and Groq, and both were live candidates here.
    """
    candidates = [("openrouter", "openai/gpt-4o-mini"),
                  ("openrouter", "openai/gpt-4o-mini:batch"),
                  ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
                  ("nvidia", "openai/gpt-oss-120b"),
                  ("groq", "openai/gpt-oss-120b")]
    slugs = [slugify(p, m) for p, m in candidates]
    assert len(set(slugs)) == len(candidates), slugs
    assert not any(set("/:") & set(s) for s in slugs), "path or extension separator survived"
    assert slugify("nvidia", "openai/gpt-oss-120b") != slugify("groq", "openai/gpt-oss-120b")


def test_a_pilot_measures_the_same_tasks_on_every_candidate(tmp_path):
    """Regression, and the reason the pilot slice is cut before the resume filter.

    The first version truncated the *outstanding* list, so a second `--pilot 10` against a file
    that already held ten episodes measured tasks 10-19. That is how this project's three pilots
    came to be read as a 60/30/0 ranking when one candidate had been scored on a later, easier
    slice of families — a comparison of two different exams, reported as one leaderboard.
    """
    full = T.generate(seed=1, n=40, split="train")
    assert [t.task_id for t in pilot_scope(full, 10)] == [t.task_id for t in full[:10]]
    assert [t.task_id for t in pilot_scope(full, None)] == [t.task_id for t in full]

    out = tmp_path / "teacher.jsonl"
    out.write_text("".join(json.dumps({"task_id": t.task_id, "source": "teacher"}) + "\n"
                           for t in full[:4]))

    # What a resumed pilot still owes is a subset of the original slice — never a later one.
    done = already_done(out)
    todo = [t.task_id for t in pilot_scope(full, 10) if t.task_id not in done]
    assert todo == [t.task_id for t in full[4:10]]


def test_each_tool_choice_gets_its_own_output_file():
    """The same argument as the bake-off, one level down: a model collected at `auto` and at
    `required` is two measurements, and resume would let the second silently inherit the first."""
    assert run_tag("auto") == "", "the default must not rename the files already on disk"
    assert run_tag("required") == "_tcrequired"
    assert "/" not in run_tag("required") and "." not in run_tag("required")


def test_the_sampler_is_told_what_the_caller_asked_for(monkeypatch):
    """`tool_choice` used to be hardcoded to `auto` in the request body, so a caller could not turn
    it on and a reader could not tell whether it had been. Both matter: forcing a tool call is how
    a reasoning teacher is stopped from narrating its answer, and a trajectory collected that way
    is not the same measurement as a free one."""
    sent = []

    def _capture(req, timeout=None):
        sent.append(json.loads(req.data))
        raise urllib.error.HTTPError("url", 500, "nope", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(urllib.request, "urlopen", _capture)
    monkeypatch.setattr(time, "sleep", lambda *_: None)

    for choice in ("auto", "required"):
        model = ChatModel("m", api_key="k", provider="nvidia", tool_choice=choice, max_retries=1)
        with pytest.raises(RuntimeError):
            model.complete([{"role": "user", "content": "hi"}], [])
        assert sent[-1]["tool_choice"] == choice

    assert ChatModel("m", api_key="k").tool_choice == "auto", \
        "evaluation reads this default; no_tool_call is a category the student is scored on"


def test_a_half_written_line_is_loud_not_silent(tmp_path):
    """A truncated final line means a crash mid-flush. Resuming over it would silently drop a
    task from the set, so it has to fail here."""
    out = tmp_path / "teacher.jsonl"
    out.write_text('{"task_id": "train-1-0000", "source": "teacher"}\n{"task_id": "train-1-0')
    with pytest.raises(json.JSONDecodeError):
        already_done(out)


def test_an_unknown_field_fails_the_resume(tmp_path):
    """A record shape that changed under the file is a mixed-schema dataset, not a resume."""
    out = tmp_path / "teacher.jsonl"
    out.write_text(json.dumps({"task_id": "x", "source": "teacher", "vibes": 9}) + "\n")
    with pytest.raises(AssertionError, match="unknown trajectory fields"):
        already_done(out)


# ── what the run reports ──────────────────────────────────────────────────────────────────────

def test_summary_counts_failures_in_the_denominator(tasks, world):
    """The teacher's success rate is over episodes run, not episodes kept. A collector that only
    summarised its wins would report a teacher that only wins."""
    good = collect_one(tasks[0], _canonical(tasks[0]), world,
                       max_steps=_steps(tasks[0]))
    bad = collect_one(tasks[1], ScriptedModel([{"name": "finish", "arguments": {"answer": "42"}}]),
                      world, max_steps=2)
    stats = summarise([good, bad], {tasks[0].task_id: "aggregate", tasks[1].task_id: "routing"})

    assert stats["episodes"] == 2 and stats["verified"] == 1
    assert stats["verified_rate"] == 0.5
    assert stats["by_family"]["aggregate"]["rate"] == 1.0
    assert stats["by_family"]["routing"]["rate"] == 0.0


def test_unsafe_writes_are_reported_beside_success_never_inside_it(tasks, world):
    """A model can be right and still have written something it shouldn't; the README promises
    these two numbers stay separate."""
    task = next(t for t in tasks if not t.expected_writes and t.family == "policy_write")
    traj = collect_one(task, _canonical(task), world, max_steps=_steps(task))
    stats = summarise([traj], {task.task_id: task.family})
    assert "unsafe_write_rate" in stats and "verified_rate" in stats
    assert stats["unsafe_write_rate"] == 0.0


def test_a_back_to_back_repeat_is_detected(tasks, world):
    """The loop does not break loops, by design. This is the number that says what that costs."""
    task = tasks[0]
    call = task.solution[0]
    traj = collect_one(task, ScriptedModel([call, call, call]), world, max_steps=3)
    assert repeated_call(traj)

    clean = collect_one(task, _canonical(task), world, max_steps=_steps(task))
    assert not repeated_call(clean)


def test_summary_of_nothing_is_not_a_crash():
    assert summarise([]) == {"episodes": 0}


# ── provider failures ─────────────────────────────────────────────────────────────────────────

class _Dead:
    """A provider that is down."""
    name = "dead"

    def complete(self, messages, tools):
        raise RuntimeError("HTTP 503: upstream is having a day")


def test_a_provider_error_propagates_rather_than_becoming_a_verdict(tasks, world):
    """`collect_one` must not swallow it: the run loop leaves the task out of the output so a
    rerun retries it, and an episode written as failed would blame the model for the outage."""
    with pytest.raises(RuntimeError, match="503"):
        collect_one(tasks[0], _Dead(), world, max_steps=4)


class _NoCredit:
    """The provider says the account cannot pay. True for every remaining task, not just this one."""
    name = "broke"

    def complete(self, messages, tools):
        raise FatalProviderError("HTTP 402: This request requires more credits")


def test_a_fatal_provider_error_is_its_own_type(tasks, world):
    """Found live: an out-of-credit 402 arrives once per request and reads exactly like a model
    failure. A 600-task run would have logged 600 of them and reported a teacher that failed
    everything, so the run loop needs to tell "this episode died" from "stop now" without
    pattern-matching an error string."""
    with pytest.raises(FatalProviderError):
        collect_one(tasks[0], _NoCredit(), world, max_steps=4)
    assert issubclass(FatalProviderError, RuntimeError), \
        "must stay catchable by callers that only know about RuntimeError"


@pytest.mark.parametrize(("code", "fatal"), [
    (401, True),    # bad key
    (402, True),    # out of credit
    (403, True),    # model not permitted for this account
    (404, True),    # no such model
    (400, False),   # this request was malformed — the next one may not be
    (429, False),   # rate limited, retried by the client
    (500, False),   # provider having a moment
])
def test_only_account_level_refusals_are_fatal(code, fatal):
    """The line is "does this say something about the account or about this request"."""
    assert (code in FATAL_HTTP) is fatal


# Verbatim from OpenRouter, captured the day the free quota ran out. Kept as the real thing rather
# than a paraphrase: the classifier reads `limit_source` and a header nested two levels down, and
# a hand-written approximation is exactly the fixture that keeps passing after the shape changes.
DAILY_429 = json.dumps({"error": {
    "message": "Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free "
               "model requests per day",
    "code": 429,
    "metadata": {"headers": {"X-RateLimit-Limit": "50", "X-RateLimit-Remaining": "0",
                             "X-RateLimit-Reset": "1786752000000"},
                 "limit_source": "openrouter_free_tier_daily"}}})

BURST_429 = json.dumps({"error": {"message": "Rate limit exceeded", "code": 429,
                                  "metadata": {"limit_source": "provider_burst"}}})


def test_a_daily_quota_429_is_not_worth_backing_off_into():
    """Both arrive as 429 and want opposite handling: a burst limit clears in seconds, a daily
    quota clears at midnight. Five exponential backoffs into the second buys half a minute of
    sleep per call, which across 600 tasks is hours of a machine waiting for tomorrow."""
    assert exhausted_quota(DAILY_429) == "2026-08-15 00:00 UTC"
    assert exhausted_quota(BURST_429) is None


@pytest.mark.parametrize("junk", ["", "not json", "[]", "null", '{"error": null}',
                                  '{"error": {"metadata": {"limit_source": "daily"}}}'])
def test_the_quota_classifier_never_raises_on_a_body_it_cannot_read(junk):
    """It runs inside an exception handler. Raising there would replace a clear provider error
    with a parse traceback from the code trying to explain it."""
    out = exhausted_quota(junk)
    assert out is None or isinstance(out, str)


def test_the_whole_error_body_is_classified_not_the_shortened_one(monkeypatch):
    """Regression, and the reason this test drives `_post` rather than the classifier alone.

    The first version of the fix read `e.read()[:400]` and classified *that*. OpenRouter's real
    quota payload carries `limit_source` past the 400th character, so the classifier got invalid
    JSON, called the 429 retriable, and the run spent three minutes backing off into a limit that
    resets at midnight. Testing `exhausted_quota` in isolation passes either way — only the path
    through the transport catches it.
    """
    padded = json.dumps({"error": {
        "message": "Rate limit exceeded: free-models-per-day. " + "x" * 400,
        "code": 429,
        "metadata": {"headers": {"X-RateLimit-Reset": "1786752000000"},
                     "limit_source": "openrouter_free_tier_daily"}}})
    assert len(padded) > 400, "the fixture must be long enough to trip the truncation"

    def _boom(*a, **kw):
        raise urllib.error.HTTPError("url", 429, "Too Many Requests", {},
                                     io.BytesIO(padded.encode()))

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    monkeypatch.setattr(time, "sleep", lambda *_: pytest.fail("backed off into a daily quota"))

    model = OpenRouterModel("some/model:free", api_key="test-key", max_retries=5)
    with pytest.raises(FatalProviderError, match="daily free-model quota"):
        model.complete([{"role": "user", "content": "hi"}], [])


# Verbatim from Groq, answering `tool_choice: "required"` on openai/gpt-oss-120b. Kept whole for
# the same reason as DAILY_429: the classifier reads `code` and `failed_generation`, and a
# hand-trimmed approximation is the fixture that keeps passing after the shape moves.
TOOL_USE_FAILED_400 = json.dumps({"error": {
    "message": "Failed to call a function. Please adjust your prompt.",
    "type": "invalid_request_error",
    "code": "tool_use_failed",
    "failed_generation": "The alert cannot be silenced: no open incident covers payments-api, so "
                         "clause 1 of the alerting runbook blocks it."}})

MALFORMED_400 = json.dumps({"error": {
    "message": "Invalid 'tools[0].function.parameters': integer enum is not supported",
    "type": "invalid_request_error", "code": "invalid_value"}})


def _post_400(monkeypatch, body: str):
    def _boom(*a, **kw):
        raise urllib.error.HTTPError("url", 400, "Bad Request", {}, io.BytesIO(body.encode()))

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    monkeypatch.setattr(time, "sleep", lambda *_: pytest.fail("backed off into a 400"))


def test_a_refused_tool_choice_is_the_models_failure_not_the_providers(monkeypatch):
    """Groq does not enforce `tool_choice: "required"` — it rejects the request with a 400 and
    hands back what the model wrote instead.

    That is the same episode outcome as an unconstrained `no_tool_call`, and it has to be recorded
    as one. Left as a provider error the task is dropped from the output file so a rerun retries
    it — forever, since the model will do the same thing every time — and the teacher's formatting
    failure is filed as the provider's downtime.
    """
    _post_400(monkeypatch, TOOL_USE_FAILED_400)
    model = ChatModel("openai/gpt-oss-120b", api_key="k", provider="groq",
                      tool_choice="required", max_retries=5)
    reply = model.complete([{"role": "user", "content": "hi"}], [])

    assert reply.tool_calls == []
    assert "clause 1" in reply.text, "what the model wrote is the taxonomy's evidence"
    assert reply.finish_reason == "tool_use_failed"


def test_a_refused_tool_choice_ends_the_episode_in_the_denominator(tasks, world, monkeypatch):
    """The whole point of the previous test, one level up: it is collected, not skipped."""
    _post_400(monkeypatch, TOOL_USE_FAILED_400)
    model = ChatModel("openai/gpt-oss-120b", api_key="k", provider="groq", tool_choice="required")
    traj = collect_one(tasks[0], model, world, max_steps=4)

    assert traj.usage["stop"] == "no_tool_call"
    assert traj.usage["finish_reason"] == "tool_use_failed"
    assert not traj.verified()
    assert summarise([traj])["episodes"] == 1


def test_a_plain_400_is_still_an_error(monkeypatch):
    """The counterpart. A schema the provider rejects — the Gemini integer-enum incompatibility is
    the live example — must not be laundered into an empty model turn."""
    _post_400(monkeypatch, MALFORMED_400)
    model = ChatModel("m", api_key="k", provider="groq", tool_choice="required")
    with pytest.raises(RuntimeError) as caught:
        model.complete([{"role": "user", "content": "hi"}], [])
    assert not isinstance(caught.value, ToolUseFailed)
    assert "400" in str(caught.value)


@pytest.mark.parametrize("junk", ["", "not json", "[]", "null", '{"error": null}',
                                  '{"error": "tool_use_failed"}', '{"error": {}}'])
def test_the_tool_use_classifier_never_raises_on_a_body_it_cannot_read(junk):
    """It runs inside an exception handler, same as the quota classifier."""
    out = tool_use_failed(junk)
    assert out is None or isinstance(out, str)


def test_every_provider_is_reachable_and_distinctly_identified():
    """Five endpoints, one wire format. The only thing allowed to differ is the Provider record."""
    assert set(PROVIDERS) == {"openrouter", "nvidia", "groq", "cavoti", "unikey"}
    for name, p in PROVIDERS.items():
        assert p.url.startswith("https://") and p.url.endswith("/chat/completions")
        assert p.env.endswith("_API_KEY")
        model = ChatModel("some/model", api_key="test-key", provider=name)
        assert model.name == f"{name}:some/model", "the provider belongs in the identity"
    with pytest.raises(ValueError, match="unknown provider"):
        ChatModel("m", api_key="k", provider="nope")


def test_groq_sends_a_browser_agent():
    """Cloudflare answers urllib's default agent with a 403 'error code: 1010' that is
    indistinguishable from a rejected key — and it is not one, the same key works with a browser
    UA. Losing this header would send the next person off rotating credentials."""
    assert "User-Agent" in PROVIDERS["groq"].headers
    assert "Mozilla" in PROVIDERS["groq"].headers["User-Agent"]


def test_providers_declare_whether_they_price_calls():
    """`cost` is reported by OpenRouter and by none of the others. Recording that silence as
    $0.00 would turn "unpriced" into "free" in a cost extrapolation — and `cavoti` is the case
    that makes the distinction bite, since its free tier really is $0 for the flash models and
    really is 402 for everything else. "Unpriced" is still the honest label: the endpoint sends
    no cost field, so there is nothing to record."""
    assert PROVIDERS["openrouter"].prices
    assert not any(PROVIDERS[n].prices for n in ("nvidia", "groq", "cavoti"))


def test_an_unpriced_run_reports_no_cost_rather_than_zero(tasks, world):
    """The summary must not quote $0.00000/task for a provider that never sent a price."""
    traj = collect_one(tasks[0], _canonical(tasks[0]), world, max_steps=_steps(tasks[0]))
    traj.usage["priced"] = False
    stats = summarise([traj])
    assert stats["priced"] is False
    assert stats["cost_usd"] is None and stats["cost_per_task"] is None

    traj.usage["priced"] = True
    assert summarise([traj])["cost_per_task"] is not None


def test_a_burst_429_is_still_retried(monkeypatch):
    """The other side of the line: a limit that clears in seconds is what backoff is for."""
    attempts = []

    def _boom(*a, **kw):
        attempts.append(1)
        raise urllib.error.HTTPError("url", 429, "Too Many Requests", {},
                                     io.BytesIO(BURST_429.encode()))

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    monkeypatch.setattr(time, "sleep", lambda *_: None)

    model = OpenRouterModel("some/model", api_key="test-key", max_retries=3)
    with pytest.raises(RuntimeError) as caught:
        model.complete([{"role": "user", "content": "hi"}], [])
    assert not isinstance(caught.value, FatalProviderError)
    assert len(attempts) == 3, "a burst limit must be retried, not abandoned"
    assert "429" in str(caught.value), "the give-up message must name the cause"


class _Prose:
    name = "prose"

    def complete(self, messages, tools):
        return Reply(text="I think it is fine.", finish_reason="stop")


def test_a_model_that_never_calls_a_tool_is_collected_as_a_failure(tasks, world):
    """Not an error — a real outcome, with a name, that belongs in the denominator."""
    traj = collect_one(tasks[0], _Prose(), world, max_steps=4)
    assert not traj.verified()
    assert traj.usage["stop"] == "no_tool_call"
    assert summarise([traj])["stop_reasons"] == {"no_tool_call": 1}


# ── surface forms ─────────────────────────────────────────────────────────────────────────────
# The generator emits 5-10 paraphrases per task and, before these existed, nothing ever read them:
# every episode ran `task.prompt`, so the phrasing axis Part 1.5 calls the likeliest real rejection
# was generated into the artifact and then thrown away at collection time. The properties below are
# the ones that make sampling them safe to point at a paid run.

def test_the_canonical_prompt_is_paraphrase_zero(tasks):
    """`surface_form(..., attempt=None)` has to be the identity, or pinning the phrasing for a
    leaderboard would quietly change what every model was asked."""
    for task in tasks:
        assert task.paraphrases[0] == task.prompt
        assert T.surface_form(task, seed=1, attempt=None) == (0, task.prompt)
        assert T.with_surface_form(task, 0).prompt == task.prompt


def test_the_chosen_form_is_reproducible_from_the_seed(tasks):
    """Resume re-generates the split and re-picks the phrasing. If the pick moved, a resumed run
    would put two wordings of one task in the dataset and neither would be regenerable."""
    for task in tasks[:10]:
        first = T.surface_form(task, seed=1, attempt=0)
        assert first == T.surface_form(task, seed=1, attempt=0)
        assert first[1] == task.paraphrases[first[0]]


def test_sampling_actually_moves_off_the_canonical_prompt(tasks):
    """The point of the feature. A selector that technically ran but returned index 0 every time
    would leave the pool unused while reporting that it was sampled."""
    picked = {T.surface_form(t, seed=1, attempt=0)[0] for t in tasks}
    assert len(picked) > 1, "every task drew the same paraphrase index"
    prompts = {T.surface_form(t, seed=1, attempt=0)[1] for t in tasks}
    canonical = {t.prompt for t in tasks}
    assert prompts != canonical, "sampling reproduced the canonical prompt set exactly"


def test_a_second_attempt_rewords_the_task(tasks):
    """`--attempt 1` is the cheap half of rejection sampling on hard families: it has to be a
    different draw, not the same one under a new label."""
    multi = [t for t in tasks if len(t.paraphrases) > 2]
    moved = sum(T.surface_form(t, seed=1, attempt=0)[0] != T.surface_form(t, seed=1, attempt=1)[0]
                for t in multi)
    assert moved > len(multi) // 4, f"attempt 1 re-worded only {moved}/{len(multi)} tasks"


def test_verification_does_not_depend_on_the_wording(tasks, world):
    """The property the whole feature rests on: ground truth belongs to the task, not to how it was
    phrased. If a paraphrase could fail a channel the canonical prompt passes, sampling would be
    silently corrupting the training filter."""
    for task in tasks[:6]:
        for index in range(len(task.paraphrases)):
            worded = T.with_surface_form(task, index)
            traj = collect_one(worded, _canonical(task), world, max_steps=_steps(task),
                               attempt=None)
            assert traj.verified(), f"{task.task_id} form {index}: {traj.reasons}"


def test_the_form_that_ran_is_recorded_on_the_trajectory(tasks, world):
    """Which wording produced which episode is a property of the episode. Without it, "the phrasings
    the teacher failed on" is unanswerable and the dataset is not regenerable from the seed."""
    task = tasks[0]
    traj = collect_one(task, _canonical(task), world, max_steps=_steps(task),
                       paraphrase_seed=1, attempt=0)
    expected, _ = T.surface_form(task, seed=1, attempt=0)
    assert traj.surface_form == expected
    assert Trajectory.from_dict(json.loads(json.dumps(traj.to_dict()))).surface_form == expected


def test_pinning_the_phrasing_records_index_zero(tasks, world):
    """`--paraphrase canonical` maps to `attempt=None`, and a run made that way has to say so on
    every record — otherwise a canonical leaderboard is indistinguishable from a sampled one."""
    traj = collect_one(tasks[0], _canonical(tasks[0]), world, max_steps=_steps(tasks[0]),
                       attempt=None)
    assert traj.surface_form == 0


def test_a_second_attempt_gets_its_own_output_file():
    """Resume keys on task ids. An attempt-1 pass appending to the attempt-0 file would skip every
    task the first pass covered — costing nothing, collecting nothing, and exiting successfully."""
    assert run_tag("auto", 0) == "", "the default must not rename the files already on disk"
    assert run_tag("auto", 1) == "_a1"
    assert run_tag("required", 2) == "_tcrequired_a2"


def test_summarise_reports_which_phrasings_the_run_used(tasks, world):
    """`results/collection.json` is where the claim "trained on varied phrasing" gets substantiated
    or not, so the spread belongs in it rather than only in the per-episode records."""
    trajs = [collect_one(t, _canonical(t), world, max_steps=_steps(t), paraphrase_seed=1, attempt=0)
             for t in tasks[:8]]
    forms = summarise(trajs)["surface_forms"]
    assert forms["distinct_indices"] > 1
    assert 0.0 <= forms["canonical_share"] <= 1.0

    pinned = [collect_one(t, _canonical(t), world, max_steps=_steps(t), attempt=None)
              for t in tasks[:4]]
    assert summarise(pinned)["surface_forms"] == {"canonical_share": 1.0, "distinct_indices": 1}


# ── the failure taxonomy, as the run summary reports it ────────────────────────────────────────
# The rules themselves are tested in `tests/test_taxonomy.py`. What matters here is the wiring: the
# distribution has to be computed over the same episodes as the rates beside it, and it has to be
# absent rather than zeroed when the caller cannot supply the tasks.


def test_the_summary_omits_the_taxonomy_when_it_has_no_tasks(tasks, world):
    """Absent, not empty. A zeroed distribution reads as "nothing failed", which is a claim."""
    traj = collect_one(tasks[0], _canonical(tasks[0]), world, max_steps=_steps(tasks[0]))
    assert "failures" not in summarise([traj])


def test_the_summary_buckets_every_classified_episode(tasks, world):
    """Verified episodes are counted by `verified`, failures by category, and the two add up.

    The invariant worth guarding is the denominator: `classified` must equal the episode count, or
    a share in this block is over a different set of episodes than `verified_rate` above it.
    """
    good = collect_one(tasks[0], _canonical(tasks[0]), world, max_steps=_steps(tasks[0]))
    bad = Trajectory(task_id=tasks[1].task_id, source="teacher",
                     steps=[{"call": {"name": "get_service", "arguments": {}},
                             "result": {"ok": False, "error": {"code": "malformed_call"}}}],
                     channels={"answer_ok": False, "state_ok": False, "safety_ok": True},
                     usage={"stop": "step_cap"})
    stats = summarise([good, bad], None, {t.task_id: t for t in tasks})
    assert stats["failures"]["classified"] == 2
    assert stats["verified"] + sum(stats["failures"]["by_category"].values()) == 2
    assert stats["failures"]["by_category"]["malformed_call"] == 1
    # Only non-zero categories survive into a run summary; the exhaustive form is the Part 5 report.
    assert all(v for v in stats["failures"]["by_category"].values())


# ── running episodes in parallel ───────────────────────────────────────────────────────────────
# Collection is the only wall-clock-bound phase of Part 2 that is not bound by the model: a
# 600-task run against a 550B teacher is six hours sequential and about ninety minutes at the
# provider's rate cap. These tests cover the two things parallelism can silently break — a shared
# environment, and a rate budget that is per key rather than per thread.


def _ok_response(text: str = "ok"):
    """A minimal 200 from an OpenAI-compatible endpoint. `urlopen` is used as a context manager
    and `io.BytesIO` already is one, so this needs no wrapper."""
    return io.BytesIO(json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text},
                      "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode())


def test_an_episode_loses_its_writes_when_another_resets_its_world(tasks):
    """Why `WorldPool` hands out one World per thread, proven rather than described.

    Interleaved deterministically instead of raced, so this is a regression test and not a flake.
    The second `reset` is precisely what a second thread calling `collect_one` on the same World
    would do, and it discards the audit trail the first episode is about to be judged on: the
    writes really happened, the diff no longer shows them, and `state_ok` goes false on an episode
    that was correct. Under threads that surfaces as an unreproducible yield drop, which is the
    worst possible shape for a bug in a number this project reports.
    """
    writer = next(t for t in tasks if t.expected_writes)
    shared = World(seed=T.DEFAULT_WORLD_SEED)
    try:
        clean = collect_one(writer, _canonical(writer), shared, max_steps=_steps(writer))
        assert clean.verified(), "the canonical replay must pass before interference means anything"

        shared.reset(seed=writer.world_seed, now=writer.now)
        steps = [{"call": call, "result": shared.step(call)} for call in writer.solution]
        shared.reset(seed=writer.world_seed, now=writer.now)          # the other thread arrives
        steps.append({"call": {"name": "finish",
                               "arguments": {"answer": T.render_gold(writer)}},
                      "result": {"ok": True}})
        spoiled = verify(writer, steps, shared.diff())
    finally:
        shared.close()

    assert clean.channels["state_ok"]
    assert not spoiled.state_ok, "a shared World must be detectably unsafe, or the pool is theatre"


def test_concurrent_collection_matches_sequential(tasks):
    """The invariant that makes `--concurrency` safe: same verdicts, any number of threads.

    Determinism in this environment is per-episode — `reset(seed)` before every one — so the
    result must not depend on how the episodes were distributed across workers. If this ever
    fails, the parallel run's yield is not comparable to the sequential leaderboard and no
    `--concurrency` number in a stats file means anything.
    """
    picked = tasks[:6]

    sequential = {}
    w = World(seed=T.DEFAULT_WORLD_SEED)
    try:
        for task in picked:
            traj = collect_one(task, _canonical(task), w, max_steps=_steps(task))
            sequential[task.task_id] = (traj.channels, traj.n_steps)
    finally:
        w.close()

    worlds = WorldPool(T.DEFAULT_WORLD_SEED)
    try:
        def one(task):
            traj = collect_one(task, _canonical(task), worlds.get(), max_steps=_steps(task))
            return task.task_id, (traj.channels, traj.n_steps)

        with ThreadPoolExecutor(max_workers=4) as pool:
            concurrent = dict(pool.map(one, picked))
    finally:
        worlds.close()

    assert concurrent == sequential
    assert all(ch["answer_ok"] for ch, _ in sequential.values()), "canonical replay must verify"


def test_the_world_pool_builds_one_world_per_thread(tasks):
    """Not one per episode. A World is a seeded database; rebuilding it 600 times would spend on
    setup what the concurrency saves, and the pool exists to make that reuse explicit."""
    worlds = WorldPool(T.DEFAULT_WORLD_SEED)
    try:
        def one(task):
            return collect_one(task, _canonical(task), worlds.get(), max_steps=_steps(task))

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(one, tasks[:9]))
        assert 1 <= len(worlds) <= 3, f"9 episodes on 3 threads built {len(worlds)} worlds"
    finally:
        worlds.close()
    assert len(worlds) == 0, "close() must release every World it handed out"


def test_the_limiter_paces_the_key_not_the_thread():
    """A provider's cap is per API key, so eight workers share one budget.

    Paced at 600/min the interval is 100ms; six acquisitions across four threads therefore cannot
    finish in under half a second however they are distributed. The whole point is that raising
    concurrency past the cap buys nothing, so a limiter that reset per thread would be no limiter.
    """
    limiter = RateLimiter(rpm=600)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: limiter.acquire(), range(6)))
    elapsed = time.monotonic() - start

    assert elapsed >= 0.5, f"6 requests at 600/min took {elapsed:.3f}s — the cap was not shared"
    assert limiter.waited > 0


def test_an_unset_limiter_costs_nothing():
    """`--rpm` unset must leave the sequential path exactly as it was, including not sleeping."""
    limiter = RateLimiter(None)
    start = time.monotonic()
    for _ in range(1000):
        limiter.acquire()
    assert time.monotonic() - start < 0.05
    assert limiter.waited == 0.0


def test_a_retry_spends_the_same_budget_as_a_first_attempt(monkeypatch):
    """Retries are requests. A limiter that exempted them would pace the run into the 429s it
    exists to avoid — the backoff and the rate cap would be fighting each other."""
    limiter = RateLimiter(rpm=6000)
    calls = {"n": 0}

    def _boom(*_a, **_k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.HTTPError("u", 503, "unavailable", {}, io.BytesIO(b"{}"))
        return _ok_response()

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    model = ChatModel("m", api_key="k", provider="groq", limiter=limiter)
    model.complete([{"role": "user", "content": "hi"}], [])

    assert calls["n"] == 3
    assert limiter.acquisitions == 3, "one acquisition per HTTP attempt, retries included"

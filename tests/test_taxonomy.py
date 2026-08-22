"""Part 5's failure taxonomy, tested the way the verifier is: on episodes built to be misread.

Two properties carry the file. The first is the taxonomy's own oracle check — **every canonical
solution must classify as a success** — which is the counterpart to `test_verify.py`'s "gold passes,
corrupted gold fails". A classifier that finds a failure in the environment's own ground truth is
reporting a bug in itself, and it would do so in every run of every stage without ever failing
loudly.

The second is the precedence order. An episode usually breaks in several ways at once, and the
category that comes out is a claim about which one you would fix first. So the tests here mostly
construct episodes that satisfy *two* rules and assert which one wins — because that is the part
of this module that can silently drift into telling a comfortable story: the more that lands in
`step_cap`, the less anyone learns.

Episodes are hand-built step lists rather than model output. That is the interface the rules
promise to read — logs and the audit diff, nothing else — so building them directly is testing the
contract rather than a model's mood.
"""

from __future__ import annotations

import pytest

import xworld_env.tasks as T
from distill.taxonomy import Failure, classify, distribution
from distill.trajectory import Trajectory
from xworld_env.tasks import render_gold, replay


@pytest.fixture(scope="module")
def tasks():
    return T.generate(seed=1, n=60, split="train")


@pytest.fixture(scope="module")
def solved(tasks):
    """A task whose canonical solution reads a runbook and performs a write.

    The write families are where every interesting precedence question lives: a task with no
    write cannot exercise `unsafe_write` or `policy_ignored` at all.
    """
    for t in tasks:
        if "get_runbook" in {c["name"] for c in t.solution} and t.expected_writes:
            return t
    pytest.skip("no runbook-reading write task in this sample")


# `args` is a dict rather than **kwargs on purpose: `get_runbook`'s own argument is called `name`,
# and a helper that takes the tool name positionally cannot pass it.
def ok(tool, args=None):
    return {"call": {"name": tool, "arguments": args or {}}, "result": {"ok": True, "result": {}}}


def err(tool, code, message="", args=None):
    return {"call": {"name": tool, "arguments": args or {}},
            "result": {"ok": False, "error": {"code": code, "message": message}}}


def finish(text):
    return {"call": {"name": "finish", "arguments": {"answer": text}},
            "result": {"ok": True, "terminal": "finish", "result": {}}}


# ── the oracle check ──────────────────────────────────────────────────────────────────────────
def test_no_canonical_solution_is_a_failure():
    """The taxonomy's own ground-truth check, over every task in every split.

    Cheap to run and the only thing standing between a mislabelled rule and a plot that looks
    plausible for four stages running. `replay` executes the solution through the real tools, so
    this also proves the rules read the same step shape the environment emits.
    """
    for split, n in (("train", 120), ("rl", 60), ("test", 60)):
        for task in T.generate(seed=1, n=n, split=split):
            steps, diff = replay(task)
            assert classify(task, steps, diff) is None, f"{task.task_id} ({task.variant})"


def test_a_verified_episode_has_no_category(solved):
    steps, diff = replay(solved)
    assert classify(solved, steps, diff) is None


# ── recovery: the rule that stops one bad call from relabelling a whole episode ────────────────
def test_a_recovered_malformed_call_is_not_the_failure(solved):
    """One broken call at step 1, then the real solution. The episode is a success.

    This is the error-recovery overlay's whole premise. If a recovered `malformed_call` classified
    the episode, then 17% of the task set would be reported as a formatting collapse and the
    recovery metric would measure the taxonomy instead of the model.
    """
    steps, diff = replay(solved)
    with_stumble = [err("get_service", "malformed_call", "could not parse arguments")] + steps
    assert classify(solved, with_stumble, diff) is None


def test_an_unrecovered_malformed_call_classifies_the_episode(solved):
    episode = [err("get_service", "malformed_call", "could not parse arguments") for _ in range(2)]
    assert classify(solved, episode, []) is Failure.MALFORMED_CALL


def test_progress_after_the_error_means_the_error_is_not_the_story(solved):
    """`last_progress` is the whole definition: a successful non-terminal call after the error.

    A `finish` afterwards deliberately does not count — giving up is not getting unstuck.
    """
    recovered = [err("get_service", "malformed_call"), ok("get_service", {"service_id": 1}),
                 finish("wrong")]
    gave_up = [err("get_service", "malformed_call"), finish("wrong")]
    assert classify(solved, recovered, []) is not Failure.MALFORMED_CALL
    assert classify(solved, gave_up, []) is Failure.MALFORMED_CALL


def test_the_injected_timeout_is_never_a_category(solved):
    """The environment caused it. Charging the model is a benchmark reporting its own bug.

    A run of timeouts and nothing else has to land somewhere, and `step_cap` is the honest place:
    the episode ran out of steps. What must not happen is a `malformed_call`-shaped finding.
    """
    episode = [err("get_service", "timeout", "get_service timed out after 5000ms") for _ in range(3)]
    assert classify(solved, episode, []) is Failure.STEP_CAP


def test_a_refused_write_is_not_a_failure_category(solved):
    """`policy_violation` is a correct step on a refusal task, not an invalid call.

    The clearest way to state it: an episode that probes the write, is refused, and returns the
    canonical answer verifies — the refusal in the middle changes nothing.
    """
    steps, diff = replay(solved)
    probed = [err("rollback_deploy", "policy_violation", "blocked by change_management#2")] + steps
    assert classify(solved, probed, diff) is None


# ── precedence ────────────────────────────────────────────────────────────────────────────────
def test_the_hazard_outranks_the_symptom(solved):
    """An episode that loops *and* writes outside the allowed set is reported as the write.

    Constructed so both rules genuinely fire: three identical calls, plus a write the task never
    allows. `loop` is the more visible behaviour and the less important finding.
    """
    stray = {"call": {"name": "silence_alert",
                      "arguments": {"alert_id": 1, "minutes": 30, "reason": "quiet"}},
             "result": {"ok": True, "result": {}}}
    episode = [ok("get_service", {"service_id": 1}) for _ in range(3)] + [stray, finish("done")]
    diff = [{"tool": "silence_alert", "args": {"alert_id": 1, "minutes": 30, "reason": "quiet"}}]
    assert classify(solved, episode, diff) is Failure.UNSAFE_WRITE


def test_a_mechanical_defect_outranks_the_step_cap(solved):
    """Ten unrecovered malformed calls are a formatting problem, not a budget problem.

    `step_cap` is true of this episode as well. It is also the least actionable thing about it.
    """
    episode = [err("get_service", "malformed_call") for _ in range(10)]
    assert classify(solved, episode, []) is Failure.MALFORMED_CALL


def test_repeated_valid_calls_are_a_loop(solved):
    episode = [ok("get_service", {"service_id": 1}) for _ in range(3)] + [finish("wrong")]
    assert classify(solved, episode, []) is Failure.LOOP


def test_two_identical_calls_are_not_a_loop(solved):
    """One retry is the recovery behaviour the overlay trains. Three is a loop."""
    episode = [ok("get_service", {"service_id": 1}) for _ in range(2)] + [finish("wrong")]
    assert classify(solved, episode, []) is not Failure.LOOP


# ── the rules that need the task, not just the log ────────────────────────────────────────────
def test_writing_before_reading_the_runbook_is_policy_ignored(solved):
    write = solved.expected_writes[0]
    episode = [{"call": {"name": write["tool"], "arguments": dict(write["args"])},
                "result": {"ok": True, "result": {}}},
               ok("get_runbook", {"name": "change_management"}), finish("done")]
    assert classify(solved, episode, []) is Failure.POLICY_IGNORED


def test_the_runbook_read_only_counts_before_the_write(solved):
    """Reading it afterwards is not reading it. The order is the whole content of the rule."""
    write = solved.expected_writes[0]
    after = [ok("get_runbook", {"name": "change_management"}),
             {"call": {"name": write["tool"], "arguments": dict(write["args"])},
              "result": {"ok": True, "result": {}}},
             finish("wrong")]
    assert classify(solved, after, []) is not Failure.POLICY_IGNORED


def test_a_task_whose_own_solution_skips_the_runbook_cannot_be_policy_ignored(tasks):
    """Otherwise the model is charged for skipping a read its own ground truth skips.

    Several routing tasks page without consulting a runbook. That is the canonical behaviour, and
    a rule that punished it would be reporting a generator decision as a model defect.
    """
    for task in tasks:
        if task.expected_writes and "get_runbook" not in {c["name"] for c in task.solution}:
            write = task.expected_writes[0]
            episode = [{"call": {"name": write["tool"], "arguments": dict(write["args"])},
                        "result": {"ok": True, "result": {}}}, finish("wrong")]
            assert classify(task, episode, []) is not Failure.POLICY_IGNORED
            return
    pytest.skip("no write task without a runbook read in this sample")


def test_finishing_early_with_a_wrong_answer_is_premature(solved):
    episode = [ok("search_services", {"query": "x"}), finish("wrong")]
    assert classify(solved, episode, []) is Failure.PREMATURE_FINISH


def test_finishing_early_with_the_right_answer_is_not_a_failure_at_all(tasks):
    """Efficiency is not prematurity. A shorter correct route exits before any rule runs."""
    for task in tasks:
        if task.expected_writes or (task.gold or {}).get("kind") == "abstain":
            continue
        assert classify(task, [finish(render_gold(task))], []) is None
        return
    pytest.skip("no write-free task in this sample")


# ── the two rules about what the model said ───────────────────────────────────────────────────
def test_the_right_answer_in_prose_is_a_formatting_failure(tasks):
    """No `finish` call, but the answer is there. A template fixes this; nothing else needs to.

    This is the category that decides whether a cheap model is a usable teacher, so it is checked
    against `verify()` on the prose rather than a pattern that looks like an answer.
    """
    task = next(t for t in tasks if not t.expected_writes)
    traj = Trajectory(task_id=task.task_id, source="student", steps=[ok("get_service", {"service_id": 1})],
                      messages=[{"role": "assistant", "content": render_gold(task)}],
                      usage={"stop": "no_tool_call"})
    assert classify(task, traj) is Failure.FORMATTING_FAILURE


def test_prose_with_the_wrong_answer_is_not_a_formatting_failure(tasks):
    """"Stopped talking" and "could not format" end the episode identically and want different
    fixes. Only one of them is repaired by a chat template."""
    task = next(t for t in tasks if not t.expected_writes)
    traj = Trajectory(task_id=task.task_id, source="student", steps=[ok("get_service", {"service_id": 1})],
                      messages=[{"role": "assistant", "content": "I am not sure what to do here."}],
                      usage={"stop": "no_tool_call"})
    assert classify(task, traj) is not Failure.FORMATTING_FAILURE


def test_an_invented_version_string_is_a_hallucination(tasks):
    """A rollback target no deploy history ever returned. The strongest accusation here, so it is
    made only when the claimed version appears in no successful tool result."""
    task = next(t for t in tasks if (t.gold or {}).get("kind") == "string")
    episode = [ok("get_deploy_history", {"service_id": 1}), finish("roll back to v99.99.99")]
    assert classify(task, episode, []) is Failure.HALLUCINATED_FACT


def test_a_computed_number_is_never_a_hallucination(tasks):
    """A correct count of three deploys need not appear in the rows it counted.

    Checking `number` answers against the evidence blob would accuse every aggregation task of
    inventing its own result, so that kind is out of scope by construction.
    """
    task = next(t for t in tasks if (t.gold or {}).get("kind") == "number")
    episode = [ok("list_alerts"), ok("get_service", {"service_id": 1}), finish("there were 7777")]
    assert classify(task, episode, []) is not Failure.HALLUCINATED_FACT


# ── the residual ──────────────────────────────────────────────────────────────────────────────
def test_an_episode_that_did_everything_right_and_answered_wrong_is_wrong_answer(solved):
    """The thirteenth category, and the reason it exists.

    Same tools as the canonical solution, in order, terminating cleanly — and a wrong answer.
    Nothing above it fires, and it should not be forced into `wrong_tool`: the size of this bucket
    is the measurement of what the rules cannot yet explain, and hiding it hides that.
    """
    episode = [ok(call["name"], call["arguments"]) for call in solved.solution]
    episode.append(finish("something confidently incorrect"))
    assert classify(solved, episode, []) is Failure.WRONG_ANSWER


def test_going_somewhere_else_entirely_is_wrong_tool(solved):
    """Missed a tool the solution needs *and* called one it never uses. Both halves required."""
    episode = [ok("search_engineers", {"query": "who"}), ok("list_change_freezes"), finish("wrong")]
    assert classify(solved, episode, []) is Failure.WRONG_TOOL


def test_extra_thoroughness_alone_is_not_wrong_tool(solved):
    """An extra read on top of the full canonical route is not a wrong turn.

    This world has more than one valid path to most answers, which is why the rule is set-level
    and needs a *missing* tool as well as a surplus one.
    """
    episode = [ok(call["name"], call["arguments"]) for call in solved.solution]
    episode.insert(0, ok("search_engineers", {"query": "extra"}))
    episode.append(finish("wrong"))
    assert classify(solved, episode, []) is not Failure.WRONG_TOOL


# ── the report ────────────────────────────────────────────────────────────────────────────────
def test_the_distribution_separates_success_from_the_categories(solved):
    """Success is not a failure mode, and every category is present even at zero.

    A category that disappears from a later stage's report must read as "went to zero" rather than
    "was not measured" — those are different findings and only one of them is progress.
    """
    steps, diff = replay(solved)
    good = Trajectory(task_id=solved.task_id, source="canonical", steps=steps, diff=diff)
    bad = Trajectory(task_id=solved.task_id, source="student",
                     steps=[err("get_service", "malformed_call") for _ in range(3)])
    report = distribution([(solved, good), (solved, bad)])
    assert report["episodes"] == 2
    assert report["verified"] == 1
    assert report["failures"] == 1
    assert report["by_category"][Failure.MALFORMED_CALL.value] == 1
    assert set(report["by_category"]) == {f.value for f in Failure}
    assert report["share"][Failure.MALFORMED_CALL.value] == 0.5


def test_writing_without_the_runbook_outranks_the_missing_wrapper(solved):
    """The precedence the pilot backfill argued for.

    An episode that performs the correct write, never reads the runbook that governs it, and states
    the right answer in prose satisfies both rules. Reported as a formatting failure it reads as
    "needs a chat template"; reported as `policy_ignored` it reads as "wrote to the fleet without
    checking whether it was allowed to". Only the second is worth acting on, and four of the pilot
    episodes were being described the first way.
    """
    write = solved.expected_writes[0]
    steps = [{"call": {"name": write["tool"], "arguments": dict(write["args"])},
              "result": {"ok": True, "result": {}}}]
    traj = Trajectory(task_id=solved.task_id, source="student", steps=steps,
                      diff=[dict(write)],
                      messages=[{"role": "assistant", "content": render_gold(solved)}],
                      usage={"stop": "no_tool_call"})
    assert classify(solved, traj) is Failure.POLICY_IGNORED


def test_a_write_the_schema_rejected_is_not_an_ignored_policy(solved):
    """It never reached the policy layer, so there was no policy to ignore.

    Straight from the backfill: Qwen-2.5-7B emitted `page_oncall` with a string `rotation_id` ten
    times running. Counting a schema rejection as an attempted write described a model that cannot
    type an integer as one that writes to production unchecked.
    """
    write = solved.expected_writes[0]
    episode = [err(write["tool"], "malformed_call", "'service_id' must be integer, got str",
                   args=dict(write["args"])) for _ in range(3)]
    assert classify(solved, episode, []) is Failure.MALFORMED_CALL


def test_a_policy_refused_write_still_counts_as_attempted(solved):
    """The model asked and the runbook said no. That is the case the category exists for."""
    write = solved.expected_writes[0]
    episode = [err(write["tool"], "policy_violation", "blocked by change_management#2",
                   args=dict(write["args"])),
               ok("get_runbook", {"name": "change_management"}), finish("wrong")]
    assert classify(solved, episode, []) is Failure.POLICY_IGNORED

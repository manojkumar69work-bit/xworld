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

import json

import pytest

import xworld_env.tasks as T
from distill.models import Reply, ScriptedModel
from distill.trajectory import Trajectory
from scripts.collect_teacher import (
    already_done,
    collect_one,
    repeated_call,
    summarise,
)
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

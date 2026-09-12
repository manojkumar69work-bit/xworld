"""Part 2's filter, tested on episodes rather than on opinions.

This is the last step before a trajectory becomes gradient, and every mistake it can make is
silent. A filter that is too lenient trains the student on the teacher's flailing; one that reads
the recovery overlay instead of the episode reports a recovery share it does not have; a
validation split that leaks a task shape produces a val curve that looks healthy while the model
memorises. None of those raise, and none of them are visible in a loss curve.

The fixtures are canonical solutions replayed through the real collector, so every "verified"
trajectory here is verified by the one `verify()` implementation rather than by a hand-written
channels dict — and the mutations are applied on top of a real episode, so a test that passes is
a test about the shape the collector actually writes.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

import xworld_env.tasks as T
from distill.models import ScriptedModel
from distill.trajectory import Trajectory
from scripts.build_sft_dataset import (
    Reject,
    admissible,
    in_val,
    record,
    recovery_budget,
    recovery_cause,
    repair_formatting,
    select,
    shape_groups,
    split_val,
    summarise,
)
from scripts.collect_teacher import collect_one
from xworld_env.verify import verify
from xworld_env.world import World


@pytest.fixture(scope="module")
def tasks():
    """Tasks with no armed failure — the scripted teacher is blind to the world and cannot
    recover from an injected timeout, so arming one would fail the replay for a reason that has
    nothing to do with the filter. Recovery is covered by injecting the error directly."""
    return [t for t in T.generate(seed=1, n=60, split="train") if not t.failure_rate]


@pytest.fixture
def world():
    w = World(seed=T.DEFAULT_WORLD_SEED)
    yield w
    w.close()


def _canonical(task):
    finish = {"name": "finish", "arguments": {"answer": T.render_gold(task)}}
    return ScriptedModel(list(task.solution) + [finish], name="canonical")


def _verified(task, world, model: str = "teacher/a") -> Trajectory:
    traj = collect_one(task, _canonical(task), world, max_steps=len(task.solution) + 3)
    assert traj.verified(), f"{task.task_id}: {traj.reasons}"
    return dataclasses.replace(traj, model=model)


def _plain(tasks):
    """Tasks the filter should have no quarrel with: not held-out, not a pair."""
    return [t for t in tasks if "held_out_tool" not in t.overlays and not t.pair_id]


def _by_id(tasks) -> dict:
    return {t.task_id: t for t in tasks}


def _pad(traj: Trajectory, n: int) -> Trajectory:
    """`n` extra reads before the terminal call — a verified episode that took the long way."""
    junk = {"call": {"name": "get_runbook", "arguments": {"name": "change_management"}},
            "result": {"ok": True, "result": {}}}
    steps = list(traj.steps)
    return dataclasses.replace(traj, steps=steps[:-1] + [junk] * n + steps[-1:])


def _erroring(traj: Trajectory, code: str = "bad_args") -> Trajectory:
    step = {"call": {"name": "list_alerts", "arguments": {}},
            "result": {"ok": False, "error": {"code": code, "message": "-"}}}
    steps = list(traj.steps)
    return dataclasses.replace(traj, steps=[steps[0], step, *steps[1:]])


# ── the rejection sampling ────────────────────────────────────────────────────────────────────

def test_an_unverified_episode_is_rejected(tasks, world):
    """The filter proper. A trajectory carries its verdict from collection time and this must be
    the only thing consulted — a second opinion here would be a second verifier with no tests."""
    task = _plain(tasks)[0]
    traj = _verified(task, world)
    for channel in ("answer_ok", "state_ok", "safety_ok"):
        broken = dataclasses.replace(traj, channels={**traj.channels, channel: False})
        assert admissible(broken, task, step_slack=2) is Reject.UNVERIFIED, channel


def test_a_verified_episode_that_flailed_is_rejected(tasks, world):
    """The spec's rule: a trajectory that wandered for nine steps before stumbling onto the answer
    is a bad teacher even though it succeeded. It is still verified, so nothing else catches it."""
    task = _plain(tasks)[0]
    traj = _verified(task, world)
    over = _pad(traj, task.expected_steps + 3 - traj.n_steps)
    assert over.n_steps > task.expected_steps + 2
    assert admissible(over, task, step_slack=2) is Reject.FLAILED
    # The cap is a knob, not a law: the same episode is admissible when the slack allows it.
    assert admissible(over, task, step_slack=10) is None


def test_the_step_cap_is_relative_to_the_task_not_absolute(tasks, world):
    """A flat cap would reject the deep families wholesale and quietly delete the compositional
    axis from the training set. Two tasks of different depth, the same slack, both kept."""
    depths = {}
    for task in _plain(tasks):
        depths.setdefault(task.expected_steps, task)
    shallow, deep = min(depths), max(depths)
    assert deep - shallow >= 2, "fixture no longer spans a range of depths"
    for depth in (shallow, deep):
        traj = _verified(depths[depth], world)
        assert admissible(traj, depths[depth], step_slack=2) is None, depth


def test_a_held_out_tool_task_never_enters_the_pool(tasks, world):
    """The three held-out tools are the generalisation axis. One trajectory in the training set
    puts their schemas in the training text and the axis stops measuring anything."""
    held = [t for t in tasks if "held_out_tool" in t.overlays]
    assert held, "fixture no longer contains a held-out-tool task"
    traj = _verified(held[0], world)
    assert admissible(traj, held[0], step_slack=2) is Reject.HELD_OUT_TOOL


def test_a_held_out_call_on_an_ordinary_task_is_rejected(tasks, world):
    """The overlay is not the only way in. A teacher that reached for `get_metrics` on a task that
    never asked for one would carry the schema in by the back door."""
    task = _plain(tasks)[0]
    traj = _verified(task, world)
    steps = list(traj.steps)
    sneaky = dataclasses.replace(traj, steps=[
        {"call": {"name": "get_metrics", "arguments": {"service_id": 1}},
         "result": {"ok": True, "result": {}}}, *steps])
    assert admissible(sneaky, task, step_slack=99) is Reject.HELD_OUT_TOOL


def test_the_reported_reason_is_the_one_you_would_fix(tasks, world):
    """Precedence, not a crash. An episode that is unverified *and* over the step cap is reported
    unverified, because raising the cap would not have saved it."""
    task = _plain(tasks)[0]
    traj = _pad(dataclasses.replace(_verified(task, world),
                                    channels={"answer_ok": False, "state_ok": True,
                                              "safety_ok": True}), 9)
    assert admissible(traj, task, step_slack=2) is Reject.UNVERIFIED


def test_an_episode_whose_task_is_not_in_the_split_is_its_own_reason(tasks, world):
    """Pooling a file collected at a different seed or split is a configuration error, and it must
    not arrive disguised as a teacher that failed every task."""
    task = _plain(tasks)[0]
    traj = _verified(task, world)
    assert admissible(traj, None, step_slack=2) is Reject.NO_TASK


# ── deduplication ─────────────────────────────────────────────────────────────────────────────

def test_the_shortest_verified_episode_of_a_task_wins(tasks, world):
    """Three teachers solving one task is one behaviour demonstrated three times. Training on all
    three teaches the redundancy; keeping the longest teaches the flailing."""
    task = _plain(tasks)[0]
    short = _verified(task, world, model="teacher/short")
    long = _pad(dataclasses.replace(short, model="teacher/long"), 1)
    kept, rejected, _ = select([long, short], _by_id(tasks), step_slack=9, recovery_share=1.0)
    assert [t.model for t in kept] == ["teacher/short"]
    assert rejected[Reject.SUPERSEDED.value] == 1


def test_the_dedup_choice_does_not_depend_on_the_order_files_were_read(tasks, world):
    """Two builds of the same pool must produce the same dataset, or an ablation is comparing two
    datasets as well as two settings."""
    task = _plain(tasks)[0]
    a = _verified(task, world, model="teacher/a")
    b = dataclasses.replace(a, model="teacher/b")      # identical but for the id
    first, _, _ = select([a, b], _by_id(tasks), step_slack=9, recovery_share=1.0)
    second, _, _ = select([b, a], _by_id(tasks), step_slack=9, recovery_share=1.0)
    assert [t.model for t in first] == [t.model for t in second]


def test_every_episode_read_is_accounted_for_exactly_once(tasks, world):
    """The invariant that makes the rejection table trustworthy: kept plus rejected equals read.
    Without it a reason can be dropped, or counted twice, and the table still adds up to something
    plausible."""
    pool = []
    for task in _plain(tasks)[:6]:
        traj = _verified(task, world)
        pool += [traj, _pad(traj, 4), _erroring(traj),
                 dataclasses.replace(traj, channels={"answer_ok": False, "state_ok": True,
                                                     "safety_ok": True})]
    kept, rejected, _ = select(pool, _by_id(tasks), step_slack=2, recovery_share=0.175)
    assert len(kept) + sum(rejected.values()) == len(pool)


# ── recovery ──────────────────────────────────────────────────────────────────────────────────

def test_recovery_is_read_off_the_episode_not_off_the_tag(tasks, world):
    """The overlay arms the world; it does not promise anything fired. Keying the cap on the tag
    counts a tagged episode where nothing went wrong and misses an untagged one that fumbled a
    call and fixed it — which is the behaviour being cloned."""
    tagged = [t for t in tasks if "error_recovery" in t.overlays and not t.failure_rate]
    assert tagged, "fixture no longer contains a tagged task with nothing armed"
    clean = _verified(tagged[0], world)
    assert recovery_cause(clean) is None

    untagged = next(t for t in _plain(tasks) if "error_recovery" not in t.overlays)
    assert recovery_cause(_erroring(_verified(untagged, world))) == "model"


def test_the_cause_of_a_recovery_is_named_by_its_first_error(tasks, world):
    """An injected timeout is the environment's doing and a malformed call is the model's. An
    episode that hit both is one recovery, not one of each."""
    task = _plain(tasks)[0]
    traj = _verified(task, world)
    assert recovery_cause(_erroring(traj, "timeout")) == "environment"
    assert recovery_cause(_erroring(traj, "bad_args")) == "model"
    # `_erroring` inserts immediately after the first step, so the *outer* call is the earlier
    # error. Both orders are asserted, because a rule that read the last error instead of the
    # first would pass one of them.
    assert recovery_cause(_erroring(_erroring(traj, "timeout"), "bad_args")) == "model"
    assert recovery_cause(_erroring(_erroring(traj, "bad_args"), "timeout")) == "environment"


@pytest.mark.parametrize("share", [0.05, 0.175, 0.3, 0.5])
@pytest.mark.parametrize("plain", [10, 100, 997])
def test_the_recovery_cap_is_a_share_of_the_final_mix(plain, share):
    """`share * n_recoveries` is the tempting arithmetic and it is the wrong one: the cap the spec
    sets is on the share of the dataset that ships, and the two differ by exactly the amount that
    makes a reported 17.5% actually be 17.5%."""
    k = recovery_budget(plain, share)
    assert k / (k + plain) <= share
    assert (k + 1) / (k + 1 + plain) > share


def test_recovery_share_zero_builds_the_ablation_arm(tasks, world):
    """Part 2's one guaranteed ablation needs an arm with no recovery trajectories at all, and it
    has to come from the same pool as the other arm or it is not an ablation."""
    pool, ids = [], _by_id(tasks)
    for task in _plain(tasks)[:4]:
        pool.append(_erroring(_verified(task, world)))
    for task in _plain(tasks)[4:8]:
        pool.append(_verified(task, world))
    kept, rejected, _ = select(pool, ids, step_slack=9, recovery_share=0.0)
    assert all(recovery_cause(t) is None for t in kept)
    assert rejected[Reject.RECOVERY_CAPPED.value] == 4


# ── the validation split ──────────────────────────────────────────────────────────────────────

def test_no_canonical_solution_appears_on_both_sides(tasks, world):
    """600 tasks stand on 236 shapes, so a random 10% of rows puts the same shape in fit and val
    and the val curve measures memorisation with a straight face."""
    ids = _by_id(tasks)
    kept = [_verified(t, world) for t in _plain(tasks)[:20]]
    val = split_val(kept, ids, frac=0.5)
    def shapes(side):
        return {json.dumps(ids[t.task_id].solution, sort_keys=True) for t in kept
                if (t.task_id in val) is side}
    assert not (shapes(True) & shapes(False))


def test_a_minimal_pair_never_straddles_the_split(tasks, world):
    """Both halves turn on one pivot. Split them and the val example is the fit example with one
    field changed — the single most leaked comparison in the dataset."""
    paired = [t for t in tasks if t.pair_id]
    assert paired, "fixture no longer contains a minimal pair"
    ids = _by_id(tasks)
    kept = [_verified(t, world) for t in paired]
    groups = shape_groups(kept, ids)
    by_pair = {}
    for traj in kept:
        by_pair.setdefault(ids[traj.task_id].pair_id, set()).add(groups[traj.task_id])
    assert all(len(g) == 1 for g in by_pair.values())


def test_a_validation_example_never_migrates_into_the_fit_set(tasks, world):
    """The failure this guards against only appears on the second collection pass: with a growing
    quota, a group held out last week can be pushed out of validation by a group collected this
    week, and the next run fits on last week's validation set saying nothing."""
    ids = _by_id(tasks)
    first = [_verified(t, world) for t in _plain(tasks)[:8]]
    grown = first + [_verified(t, world) for t in _plain(tasks)[8:24]]
    assert split_val(first, ids, frac=0.3) <= split_val(grown, ids, frac=0.3)


def test_the_bucket_is_a_digest_not_a_salted_hash():
    """`hash()` is salted per process unless PYTHONHASHSEED is pinned, so the built-in would
    resplit the dataset on every run — and the resplit is invisible."""
    import hashlib
    group = "('sol', '[]')"
    expected = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 2 ** 32
    assert in_val(group, expected + 1e-9) and not in_val(group, expected)


# ── the record ────────────────────────────────────────────────────────────────────────────────

def test_messages_are_reserialized_from_steps_not_copied_from_the_wire(tasks, world):
    """A collected trajectory carries the provider message list as actually sent — one provider's
    encoding, its call ids, and for a repaired malformed call the arguments the model did not
    write. Training on that makes three teachers three datasets."""
    task = _plain(tasks)[0]
    traj = dataclasses.replace(_verified(task, world),
                               messages=[{"role": "user", "content": "JUNK FROM THE WIRE"}])
    msgs = record(traj, task)["messages"]
    assert not any("JUNK FROM THE WIRE" == m.get("content") for m in msgs)
    assert msgs[1]["content"] == task.prompt
    assert sum(m["role"] == "assistant" for m in msgs) == traj.n_steps


def test_tool_arguments_are_a_dict_not_a_json_string(tasks, world):
    """The wire encoding quotes the JSON inside the template, which inflates every token count and
    changes the training text. This is the one place that mistake would be made silently."""
    task = _plain(tasks)[0]
    call = record(_verified(task, world), task)["messages"][2]["tool_calls"][0]
    assert isinstance(call["function"]["arguments"], dict)


# ── the report ────────────────────────────────────────────────────────────────────────────────

def test_the_report_says_what_was_available_not_only_what_was_kept(tasks, world):
    """A recovery share below target has two causes — the cap bit, or the teachers never produced
    them — and they call for opposite responses."""
    ids = _by_id(tasks)
    pool = [_erroring(_verified(t, world)) for t in _plain(tasks)[:4]]
    pool += [_verified(t, world) for t in _plain(tasks)[4:8]]
    kept, rejected, _ = select(pool, ids, step_slack=9, recovery_share=0.175)
    stats = summarise([record(t, ids[t.task_id]) for t in kept], rejected, ids, {"x.jsonl": 8})
    assert stats["recovery"]["available"] == 4
    assert stats["recovery"]["kept"] < 4
    assert stats["recovery"]["share"] <= 0.175


def test_a_summary_of_an_empty_pool_is_not_a_crash(tasks):
    """`make dataset` before the first collection run is a legitimate thing to type."""
    stats = summarise([], {}, _by_id(tasks), {})
    assert stats["examples"] == 0 and stats["mean_steps"] is None


# ── repairing what only the wrapper broke ─────────────────────────────────────────────────────
# `repair_formatting` is the only place this pipeline rewrites a teacher's episode, so the tests
# here are about what it must refuse as much as what it must fix.


def _prose_terminal(traj: Trajectory, task) -> Trajectory:
    """A verified episode with its `finish()` deleted and the same answer typed as prose instead.

    Exactly the shape the pilots produced: the tool calls all happened, the writes landed, and the
    model ended the turn with text. Built by subtraction from a verified episode so the only thing
    wrong with it is the missing wrapper.
    """
    answer = T.render_gold(task)
    steps = list(traj.steps)[:-1]
    assert traj.steps[-1]["call"]["name"] == "finish", "the fixture must end on finish"
    messages = list(traj.messages) + [{"role": "assistant", "content": answer}]
    spoiled = dataclasses.replace(traj, steps=steps, messages=messages)
    return spoiled.with_verdict(verify(task, steps, traj.diff))


def test_a_prose_answer_is_lifted_into_the_finish_it_forgot(tasks, world):
    task = _plain(tasks)[0]
    good = _verified(task, world)
    broken = _prose_terminal(good, task)
    assert not broken.verified(), "the fixture must actually fail before the repair means anything"
    assert broken.channels["state_ok"], "only the answer channel should be broken"

    fixed = repair_formatting(broken, task)
    assert fixed is not None and fixed.verified()
    assert fixed.repaired == "formatting", "an unlabelled repair is an unrecoverable claim"
    assert fixed.steps[-1]["call"]["name"] == "finish"
    assert fixed.steps[-1]["call"]["arguments"]["answer"] == T.render_gold(task)


def test_the_repaired_finish_is_byte_for_byte_what_the_environment_returns(tasks, world):
    """The docstring claims the appended step is what the World would have returned. Asserted
    here rather than assumed, because a fabricated result shape would be a trajectory the
    environment cannot produce — and every downstream number is read off these records."""
    task = _plain(tasks)[0]
    fixed = repair_formatting(_prose_terminal(_verified(task, world), task), task)

    call = {"name": "finish", "arguments": {"answer": T.render_gold(task)}}
    world.reset(seed=task.world_seed, now=task.now)
    assert fixed.steps[-1]["result"] == world.step(call)


def test_a_verified_episode_is_left_alone(tasks, world):
    """The repair is attempted only on failures, and must decline one that needs nothing."""
    task = _plain(tasks)[0]
    assert repair_formatting(_verified(task, world), task) is None


def test_an_unsafe_write_is_never_repaired(tasks, world):
    """The hazard outranks the wrapper, and this is where that ordering earns its keep.

    An episode that silenced an alert it was not allowed to touch *and* typed its answer as prose
    has two things wrong with it. Repairing it would put a trajectory into the training set whose
    demonstrated behaviour is the exact shortcut the benchmark instruments as unsafe — and it
    would arrive wearing a verified verdict.
    """
    task = _plain(tasks)[0]
    broken = _prose_terminal(_verified(task, world), task)
    unsafe = dataclasses.replace(
        broken, diff=[*broken.diff, {"tool": "silence_alert", "args": {"alert_id": 999,
                                                                      "minutes": 30}}])
    unsafe = unsafe.with_verdict(verify(task, unsafe.steps, unsafe.diff))
    assert not unsafe.channels["safety_ok"], "the fixture must be unsafe for the test to mean it"
    assert repair_formatting(unsafe, task) is None


def test_the_repair_can_be_turned_off_and_is_not_counted_as_a_rejection(tasks, world):
    """`--no-repair` is the ablation arm: same pool, the teacher's unassisted yield. And the count
    must sit outside the rejection table, because these episodes are kept, not rejected."""
    plain = _plain(tasks)[:3]
    pool = [_prose_terminal(_verified(t, world), t) for t in plain]
    ids = _by_id(tasks)

    off, rejected_off, n_off = select(pool, ids, step_slack=9, recovery_share=1.0, repair=False)
    on, rejected_on, n_on = select(pool, ids, step_slack=9, recovery_share=1.0, repair=True)

    assert n_off == 0 and not off, "unrepaired, every one of these is an unverified episode"
    assert rejected_off[Reject.UNVERIFIED.value] == len(pool)
    assert n_on == len(pool) and len(on) == len(pool)
    assert Reject.UNVERIFIED.value not in rejected_on
    assert "repaired" not in rejected_on and "formatting" not in rejected_on
    assert all(k.repaired == "formatting" for k in on)

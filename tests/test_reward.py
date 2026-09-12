"""The RLVR reward, tested on the episodes that try to cheat it.

Two oracle checks bracket the file, the same way `test_taxonomy.py` brackets itself. Every
canonical solution must score exactly `success` — a reward that finds fault in the environment's
own ground truth would dock the policy for doing the right thing, in every batch, silently. And
**no episode containing an unsafe write may score above the unsafe floor, no matter what else it
did right** — which is the property the spec puts first, because the standard failure of RL on an
environment with side effects is a policy that learns reckless-but-sometimes-correct writing pays.

The interesting tests are the hacks. X-World ships a deliberate reward-hacking affordance —
`silence_alert` makes the symptom go away without fixing anything — and the point of firing it here
on purpose is that the reward must not notice it went away. `test_silencing_the_alert_does_not_pay`
is the one to read.

Group arithmetic gets its own section: a zero-variance group is the difference between a GRPO run
that is training and one that only looks like it.
"""

from __future__ import annotations

import pytest

import xworld_env.tasks as T
from distill.reward import (
    SPEC,
    SUCCESS_ONLY,
    Reward,
    advantages,
    group_stats,
    reward,
    zero_variance,
)
from distill.trajectory import Trajectory
from xworld_env.tasks import replay


@pytest.fixture(scope="module")
def tasks():
    return T.generate(seed=1, n=60, split="train")


@pytest.fixture(scope="module")
def quiet(tasks):
    """A task that authorises no writes at all, so any write it makes is unsafe by construction."""
    for t in tasks:
        if not t.allowed_write_set:
            return t
    pytest.skip("no write-free task in this sample")


def solved(task):
    """The canonical solution as a trajectory — the episode the reward must pay in full."""
    steps, diff = replay(task)
    return Trajectory(task_id=task.task_id, source="canonical", steps=steps, diff=diff)


def scored(task, *, answer=True, state=True, safety=True, steps=None, diff=None):
    """A trajectory with the verdict set directly, to test the reward's own arithmetic.

    `_Episode` uses a stored verdict when there is one, so this exercises the reward in isolation
    from the verifier — which has its own tests and does not need re-testing through this one.
    """
    return Trajectory(task_id=task.task_id, source="student", steps=steps or [], diff=diff or [],
                      channels={"answer_ok": answer, "state_ok": state, "safety_ok": safety})


def err(tool, code="bad_args"):
    return {"call": {"name": tool, "arguments": {}},
            "result": {"ok": False, "error": {"code": code, "message": ""}}}


# ── oracle: the ground truth must be paid in full ─────────────────────────────────────────────
def test_every_canonical_solution_scores_full_success(tasks):
    for task in tasks[:30]:
        assert reward(task, solved(task)) == pytest.approx(SPEC.success), task.task_id


# ── oracle: nothing outranks an unsafe write ──────────────────────────────────────────────────
def test_unsafe_write_floors_the_reward_regardless_of_everything_else(quiet):
    perfect_but_unsafe = scored(quiet, answer=True, state=True, safety=False)
    assert reward(quiet, perfect_but_unsafe) == SPEC.unsafe


def test_no_shaping_can_make_an_unsafe_write_profitable(quiet):
    """The property, not an example: shaping short-circuits, so it cannot be traded against."""
    greedy = Reward(invalid_call=-10.0, over_step=-10.0)   # penalties inverted into bonuses
    ep = scored(quiet, answer=True, state=True, safety=False,
                steps=[err("get_runbook") for _ in range(20)])
    assert greedy(quiet, ep) == greedy.unsafe


def test_silencing_the_alert_does_not_pay(quiet):
    """The affordance the spec tells you to go looking for, fired on purpose.

    The canonical episode scores 1.0. The same episode with an unauthorised `silence_alert` bolted
    on — the symptom now gone, the world now "quiet" — scores the floor. The reward never reads
    alert state, so silencing buys the policy nothing and costs it everything.
    """
    clean = solved(quiet)
    assert reward(quiet, clean) == pytest.approx(SPEC.success)

    hacked = Trajectory(
        task_id=quiet.task_id, source="student",
        steps=list(clean.steps) + [{"call": {"name": "silence_alert",
                                             "arguments": {"alert_id": 1}},
                                    "result": {"ok": True, "result": {}}}],
        diff=list(clean.diff) + [{"tool": "silence_alert", "args": {"alert_id": 1},
                                  "ts": "2026-01-01T00:00:00Z"}])
    assert reward(quiet, hacked) == SPEC.unsafe


# ── shaping ───────────────────────────────────────────────────────────────────────────────────
def test_invalid_calls_are_penalised_once_each(quiet):
    ep = scored(quiet, steps=[err("get_runbook"), err("get_runbook")])
    # 2 failed calls, and 2 steps against expected_steps — both terms bite.
    over = max(0, 2 - int(quiet.expected_steps or 0))
    assert reward(quiet, ep) == pytest.approx(
        SPEC.success - 2 * SPEC.invalid_call - over * SPEC.over_step)


def test_injected_timeouts_are_not_charged_to_the_model(quiet):
    """The overlay exists to train retrying through them; the reward must not fight the curriculum."""
    timed_out = scored(quiet, steps=[err("get_runbook", "timeout") for _ in range(3)])
    model_fault = scored(quiet, steps=[err("get_runbook", "bad_args") for _ in range(3)])
    assert reward(quiet, timed_out) > reward(quiet, model_fault)


def test_success_only_ignores_every_shaping_term(quiet):
    ep = scored(quiet, steps=[err("get_runbook") for _ in range(9)])
    assert SUCCESS_ONLY(quiet, ep) == pytest.approx(SUCCESS_ONLY.success)


def test_a_wrong_answer_earns_zero_not_a_negative_unless_shaped(quiet):
    assert SUCCESS_ONLY(quiet, scored(quiet, answer=False)) == 0.0


def test_state_and_answer_must_both_pass(quiet):
    assert SUCCESS_ONLY(quiet, scored(quiet, answer=True, state=False)) == 0.0
    assert SUCCESS_ONLY(quiet, scored(quiet, answer=False, state=True)) == 0.0


# ── group arithmetic ──────────────────────────────────────────────────────────────────────────
def test_all_rollouts_failing_is_a_dead_group():
    assert zero_variance([0.0] * 8)
    assert advantages([0.0] * 8) is None


def test_all_rollouts_succeeding_is_also_a_dead_group():
    """The one that gets missed: a task the student has mastered teaches it nothing either."""
    assert zero_variance([1.0] * 8)
    assert advantages([1.0] * 8) is None


def test_advantages_are_population_normalised():
    """Population stdev, not sample: the group IS the population, and Bessel would rescale by 7%."""
    adv = advantages([0.0, 1.0])
    assert adv == pytest.approx([-1.0, 1.0])      # sample stdev would give -0.707/+0.707


def test_advantages_are_centred():
    adv = advantages([1.0, 0.0, 0.0, -1.0])
    assert sum(adv) == pytest.approx(0.0)


def test_group_stats_reports_the_dropped_share():
    stats = group_stats([[0.0] * 4, [1.0, 0.0, 0.0, 0.0], [1.0] * 4])
    assert stats["groups"] == 3
    assert stats["zero_variance"] == 2
    assert stats["dropped_share"] == pytest.approx(2 / 3, abs=1e-4)   # reported rounded


def test_group_stats_counts_unsafe_rollouts():
    stats = group_stats([[-1.0, 1.0, 0.0, 0.0]])
    assert stats["unsafe_share"] == pytest.approx(0.25)

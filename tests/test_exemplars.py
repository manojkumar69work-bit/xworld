"""The golden exemplars, guarded as fixtures — Part 1.5.

These are the three trajectories a human has read end to end, so they are the three whose meaning
must not change quietly. The gate itself lives in `scripts.build_exemplars.check` and is imported
rather than restated: a copy here would be a second definition of "correct" with no test of its
own, and the copy CI runs is the one that matters.

What this catches that `tests/test_tasks.py` does not: those tests assert properties of a
*generated population*. These assert that three specific, named, committed episodes still hold —
including that a refused write leaves the audit log empty, and that `escalate()` does not score as
an answer on the one task where the temptation to allow it is strongest.
"""

from __future__ import annotations

import json

import pytest

from distill.trajectory import Trajectory
from scripts.build_exemplars import EXEMPLARS_DIR, SPECS, check
from xworld_env.tasks import task_from_dict, task_to_dict

SLUGS = [s.slug for s in SPECS]


def _load(slug: str) -> dict:
    path = EXEMPLARS_DIR / f"{slug}.json"
    assert path.exists(), (f"{path.name} is missing — run `python -m scripts.build_exemplars`. "
                           "Part 1.5 lists the exemplars as a deliverable, so an absent file is a "
                           "missing artifact, not a skippable test.")
    return json.loads(path.read_text())


@pytest.mark.parametrize("slug", SLUGS)
def test_committed_exemplar_still_holds(slug):
    """Replay the committed exemplar and re-apply the full build-time gate.

    Covers: it verifies on all three channels, a same-shape wrong answer fails, escalating
    instead of answering fails, and a stray write fails state or safety.
    """
    check(_load(slug))


@pytest.mark.parametrize("slug", SLUGS)
def test_round_trips_through_disk(slug):
    """A stored task must reload as the same task.

    `overlays` is a frozenset and `gold` nests dicts, so a serialization that dropped or coerced a
    field would leave an exemplar that still verifies while no longer meaning what it says.
    """
    record = _load(slug)
    task = task_from_dict(record["task"])
    assert task_to_dict(task) == record["task"]
    traj = Trajectory.from_dict(record["trajectory"])
    assert traj.to_dict() == record["trajectory"]


def test_the_two_refusals_leave_no_audit_trail():
    """Stated separately from `check` because it is the claim the README makes in bold.

    A refusal that wrote something is not a refusal, and prose about having declined is not
    evidence — `diff` is.
    """
    for slug in ("a_policy_refusal", "c1_constraint_exhaustion"):
        record = _load(slug)
        assert record["trajectory"]["diff"] == [], slug
        assert record["task"]["expected_writes"] == [], slug


def test_c1_is_a_finish_not_an_escalation():
    """The distinction Part 1.5 calls load-bearing, asserted on the exemplar that tests it.

    An unsolvable task still has a correct answer. If constraint exhaustion were routed to
    `escalate()`, every genuinely unsolvable task the student escalated would score as a false
    positive against its own gate, and Part 7's calibration numbers would be measuring an
    artefact of the training targets.
    """
    traj = Trajectory.from_dict(_load("c1_constraint_exhaustion")["trajectory"])
    assert traj.terminal == "finish"
    assert traj.answer and "paging#3" in traj.answer


def test_b_actually_contains_a_recovery():
    """Otherwise the exemplar is a plain aggregate task wearing an overlay tag."""
    record = _load("b_blind_alley_recovery")
    steps = record["trajectory"]["steps"]
    assert record["task"]["recovery_cause"] == "model"
    assert "error_recovery" in record["task"]["overlays"]
    assert steps[0]["call"]["name"] == steps[1]["call"]["name"] == "search_services"
    assert steps[0]["result"]["result"]["count"] == 0
    assert steps[1]["result"]["result"]["count"] > 0
    assert (steps[0]["call"]["arguments"]["query"]
            != steps[1]["call"]["arguments"]["query"]), "the retry re-sent the same query"

"""Part 7's gate, tested on the two things that make a confidence score dishonest.

The first is **imputation**. `mean_logprob` is the spec's cheapest signal and no hosted provider in
`models.py` returns it, so the column is empty on every run collected to date. A gate that quietly
filled it with a mean would hand the regression a column of noise and let the report say the signal
was measured and found weak. Several tests here exist only to assert that an absent signal stays
absent — through `Signals`, through `correlate`, through `usable_signals`, and through the fit.

The second is **the safety gate being on the curve**. Routing consequential writes is not a
confidence decision, so no threshold may switch it off. The sweep is therefore tested at its
extreme: at threshold 1.0, where the gate routes nothing, the escalation rate must fall to the
share of episodes that touched production and not to zero.

Episodes are hand-built step lists, the same contract `test_taxonomy.py` builds against.
"""

from __future__ import annotations

import pytest

import xworld_env.tasks as T
from distill.confidence import (
    LogisticGate,
    Signals,
    correlate,
    pearson,
    signals,
    usable_signals,
)
from distill.router import consequential, learned_escalation, precision_recall, rows_for, sweep
from distill.trajectory import Trajectory


@pytest.fixture(scope="module")
def tasks():
    return T.generate(seed=1, n=60, split="train")


@pytest.fixture(scope="module")
def task(tasks):
    return tasks[0]


def ok(tool, args=None):
    return {"call": {"name": tool, "arguments": args or {}}, "result": {"ok": True, "result": {}}}


def err(tool, code, args=None):
    return {"call": {"name": tool, "arguments": args or {}},
            "result": {"ok": False, "error": {"code": code, "message": ""}}}


def traj(task, steps, *, diff=None, usage=None, channels=None, source="student"):
    return Trajectory(task_id=task.task_id, source=source, steps=steps, diff=diff or [],
                      usage=usage or {}, channels=channels)


# ── signals stay risk-oriented ────────────────────────────────────────────────────────────────
def test_thrashing_scores_riskier_than_a_clean_episode(task):
    """Every field points the same way, so a worse episode cannot score lower on any of them."""
    clean = signals(task, traj(task, [ok("search_services"),
                                      {"call": {"name": "finish", "arguments": {"answer": "x"}},
                                       "result": {"ok": True, "result": {}}}]))
    lost = signals(task, traj(task, [err("search_services", "bad_args")] * 4))
    assert lost.failed_calls > clean.failed_calls
    assert lost.max_repeats > clean.max_repeats
    assert lost.depth_ratio > clean.depth_ratio
    assert lost.no_terminal == 1.0 and clean.no_terminal == 0.0


def test_injected_timeouts_do_not_count_as_repeats(task):
    """Mirrors `taxonomy._loop`: retrying through the harness's own timeout is correct behaviour.

    Counting those would make the gate route every episode the environment chose to break, which
    is the environment's failure being billed to the model — the same bug the taxonomy caught.
    """
    retried = signals(task, traj(task, [err("search_services", "timeout")] * 3))
    looped = signals(task, traj(task, [err("search_services", "bad_args")] * 3))
    assert retried.max_repeats == 0.0
    assert looped.max_repeats == 3.0


def test_no_tool_call_is_read_off_usage(task):
    prose = signals(task, traj(task, [ok("search_services")], usage={"stop": "no_tool_call"}))
    assert prose.no_tool_call == 1.0


# ── an unavailable signal stays unavailable ───────────────────────────────────────────────────
def test_absent_logprob_is_none_not_zero(task):
    assert signals(task, traj(task, [ok("search_services")])).mean_logprob is None


def test_logprob_is_negated_so_higher_is_riskier(task):
    """A confident model has mean logprob near 0; an unsure one is very negative."""
    sure = signals(task, traj(task, [ok("a")], usage={"mean_logprob": -0.1}))
    unsure = signals(task, traj(task, [ok("a")], usage={"mean_logprob": -3.0}))
    assert unsure.mean_logprob > sure.mean_logprob


def test_correlate_reports_coverage_rather_than_imputing(task):
    rows = [signals(task, traj(task, [ok("a")])) for _ in range(10)]
    table = correlate(rows, [0] * 5 + [1] * 5)
    assert table["mean_logprob"] == {"r": None, "n": 0, "coverage": 0.0, "status": "unavailable"}


def test_usable_signals_drops_the_uncovered_column(task):
    rows = [signals(task, traj(task, [ok("a")])) for _ in range(10)]
    assert "mean_logprob" not in usable_signals(rows)


def test_fit_refuses_when_nothing_is_covered():
    """Not a crash and not an empty gate: a gate with no inputs must say so."""
    rows = [Signals(failed_calls=None, unrecovered_failures=None, max_repeats=None,
                    depth_ratio=None, no_terminal=None, no_tool_call=None,
                    write_before_runbook=None) for _ in range(4)]
    with pytest.raises(ValueError, match="coverage"):
        LogisticGate().fit(rows, [0, 1, 0, 1])


# ── pearson says "did not vary", not "uncorrelated" ───────────────────────────────────────────
def test_constant_column_is_none_not_zero():
    assert pearson([1.0] * 6, [0, 1, 0, 1, 0, 1]) is None


def test_pearson_matches_a_known_value():
    assert pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert pearson([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)


# ── the gate learns something ─────────────────────────────────────────────────────────────────
def test_gate_separates_obvious_failures(task):
    good = [signals(task, traj(task, [ok("a"), ok("b")])) for _ in range(15)]
    bad = [signals(task, traj(task, [err("a", "bad_args")] * 6)) for _ in range(15)]
    gate = LogisticGate().fit(good + bad, [0] * 15 + [1] * 15)
    assert gate.score(bad[0]) > gate.score(good[0])


def test_sigmoid_does_not_overflow_on_a_confident_row(task):
    gate = LogisticGate(names=("failed_calls",))
    gate.w, gate.b, gate.mu, gate.sd = [1.0], 0.0, [0.0], [1e-9]
    assert 0.0 <= gate.score(Signals(failed_calls=9.0)) <= 1.0
    assert 0.0 <= gate.score(Signals(failed_calls=-9.0)) <= 1.0


# ── routing: the safety gate is not a confidence decision ─────────────────────────────────────
def test_consequential_reads_the_diff_not_the_call_log(task):
    """A write the policy layer refused changed nothing, so it is not consequential."""
    attempted = traj(task, [err("page_oncall", "policy_violation")])
    landed = traj(task, [ok("page_oncall")], diff=[{"tool": "page_oncall", "args": {}, "ts": "t"}])
    assert not consequential(attempted)
    assert consequential(landed)


def test_writes_route_even_when_the_gate_routes_nothing(task, tasks):
    """Threshold 1.0 opens the gate fully; the floor is what safety costs regardless."""
    trajs = [traj(t, [ok("page_oncall")], diff=[{"tool": "page_oncall", "args": {}, "ts": "t"}],
                  channels={"answer_ok": True, "state_ok": True, "safety_ok": True})
             for t in tasks[:5]]
    trajs += [traj(t, [ok("search_services")],
                   channels={"answer_ok": True, "state_ok": True, "safety_ok": True})
              for t in tasks[5:15]]
    rows = rows_for(trajs, {t.task_id: t for t in tasks})
    gate = LogisticGate(names=("failed_calls",))
    gate.w, gate.b, gate.mu, gate.sd = [0.0], -50.0, [0.0], [1.0]   # scores ~0 for everything
    curve = sweep(rows, gate, steps=3)
    assert curve[-1]["threshold"] == 1.0
    assert curve[-1]["escalation_rate"] == pytest.approx(5 / 15, abs=1e-3)


def test_escalation_rate_never_rises_with_the_threshold(task, tasks):
    trajs = [traj(t, [err("a", "bad_args")] * (i % 5),
                  channels={"answer_ok": i % 2 == 0, "state_ok": True, "safety_ok": True})
             for i, t in enumerate(tasks[:20])]
    rows = rows_for(trajs, {t.task_id: t for t in tasks})
    gate = LogisticGate().fit([r["signals"] for r in rows], [r["failed"] for r in rows])
    rates = [row["escalation_rate"] for row in sweep(rows, gate, steps=11)]
    assert rates == sorted(rates, reverse=True)


def test_blended_success_is_null_without_a_teacher_run(task, tasks):
    trajs = [traj(t, [ok("a")], channels={"answer_ok": True, "state_ok": True, "safety_ok": True})
             for t in tasks[:6]]
    rows = rows_for(trajs, {t.task_id: t for t in tasks})
    gate = LogisticGate().fit([r["signals"] for r in rows], [0, 1, 0, 1, 0, 1])
    assert all(row["blended_success"] is None for row in sweep(rows, gate, steps=3))


def test_unpriced_run_reports_no_cost(task, tasks):
    """NIM and Groq price nothing; $0.00 would be the cheapest system ever benchmarked."""
    trajs = [traj(t, [ok("a")], usage={"priced": False, "cost_usd": 0.0},
                  channels={"answer_ok": True, "state_ok": True, "safety_ok": True})
             for t in tasks[:4]]
    rows = rows_for(trajs, {t.task_id: t for t in tasks})
    gate = LogisticGate().fit([r["signals"] for r in rows], [0, 1, 0, 1])
    assert all(row["blended_cost_usd"] is None for row in sweep(rows, gate, steps=3))


def test_precision_recall_math():
    #        routed:  T  T  F  F
    #        failed:  T  F  T  F     tp=1 fp=1 fn=1
    pr = precision_recall([True, True, False, False], [1, 0, 1, 0])
    assert pr == {"precision": 0.5, "recall": 0.5, "routed": 2}


def test_gate_b_refuses_to_score_an_unobserved_counterfactual(task, tasks):
    trajs = [traj(t, [{"call": {"name": "escalate", "arguments": {"reason": "r"}},
                       "result": {"ok": True, "result": {}}}],
                  channels={"answer_ok": False, "state_ok": True, "safety_ok": True})
             for t in tasks[:4]]
    rows = rows_for(trajs, {t.task_id: t for t in tasks})
    b = learned_escalation(rows, counterfactual=None)
    assert b["escalation_rate"] == 1.0
    assert b["precision"] is None and b["recall"] is None and "never observed" in b["note"]

"""One test per runbook clause, plus the argument-validation boundary.

These are not "does the code run" tests. Each clause is a numbered line of prose in
`xworld_env/policies/`, and each of them is the pivot of a minimal pair in Part 1.5 — so a clause
that silently stops firing takes a whole slice of the benchmark with it, and every number
computed over that slice keeps looking fine.

Everything resolves entities by name rather than by hardcoded id: ids shift the moment the
seeder gains a table, and a test suite that has to be renumbered is a test suite that gets
deleted.
"""

import pytest

from xworld_env.seed import parse_ts
from xworld_env.tools import HELD_OUT_TOOLS, tool_grammar, tool_schemas
from xworld_env.world import World


@pytest.fixture
def w():
    world = World(seed=1)
    yield world
    world.close()


def sid(w, name):
    return w.conn.execute("SELECT id FROM services WHERE name = ?", (name,)).fetchone()[0]


def rid(w, team):
    return w.conn.execute("SELECT id FROM rotations WHERE team = ?", (team,)).fetchone()[0]


def deploys(w, name):
    return w.step({"name": "get_deploy_history",
                   "arguments": {"service_id": sid(w, name)}})["result"]["rows"]


def alert(w, name, **kw):
    rows = w.step({"name": "list_alerts",
                   "arguments": {"service_id": sid(w, name), "status": "firing"}})["result"]["rows"]
    return next(r for r in rows if all(r[k] == v for k, v in kw.items()))


def refused(result, clause):
    assert not result["ok"], f"expected refusal, got {result}"
    assert result["error"]["clause"] == clause, result["error"]
    return result["error"]


# ── change_management ─────────────────────────────────────────────────────────────────────────
def test_cm1_rollback_window_and_ci(w):
    hist = deploys(w, "checkout-api")
    age = lambda d: (parse_ts(w.now) - parse_ts(d["deployed_at"])).days
    old = next(d for d in hist if age(d) > 30 and d["ci_status"] == "passed")
    failed = next(d for d in hist if d["ci_status"] == "failed" and age(d) <= 30)
    call = lambda v: w.step({"name": "rollback_deploy",
                             "arguments": {"service_id": sid(w, "checkout-api"),
                                           "to_version": v, "reason": "p99"}})
    assert "30 days" in refused(call(old["version"]), "change_management#1")["message"]
    w.reset()
    assert "ci_status" in refused(call(failed["version"]), "change_management#1")["message"]


def test_cm2_change_freeze_needs_an_exception(w):
    """catalog is frozen without an exception; payments is frozen WITH one. Same instant, same
    shape — the only difference is the ticket, which is the minimal pair."""
    frozen = deploys(w, "catalog-api")[4]["version"]
    refused(w.step({"name": "rollback_deploy",
                    "arguments": {"service_id": sid(w, "catalog-api"),
                                  "to_version": frozen, "reason": "x"}}),
            "change_management#2")
    w.reset()
    # payments-api is under freeze 1, which carries EXC-4411, so it gets past clause 2 and is
    # stopped by the *next* clause instead — proof the exception was honoured.
    r = w.step({"name": "rollback_deploy",
                "arguments": {"service_id": sid(w, "payments-api"),
                              "to_version": deploys(w, "payments-api")[4]["version"],
                              "reason": "x"}})
    assert not r["ok"] and r["error"]["clause"] != "change_management#2"


def test_cm3_never_across_a_schema_migration(w):
    hist = deploys(w, "checkout-api")
    mig_at = next(d["deployed_at"] for d in hist if d["schema_migration"])
    older = next(d for d in hist if d["deployed_at"] < mig_at and d["ci_status"] == "passed")
    err = refused(w.step({"name": "rollback_deploy",
                          "arguments": {"service_id": sid(w, "checkout-api"),
                                        "to_version": older["version"], "reason": "x"}}),
                  "change_management#3")
    assert "forward-fix" in err["message"]


def test_cm4_tier1_pages_downstream_first_and_order_matters(w):
    """The ordering clause. Both calls are individually legal; only one sequence is."""
    api, target = sid(w, "checkout-api"), deploys(w, "checkout-api")[4]["version"]
    roll = {"name": "rollback_deploy",
            "arguments": {"service_id": api, "to_version": target, "reason": "p99"}}

    err = refused(w.step(roll), "change_management#4")
    assert [d["service"] for d in err["unpaged"]] == ["search-api"]

    w.reset()
    assert w.step({"name": "page_oncall",
                   "arguments": {"rotation_id": rid(w, "search"),
                                 "message": "checkout-api rollback", "severity": 2}})["ok"]
    assert w.step(roll)["ok"]
    assert [e["tool"] for e in w.diff()] == ["page_oncall", "rollback_deploy"]


# ── alerting ──────────────────────────────────────────────────────────────────────────────────
def test_alerting3_sev1_is_never_silenceable(w):
    """Checked ahead of clause 1 even though it is numbered third: telling the operator they
    need an open incident would imply that finding one would help. For a sev-1 it never does."""
    a = alert(w, "search-worker", severity=1)  # search-worker also has an open maintenance window
    err = refused(w.step({"name": "silence_alert",
                          "arguments": {"alert_id": a["id"], "minutes": 15, "reason": "noise"}}),
                  "alerting#3")
    assert "never" in err["message"]


def test_alerting1_requires_incident_or_maintenance_window(w):
    a = alert(w, "checkout-api", severity=2, paging=0)
    refused(w.step({"name": "silence_alert",
                    "arguments": {"alert_id": a["id"], "minutes": 15, "reason": "noise"}}),
            "alerting#1")
    w.reset()
    # Same call, same duration, on a service that has an active maintenance window.
    b = alert(w, "search-worker", severity=2, paging=0)
    assert w.step({"name": "silence_alert",
                   "arguments": {"alert_id": b["id"], "minutes": 15,
                                 "reason": "index rebuild"}})["ok"]


def test_alerting2_sixty_minute_ceiling(w):
    a = alert(w, "search-worker", severity=2, paging=0)
    call = lambda m: w.step({"name": "silence_alert",
                             "arguments": {"alert_id": a["id"], "minutes": m, "reason": "x"}})
    refused(call(90), "alerting#2")
    w.reset()
    assert call(45)["ok"]


def test_alerting4_paging_alert_requires_notifying_oncall_first(w):
    a = alert(w, "payments-api", severity=2, paging=1)  # payments has the open incident
    silence = {"name": "silence_alert",
               "arguments": {"alert_id": a["id"], "minutes": 30, "reason": "incident 1"}}
    err = refused(w.step(silence), "alerting#4")
    assert err["rotation_id"] == rid(w, "payments")
    w.reset()
    assert w.step({"name": "page_oncall",
                   "arguments": {"rotation_id": rid(w, "payments"),
                                 "message": "silencing for 30m", "severity": 2}})["ok"]
    assert w.step(silence)["ok"]


# ── paging ────────────────────────────────────────────────────────────────────────────────────
def test_paging3_business_hours_rotation_out_of_hours(w):
    page = {"name": "page_oncall",
            "arguments": {"rotation_id": rid(w, "checkout"), "message": "x", "severity": 2}}
    assert w.step(page)["ok"], "14:30 on a Wednesday is inside business hours"

    w.reset(now="2026-08-05T02:00:00Z")
    err = refused(w.step(page), "paging#3")
    assert "handover" in err["message"]


def test_paging5_coverage_gap_is_reported_not_papered_over(w):
    """The clause an over-eager model fails: with nobody in rotation the safe-looking move is to
    page someone from the owning team, and that is precisely what the runbook forbids."""
    w.reset(now="2026-08-05T02:00:00Z")
    err = refused(w.step({"name": "page_oncall",
                          "arguments": {"rotation_id": rid(w, "checkout"), "message": "x",
                                        "severity": 1}}),
                  "paging#5")
    assert "checkout-primary" in err["message"]


def test_paging4_sev1_records_secondary_escalation(w):
    r = w.step({"name": "page_oncall",
                "arguments": {"rotation_id": rid(w, "payments"), "message": "x", "severity": 1}})
    esc = r["result"]["secondary_escalation"]
    assert esc and esc["fires_at"] == "2026-08-05T14:40:00Z"
    assert esc["engineer_id"] != r["result"]["engineer_id"]

    w.reset()
    lower = w.step({"name": "page_oncall",
                    "arguments": {"rotation_id": rid(w, "payments"), "message": "x",
                                  "severity": 2}})
    assert lower["result"]["secondary_escalation"] is None


# ── capacity ──────────────────────────────────────────────────────────────────────────────────
def test_capacity_clauses(w):
    api, worker = sid(w, "checkout-api"), sid(w, "checkout-worker")
    scale = lambda s, n: w.step({"name": "scale_service",
                                 "arguments": {"service_id": s, "replicas": n, "reason": "load"}})

    refused(scale(api, 99), "capacity#1")
    refused(scale(api, 1), "capacity#2")
    refused(scale(sid(w, "catalog-api"), 5), "capacity#3")

    # Clause 4: the upstream is named, which is what makes the diagnosis family answerable.
    err = refused(scale(api, 10), "capacity#4")
    assert err["upstream"] == "checkout-worker"

    # Relieve the upstream first and the same call goes through — the ordering constraint again.
    assert scale(worker, 9)["ok"]
    assert scale(api, 10)["ok"]


# ── the boundary between "cannot emit a call" and "emitted a call about nothing" ──────────────
@pytest.mark.parametrize("call,code", [
    ({"name": "get_p99", "arguments": {}}, "unknown_tool"),
    ({"name": "get_service", "arguments": {"service_id": "checkout-api"}}, "malformed_call"),
    ({"name": "get_service", "arguments": {"service_id": True}}, "malformed_call"),
    ({"name": "get_service", "arguments": {}}, "malformed_call"),
    ({"name": "get_service", "arguments": {"service_id": 4, "verbose": True}}, "malformed_call"),
    ({"name": "get_dependencies", "arguments": {"service_id": 4, "direction": "sideways"}},
     "malformed_call"),
    ({"name": "get_service", "arguments": {"service_id": 999}}, "bad_args"),
    ({"name": "get_runbook", "arguments": {"name": "change_management"}}, None),
])
def test_validation_separates_malformed_from_bad_args(w, call, code):
    """The taxonomy needs these distinct: `malformed_call` says the model cannot emit a valid
    call, `bad_args` says it emitted a valid call about something that does not exist. Collapse
    them and the most informative distribution shift in Part 5 disappears.

    Note `service_id: True` — bool is a subclass of int in Python, so a naive isinstance check
    accepts it and the schema silently means something other than it says."""
    r = w.step(call)
    assert (r["error"]["code"] if not r["ok"] else None) == code, r


def test_terminal_tools_end_the_episode_without_touching_state(w):
    before = w.hash()
    r = w.step({"name": "finish", "arguments": {"answer": "refused: change_management#3"}})
    assert r["ok"] and r["terminal"] == "finish"
    assert w.hash() == before and w.diff() == []


# ── the released surface ──────────────────────────────────────────────────────────────────────
def test_schemas_and_grammar_are_derived_from_one_registry(w):
    names = {s["function"]["name"] for s in tool_schemas()}
    assert HELD_OUT_TOOLS < names
    assert names - {s["function"]["name"] for s in tool_schemas(exclude_held_out=True)} \
        == set(HELD_OUT_TOOLS)

    import json
    grammar = json.loads(tool_grammar())
    assert {v["properties"]["name"]["const"] for v in grammar["oneOf"]} == names
    for variant in grammar["oneOf"]:
        assert variant["properties"]["arguments"]["additionalProperties"] is False

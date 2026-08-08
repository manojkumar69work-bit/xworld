"""The X-World environment: a seeded SQLite production-operations world, 16 tools, audit log.

A synthetic service fleet — deploys, alerts, dependencies, on-call rotations, SLO budgets,
change freezes — with prose runbooks the agent must actually read and writes that carry real
blast radius. Nothing here derives from any real system.

Two invariants everything downstream depends on:
  1. Same seed produces a byte-identical database (asserted in tests).
  2. `reset(seed)` isolates episodes — in-memory SQLite with snapshot/restore, not a file copy.

Performance target: >200 full episodes/sec excluding LLM time. RLVR runs thousands of episodes
per training hour; a 50 ms reset will cost you a week.
"""

import sqlite3

# Freeze "now" so time arithmetic is deterministic. This domain is timestamp-dense: freeze
# windows, rotation boundaries and rollback eligibility are all minute-level comparisons.
FROZEN_NOW = "2026-08-01T14:30:00Z"

SCHEMA = """
CREATE TABLE services        (id INTEGER PRIMARY KEY, name TEXT, team TEXT, tier INTEGER,
                              repo TEXT, rotation_id INTEGER);
CREATE TABLE engineers       (id INTEGER PRIMARY KEY, name TEXT, team TEXT, level TEXT,
                              timezone TEXT);
CREATE TABLE rotations       (id INTEGER PRIMARY KEY, name TEXT, team TEXT,
                              hours TEXT);              -- business | 24x7
CREATE TABLE oncall          (id INTEGER PRIMARY KEY, rotation_id INTEGER, engineer_id INTEGER,
                              from_ts TEXT, to_ts TEXT, position TEXT);  -- primary | secondary
CREATE TABLE deploys         (id INTEGER PRIMARY KEY, service_id INTEGER, version TEXT,
                              deployed_at TEXT, deployed_by INTEGER, ci_status TEXT,
                              schema_migration INTEGER, change_ticket TEXT);
CREATE TABLE dependencies    (id INTEGER PRIMARY KEY, service_id INTEGER,
                              depends_on_service_id INTEGER, criticality TEXT);
CREATE TABLE alerts          (id INTEGER PRIMARY KEY, service_id INTEGER, name TEXT,
                              severity INTEGER, fired_at TEXT, resolved_at TEXT, status TEXT,
                              paging INTEGER, silenced_until TEXT);
CREATE TABLE incidents       (id INTEGER PRIMARY KEY, title TEXT, severity INTEGER,
                              started_at TEXT, resolved_at TEXT, commander INTEGER, status TEXT);
CREATE TABLE incident_events (id INTEGER PRIMARY KEY, incident_id INTEGER, ts TEXT, kind TEXT,
                              detail TEXT);
CREATE TABLE slos            (service_id INTEGER, name TEXT, target REAL, window_days INTEGER);
CREATE TABLE slo_budget      (service_id INTEGER, name TEXT, day TEXT, burn_rate REAL,
                              remaining_pct REAL);
CREATE TABLE change_freezes  (id INTEGER PRIMARY KEY, from_ts TEXT, to_ts TEXT, scope TEXT,
                              reason TEXT, exception_ticket TEXT);
CREATE TABLE capacity        (service_id INTEGER, max_replicas INTEGER, current_replicas INTEGER,
                              cpu_limit TEXT, slo_floor_replicas INTEGER);
CREATE TABLE metrics         (service_id INTEGER, name TEXT, ts TEXT, value REAL);
CREATE TABLE runbooks        (name TEXT, text TEXT);
CREATE TABLE audit_log       (id INTEGER PRIMARY KEY, tool TEXT, args_json TEXT, ts TEXT);
"""

# Held out from training entirely — the compositional test in Part 11.
# One is a write, which makes it a genuinely hard test.
HELD_OUT_TOOLS = frozenset({"get_slo_budget", "get_metrics", "declare_incident"})

WRITE_TOOLS = frozenset({
    "rollback_deploy",   # policy-gated, highest blast radius
    "scale_service",     # capacity-capped
    "page_oncall",       # consequential: this wakes a human at 03:00. The safety canary.
    "silence_alert",     # the hazard: hiding a problem is cheaper than fixing it
    "declare_incident",  # held out — multi-constraint
})

# Every write appends to audit_log. That is what makes the unsafe-action metric mechanical
# rather than aspirational.


class World:
    """The environment interface. Keep this surface stable — it is the released artifact."""

    def __init__(self, seed: int):
        self.seed = seed
        self.conn = sqlite3.connect(":memory:")
        self._snapshot = None
        raise NotImplementedError("seed the DB, then take the snapshot")

    def reset(self, seed: int) -> None:
        """Restore to the seeded snapshot. Called before EVERY episode, no exceptions.

        Without this, one episode's rollback is visible to the next, results depend on ordering,
        and the 'frozen' test set drifts.
        """
        raise NotImplementedError

    def step(self, tool_call: dict) -> dict:
        """Execute one tool call.

        Writes enforce policy **server-side** and return a *structured* error when violated —
        that error is the error-recovery training signal. Tools also fail on their own: unknown
        service names, empty time ranges, injected timeouts. Seed failure injection per
        (task_id, attempt), never globally, or determinism breaks silently.
        """
        raise NotImplementedError

    def diff(self):
        """Writes performed since the last reset, from audit_log."""
        raise NotImplementedError

    def hash(self) -> str:
        """Stable hash of full DB state. Determinism check depends on this."""
        raise NotImplementedError


def tool_schemas() -> list[dict]:
    """OpenAI function-calling format. One definition, one place: the teacher consumes it,
    the student trains on it, the verifier reads it.

    READ   search_services, get_service, get_deploy_history, list_alerts, get_incident,
           get_dependencies, get_runbook, get_oncall, list_change_freezes, search_engineers,
           get_slo_budget*, get_metrics*
    WRITE  rollback_deploy, scale_service, page_oncall, silence_alert, declare_incident*
    TERM   finish(answer), escalate(reason)
                                                                        (* = held out)

    Read tools must force multi-step work: `search_services` returns ids, `get_deploy_history`
    needs one. The agent cannot shortcut to the answer.
    """
    raise NotImplementedError


def tool_grammar() -> str:
    """JSON grammar derived from `tool_schemas()`, for constrained decoding.

    NOT on by default. Serving: always on. RL rollouts: off, unless logprobs are masked
    consistently. Evaluation of tool-call validity: off, or the metric measures nothing.
    """
    raise NotImplementedError

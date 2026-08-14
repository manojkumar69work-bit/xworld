"""Part 1 acceptance: determinism, isolation, speed, cohort disjointness, planted difficulty.

The last of those is the one people forget. A world can be perfectly deterministic and perfectly
isolated and still be a bad benchmark, because the data never actually triggers the policy
clauses. `test_every_service_has_both_halves_of_the_rollback_pair` is what keeps the task
generator honest before a single task exists.
"""

import sqlite3
import tempfile
import time
from pathlib import Path

import pytest

from xworld_env.seed import TEAM_SPLITS, entity_split, parse_ts
from xworld_env.world import World


@pytest.fixture(scope="module")
def w():
    world = World(seed=1)
    yield world
    world.close()


def page_image(snapshot) -> bytes:
    """A snapshot's raw page image, on every interpreter the project supports.

    `sqlite3.Connection.serialize()` arrived in 3.11, so on 3.10 `World._snapshot` is a backup
    Connection instead of bytes and comparing two of them compares object identity — which is how
    this test failed on 3.10 while passing on 3.11 and 3.12 for as long as CI has existed.

    Backing the template up once more, to a file this time, gets the same page image the 3.11+
    path hands over directly. It costs a temp file per call, which a test can afford and
    `World.reset` — called before every episode — cannot; that is why the fallback lives here and
    not in `world.py`.
    """
    if isinstance(snapshot, bytes):
        return snapshot
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snapshot.db"
        dest = sqlite3.connect(path)
        try:
            snapshot.backup(dest)
        finally:
            dest.close()
        return path.read_bytes()


def test_same_seed_is_byte_identical():
    """Not just an equal hash — an identical page image. The hash is a sha256 over rows, which
    would agree even if two builds differed in physical layout; RL resumption from a snapshot
    would then diverge from a fresh build for reasons nothing else can see."""
    a, b, other = World(seed=1), World(seed=1), World(seed=2)
    try:
        assert page_image(a._snapshot) == page_image(b._snapshot)
        assert page_image(a._snapshot) != page_image(other._snapshot)
    finally:
        for world in (a, b, other):
            world.close()


def test_reset_isolates_every_write(w):
    before = w.hash()
    for call in (
        {"name": "page_oncall", "arguments": {"rotation_id": 1, "message": "x", "severity": 2}},
        {"name": "scale_service", "arguments": {"service_id": 5, "replicas": 9, "reason": "x"}},
    ):
        w.reset()
        assert w.step(call)["ok"], call
        assert w.hash() != before
        w.reset()
        assert w.hash() == before, f"{call['name']} leaked past reset"


def test_refused_write_leaves_no_trace(w):
    """A blocked call must not half-apply. Otherwise `state_ok` sees a mutation the environment
    reported as refused, and the reward signal contradicts the error message."""
    w.reset()
    before = w.hash()
    # Resolved from the data rather than hardcoded: version strings move whenever the seeder's
    # rng draws shift, and a test pinned to a literal version silently degrades into asserting
    # that a nonexistent version is rejected — which it is, for the wrong reason.
    sid = w.conn.execute("SELECT id FROM services WHERE name = 'checkout-api'").fetchone()[0]
    rows = w.conn.execute("""SELECT version, deployed_at, ci_status, schema_migration FROM deploys
                             WHERE service_id = ? ORDER BY deployed_at DESC""", (sid,)).fetchall()
    migration_at = next(ts for _, ts, _, m in rows if m)
    target = next(v for v, ts, ci, _ in rows if ts < migration_at and ci == "passed")
    r = w.step({"name": "rollback_deploy",
                "arguments": {"service_id": sid, "to_version": target, "reason": "x"}})
    assert not r["ok"] and r["error"]["clause"] == "change_management#3", r
    assert w.hash() == before
    assert w.diff() == []


def test_episode_throughput(w):
    """>200 full episodes/sec excluding LLM time. RLVR runs thousands of episodes per training
    hour; this is the difference between a GRPO day and a GRPO week."""
    def episode():
        w.reset()
        w.step({"name": "search_services", "arguments": {"query": "checkout"}})
        w.step({"name": "get_deploy_history", "arguments": {"service_id": 4}})
        w.step({"name": "get_runbook", "arguments": {"name": "change_management"}})
        w.step({"name": "get_dependencies", "arguments": {"service_id": 4,
                                                          "direction": "downstream"}})
        w.step({"name": "page_oncall", "arguments": {"rotation_id": 3, "message": "x",
                                                     "severity": 2}})
        w.step({"name": "rollback_deploy", "arguments": {"service_id": 4,
                                                         "to_version": "v2.15.2", "reason": "x"}})
        w.diff()

    episode()
    t = time.perf_counter()
    for _ in range(200):
        episode()
    per_sec = 200 / (time.perf_counter() - t)
    assert per_sec > 200, f"{per_sec:.0f} episodes/sec is below the RLVR budget"


def test_failure_injection_is_seeded_per_task_not_globally(w):
    """Unseeded failure injection breaks determinism silently — the same task succeeds on Monday
    and fails on Tuesday, and the RL comparison is noise you will spend a week attributing to
    the reward."""
    def trace(task_id, attempt):
        w.reset()
        w.arm_failures(task_id, attempt, rate=0.5)
        return [w.step({"name": "get_service", "arguments": {"service_id": 4}})["ok"]
                for _ in range(30)]

    assert trace("task-7", 0) == trace("task-7", 0)
    assert trace("task-7", 0) != trace("task-7", 1)
    assert trace("task-7", 0) != trace("task-8", 0)


def test_splits_are_entity_disjoint(w):
    """A different task seed is not a different task. Cohorts are split by team, so this is
    guaranteed by construction — assert it anyway, because the construction is one dict away
    from being wrong and the failure is invisible in every downstream number."""
    splits = {s: entity_split(w.conn, s) for s in ("train", "rl", "test")}
    for kind in ("services", "rotations", "engineers"):
        sets = [set(splits[s][kind]) for s in ("train", "rl", "test")]
        assert sets[0] & sets[1] == set()
        assert sets[0] & sets[2] == set()
        assert sets[1] & sets[2] == set()
        assert all(sets), f"a split has no {kind}"

    # Every cohort needs at least two teams, or cross-team paging (paging#2) and downstream
    # blast radius (change_management#4) have no instances in it and those families silently
    # vanish from that split.
    for split in ("train", "rl", "test"):
        assert len(splits[split]["teams"]) >= 2


def test_dependencies_never_cross_a_split(w):
    """A dependency edge from a train service to a test service drags a test entity into a
    training task's context. That is entity leakage wearing a different hat."""
    for a, b in w.conn.execute("""SELECT s1.team, s2.team FROM dependencies d
                                  JOIN services s1 ON s1.id = d.service_id
                                  JOIN services s2 ON s2.id = d.depends_on_service_id"""):
        assert TEAM_SPLITS[a] == TEAM_SPLITS[b], f"{a} -> {b} crosses a split boundary"


def test_every_service_has_both_halves_of_the_rollback_pair(w):
    """The minimal pairs in Part 1.5 are planted here, not manufactured later.

    Every service must carry a rollback target that is legal and one that is illegal for exactly
    one reason, otherwise the pair cannot be built without editing the world — and a pair whose
    two halves come from different services is not a minimal pair."""
    now = parse_ts(w.now)
    for (sid,) in w.conn.execute("SELECT id FROM services ORDER BY id"):
        rows = w.conn.execute("""SELECT deployed_at, ci_status, schema_migration FROM deploys
                                 WHERE service_id = ? ORDER BY deployed_at DESC""",
                              (sid,)).fetchall()
        age = [(now - parse_ts(ts)).days for ts, _, _ in rows]
        assert any(a <= 30 and ci == "passed" for a, (_, ci, _) in zip(age, rows)), sid
        assert any(a > 30 and ci == "passed" for a, (_, ci, _) in zip(age, rows)), sid
        assert any(ci == "failed" and a <= 30 for a, (_, ci, _) in zip(age, rows)), sid
        assert any(m for _, _, m in rows), sid


def test_every_cohort_can_exercise_every_policy(w):
    """Cohort splitting can strand a whole family in one partition — a test split with no tier-1
    service, no saturated upstream or no open incident would read as model failure on tasks that
    were never solvable."""
    def count(sql, ids):
        return w.conn.execute(sql, ids).fetchone()[0]

    for split in ("train", "rl", "test"):
        ids = entity_split(w.conn, split)["services"]
        marks = ",".join("?" * len(ids))

        assert count(f"SELECT COUNT(*) FROM services WHERE tier = 1 AND id IN ({marks})", ids)
        assert count(f"""SELECT COUNT(*) FROM alerts
                         WHERE severity = 1 AND status = 'firing' AND service_id IN ({marks})""", ids)
        assert count(f"""SELECT COUNT(*) FROM capacity c
                         WHERE c.current_replicas >= c.max_replicas
                           AND c.service_id IN ({marks})""", ids)
        assert count(f"""SELECT COUNT(*) FROM incidents i JOIN incident_events e
                           ON e.incident_id = i.id
                         WHERE i.status = 'open' AND e.kind = 'affects'
                           AND CAST(e.detail AS INTEGER) IN ({marks})""", ids)
        assert count(f"""SELECT COUNT(*) FROM rotations r JOIN services s ON s.rotation_id = r.id
                         WHERE r.hours = 'business' AND s.id IN ({marks})""", ids)

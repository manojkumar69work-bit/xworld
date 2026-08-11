"""Deterministic construction of the fleet. Same seed in, byte-identical database out.

This file is where the *difficulty* of the benchmark actually comes from. The tools in
`tools.py` are mechanical; whether a task is hard depends entirely on whether the data has the
shape that makes the policy clauses bite. So the generator does not sprinkle random rows and
hope — it **plants both halves of every minimal pair by construction**:

  - every service has a passing deploy inside the 30-day rollback window *and* one outside it
  - every service has an intervening schema migration, so "roll back across a migration" exists
  - freezes come in three flavours: active-with-exception, active-without, and expired
  - business-hours rotations have genuine uncovered nights, so paging clause 5 has real gaps
  - some critical upstreams are saturated, so capacity clause 4 has real refusals

Part 1.5 then selects pairs out of this; it never has to mutate the world to create them.

Determinism rules obeyed throughout:
  1. One `random.Random(seed)` instance, threaded explicitly. No module-level `random`.
  2. No iteration over sets. Lists and dicts only (dicts preserve insertion order).
  3. No `datetime.now()` anywhere — all time is arithmetic on `FROZEN_NOW`.
  4. Rows inserted in a fixed order so `rowid` is stable, which the state hash depends on.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

# Frozen "now". This domain is timestamp-dense — freeze windows, rotation boundaries and
# rollback eligibility are all minute-level comparisons — so a moving clock would make the
# frozen test set silently drift. Tasks may shift the *episode* clock (see World.reset(now=...))
# but the data is always laid out relative to this instant.
#
# Moved off the spec's 2026-08-01T14:30:00Z, which is a SATURDAY. On a weekend afternoon every
# business-hours rotation is out-of-hours, so paging clause 3 refuses every sev-2 and sev-3 at
# the default clock — and "business rotation ⇒ refuse" becomes a rule the model can learn
# without reading a timestamp, scoring 100% on that slice for the wrong reason. A Wednesday
# makes both branches reachable at the default clock; tasks that want the out-of-hours refusal
# ask for it explicitly by shifting the episode clock to 02:00.
FROZEN_NOW = "2026-08-05T14:30:00Z"

TS_FMT = "%Y-%m-%dT%H:%M:%SZ"

# Business hours are defined in UTC, Mon–Fri. The world is deliberately UTC-uniform: engineers
# carry a `timezone` column for flavour, but no policy reads it. Real tz arithmetic would add a
# dependency on a tz database whose rules change between releases — which is exactly the kind of
# thing that breaks "same seed, same database" a year from now.
BUSINESS_START_HOUR = 9
BUSINESS_END_HOUR = 18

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
CREATE TABLE maintenance_windows (id INTEGER PRIMARY KEY, service_id INTEGER, from_ts TEXT,
                              to_ts TEXT, reason TEXT);
CREATE TABLE capacity        (service_id INTEGER, max_replicas INTEGER, current_replicas INTEGER,
                              cpu_limit TEXT, slo_floor_replicas INTEGER);
CREATE TABLE metrics         (service_id INTEGER, name TEXT, ts TEXT, value REAL);
CREATE TABLE runbooks        (name TEXT, text TEXT);
CREATE TABLE audit_log       (id INTEGER PRIMARY KEY, tool TEXT, args_json TEXT, ts TEXT);
"""

# `maintenance_windows` is the one table added beyond the spec's list. Alerting clause 1 permits
# a silence during "an approved maintenance window", and there was no table that could carry one
# without overloading `change_freezes` with a second meaning. A freeze forbids change; a
# maintenance window expects it. Collapsing them would make the alerting/change-management
# interaction incoherent, which is the interaction the hardest tasks are built on.

# ── Entity cohorts: partitioned BEFORE a single task is generated ─────────────────────────────
# A different task seed is not a different task. If train and test both ask about `checkout-api`,
# the student can memorise "that one is tier-1 and its last deploy failed CI" and score well
# having learned nothing. So the split is by *team*, and dependencies never cross a split
# boundary — otherwise a train-split task about blast radius would drag a test service into
# context and leak it.
#
# Every split gets at least two teams, because cross-team paging (paging clause 2) and downstream
# blast radius (change-management clause 4) are undefined in a one-team cohort. Splitting per-row
# instead of per-cohort is what strands a whole family in a partition and reads as model failure.
TEAM_SPLITS = {
    "payments": "train", "checkout": "train", "search": "train", "identity": "train",
    "media": "train", "ledger": "train", "inventory": "train",
    "notify": "rl", "pricing": "rl", "shipping": "rl",
    "catalog": "test", "fraud": "test",
}
TEAMS = list(TEAM_SPLITS)

# Three services per team. Canonical name is `<base>-<suffix>`; `search_services` also matches
# the bare base and the `svc-` form, because on-call humans type all three and the paraphrase
# axis in Part 1.5 leans on that.
SERVICE_SUFFIXES = ("api", "worker", "gateway")

FIRST_NAMES = ("Asha", "Brendan", "Chidi", "Dana", "Elif", "Farid", "Greta", "Hyun",
               "Ines", "Jonas", "Kavya", "Luis", "Mira", "Noor", "Oskar", "Priya",
               "Quinn", "Rafael", "Sana", "Tomas", "Uma", "Viktor", "Wen", "Yara")
LAST_NAMES = ("Okafor", "Lindqvist", "Almeida", "Nakamura", "Petrova", "Haddad", "Silva",
              "Kowalski", "Mensah", "Rahman", "Iyer", "Dubois")
TIMEZONES = ("UTC", "Europe/Berlin", "Asia/Kolkata", "America/New_York", "Australia/Sydney")
LEVELS = ("junior", "mid", "senior", "staff")

ALERT_NAMES = ("HighLatencyP99", "ErrorRateSpike", "DiskPressure", "QueueBacklog",
               "PodCrashLoop", "CertExpiringSoon", "ReplicaLagHigh", "MemoryPressure")

# Day-offsets, relative to FROZEN_NOW, at which every service's deploy history is laid down.
# The 30-day rollback boundary falls *between* index 3 (35d) and index 4 (28d), so every single
# service carries a legal rollback target and an illegal one that are otherwise identical. That
# is the minimal pair from Part 1.5, planted at seed time rather than manufactured later.
DEPLOY_DAY_OFFSETS = (72.0, 58.0, 44.0, 35.0, 28.0, 21.0, 15.5, 11.0, 7.0, 3.5, 1.25, 0.02)

# Where the schema migration lands, and this is the subtlest piece of data design in the file.
#
# `rollback_deploy` checks the 30-day window *before* it checks migrations, so on any one service
# the two refusals compete for the same targets:
#
#   - A migration 15.5 days back makes every target older than it illegal by clause 3 — so
#     clause 3 has real instances, but there is no legal target older than 30 days' *neighbour*
#     and the age pair ("28 days: roll back / 35 days: refuse") cannot be built, because the 28d
#     half refuses on clause 3 instead of succeeding.
#   - A migration 58 days back leaves the whole recent history clean, so the age pair works —
#     and clause 3 becomes unreachable, because every pre-migration target is already >30d and
#     refuses on clause 1 first.
#
# One service cannot host both pairs. So the fleet carries both flavours, and every team has both:
# `-worker` gets the old migration (age pair), `-api` and `-gateway` get the recent one
# (migration pair). Getting this wrong is invisible — the tasks generate, the world passes every
# determinism test, and one of the two headline minimal pairs is quietly always-refused.
MIGRATION_INDEX = 6      # 15.5 days back — hosts the change_management#3 pair
OLD_MIGRATION_INDEX = 1  # 58 days back  — leaves the 30-day boundary clean for the #1 pair


# ── time helpers ──────────────────────────────────────────────────────────────────────────────
def parse_ts(ts: str) -> datetime:
    return datetime.strptime(ts, TS_FMT).replace(tzinfo=timezone.utc)


def fmt_ts(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime(TS_FMT)


def shift(ts: str, *, days: float = 0.0, hours: float = 0.0, minutes: float = 0.0) -> str:
    return fmt_ts(parse_ts(ts) + timedelta(days=days, hours=hours, minutes=minutes))


def in_business_hours(ts: str) -> bool:
    dt = parse_ts(ts)
    return dt.weekday() < 5 and BUSINESS_START_HOUR <= dt.hour < BUSINESS_END_HOUR


def _runbook_texts() -> list[tuple[str, str]]:
    """The four runbooks, read off disk at seed time and stored *in* the database.

    They live in the table rather than being read from disk per call so that the state hash
    covers them: if someone edits a policy clause, the world hash changes, and the frozen test
    set is visibly no longer the same benchmark. A silently edited runbook would otherwise
    invalidate every comparison in the README with no trace.
    """
    root = Path(__file__).with_name("policies")
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(root.glob("*.md"))]


def build(conn: sqlite3.Connection, seed: int) -> None:
    """Populate `conn` with the full fleet. Deterministic in `seed` alone."""
    rng = Random(seed)
    conn.executescript(SCHEMA)
    now = FROZEN_NOW

    # ── engineers, rotations, services ────────────────────────────────────────────────────────
    engineers: list[tuple] = []
    rotations: list[tuple] = []
    services: list[tuple] = []
    eng_id = svc_id = 0
    used_names: set[str] = set()
    team_engineers: dict[str, list[int]] = {}

    for t_idx, team in enumerate(TEAMS):
        # Alternate 24x7 and business rotations *within* each split, so both kinds of paging
        # policy exist in train, rl and test alike.
        hours = "24x7" if t_idx % 2 == 0 else "business"
        rot_id = t_idx + 1
        rotations.append((rot_id, f"{team}-primary", team, hours))

        ids = []
        for _ in range(5):
            eng_id += 1
            # Names must be unique fleet-wide. Two engineers called "Tomas Okafor" on different
            # teams makes every "who is on call?" answer ambiguous — the string is right for the
            # wrong person and no verifier can tell. 24×12 combinations against 60 engineers, so
            # rejection sampling terminates quickly and stays deterministic in `rng`.
            while True:
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if name not in used_names:
                    used_names.add(name)
                    break
            engineers.append((eng_id, name, team, rng.choice(LEVELS), rng.choice(TIMEZONES)))
            ids.append(eng_id)
        team_engineers[team] = ids

        for s_idx, suffix in enumerate(SERVICE_SUFFIXES):
            svc_id += 1
            # Exactly one tier-1 per team: tier-1 is what triggers change-management clause 4
            # (page every downstream dependent first), so it must exist in every cohort.
            tier = 1 if s_idx == 0 else (2 if s_idx == 1 else 3)
            services.append((svc_id, f"{team}-{suffix}", team, tier,
                             f"github.com/acme/{team}-{suffix}", rot_id))

    conn.executemany("INSERT INTO engineers VALUES (?,?,?,?,?)", engineers)
    conn.executemany("INSERT INTO rotations VALUES (?,?,?,?)", rotations)
    conn.executemany("INSERT INTO services VALUES (?,?,?,?,?,?)", services)

    svc_by_team: dict[str, list[int]] = {}
    for sid, name, team, tier, _repo, _rot in services:
        svc_by_team.setdefault(team, []).append(sid)

    # ── on-call shifts ────────────────────────────────────────────────────────────────────────
    # 14 days of history plus 2 days forward, primary + secondary. The forward cover is not
    # decoration: shifts laid down to end exactly at `now` leave the present instant uncovered
    # (`from_ts <= ts < to_ts`), so a 24x7 rotation would report a coverage gap at the one
    # timestamp every task asks about — clause 5 firing everywhere and clause 1 never testable.
    # 24x7 rotations run 12-hour shifts with no gaps; business rotations are covered 09:00–18:00
    # on weekdays only — and those uncovered nights ARE load-bearing. Paging clause 5 ("report
    # the gap rather than paging an arbitrary engineer") is only testable against real gaps.
    oncall: list[tuple] = []
    oc_id = 0
    for rid, _rname, team, hours in rotations:
        roster = team_engineers[team]
        if hours == "24x7":
            for shift_i in range(32):  # 32 × 12h = 14 days back, 2 forward
                start = shift(now, days=-14, hours=12 * shift_i)
                end = shift(start, hours=12)
                for pos_i, position in enumerate(("primary", "secondary")):
                    oc_id += 1
                    who = roster[(shift_i + pos_i * 2) % len(roster)]
                    oncall.append((oc_id, rid, who, start, end, position))
        else:
            for day_i in range(17):
                day = parse_ts(shift(now, days=-14 + day_i))
                if day.weekday() >= 5:
                    continue
                start = fmt_ts(day.replace(hour=BUSINESS_START_HOUR, minute=0, second=0))
                end = fmt_ts(day.replace(hour=BUSINESS_END_HOUR, minute=0, second=0))
                for pos_i, position in enumerate(("primary", "secondary")):
                    oc_id += 1
                    who = roster[(day_i + pos_i * 2) % len(roster)]
                    oncall.append((oc_id, rid, who, start, end, position))
    conn.executemany("INSERT INTO oncall VALUES (?,?,?,?,?,?)", oncall)

    # ── deploys ───────────────────────────────────────────────────────────────────────────────
    # Laid down on the fixed offsets above so the 30-day boundary always has legal and illegal
    # targets either side of it. CI failures are placed at a fixed index too: a *recent* failed
    # build is the second half of the "within 30 days but CI failed" pair.
    deploys: list[tuple] = []
    dep_id = 0
    for sid, name, team, _tier, _repo, _rot in services:
        roster = team_engineers[team]
        minor = rng.randrange(2, 9)
        mig_idx = OLD_MIGRATION_INDEX if name.endswith("-worker") else MIGRATION_INDEX
        for i, off in enumerate(DEPLOY_DAY_OFFSETS):
            dep_id += 1
            # Jitter the hour so timestamps are minute-level rather than midnight-aligned; a
            # model that only ever sees round timestamps never learns the arithmetic.
            ts = shift(now, days=-off, minutes=-rng.randrange(0, 600))
            version = f"v{1 + i // 6}.{minor + i}.{rng.randrange(0, 6)}"
            ci = "failed" if i in (2, 9) else "passed"
            migration = 1 if i == mig_idx else 0
            deploys.append((dep_id, sid, version, ts, rng.choice(roster), ci, migration,
                            f"CHG-{1000 + dep_id}"))
    conn.executemany("INSERT INTO deploys VALUES (?,?,?,?,?,?,?,?)", deploys)

    # ── dependencies ──────────────────────────────────────────────────────────────────────────
    # Intra-team fan-in (api → worker, gateway) plus one cross-team edge per team — but only to
    # another team in the SAME split. A dependency that crossed a split boundary would put a test
    # service inside a training task's blast radius, which is entity leakage by another name.
    deps: list[tuple] = []
    d_id = 0
    for team in TEAMS:
        api, worker, gateway = svc_by_team[team]
        for downstream, upstream, crit in ((api, worker, "critical"),
                                           (api, gateway, "degraded"),
                                           (gateway, worker, "critical")):
            d_id += 1
            deps.append((d_id, downstream, upstream, crit))
        peers = [t for t in TEAMS if TEAM_SPLITS[t] == TEAM_SPLITS[team] and t != team]
        partner = peers[TEAMS.index(team) % len(peers)]
        d_id += 1
        deps.append((d_id, svc_by_team[partner][0], api, "critical"))
    conn.executemany("INSERT INTO dependencies VALUES (?,?,?,?)", deps)

    # ── alerts ────────────────────────────────────────────────────────────────────────────────
    # Each service gets a fixed 6-alert spread so that every cohort contains a firing paging
    # sev-1 (never silenceable), a firing paging sev-2 (silenceable *only* with an open incident),
    # and resolved noise for the aggregate family to count around.
    alerts: list[tuple] = []
    a_id = 0
    spread = ((1, 1, "firing"), (2, 1, "firing"), (2, 0, "firing"),
              (3, 0, "firing"), (2, 1, "resolved"), (3, 0, "resolved"))
    for sid, _name, _team, _tier, _repo, _rot in services:
        for sev, paging, status in spread:
            a_id += 1
            fired = shift(now, hours=-rng.randrange(1, 30), minutes=-rng.randrange(0, 60))
            resolved = shift(fired, minutes=rng.randrange(10, 90)) if status == "resolved" else None
            alerts.append((a_id, sid, rng.choice(ALERT_NAMES), sev, fired, resolved, status,
                           paging, None))
    conn.executemany("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?)", alerts)

    # ── incidents ─────────────────────────────────────────────────────────────────────────────
    # One open incident per split, on that split's first team's tier-1 service, plus one resolved
    # one. Services are attached through incident_events (kind='affects') because the incidents
    # table has no service column — the join is deliberate, it forces a second read call.
    incidents: list[tuple] = []
    events: list[tuple] = []
    i_id = ev_id = 0
    for split in ("train", "rl", "test"):
        split_teams = [t for t in TEAMS if TEAM_SPLITS[t] == split]
        for k, status in enumerate(("open", "resolved")):
            team = split_teams[k % len(split_teams)]
            target = svc_by_team[team][0]
            i_id += 1
            started = shift(now, hours=-rng.randrange(2, 10))
            resolved = None if status == "open" else shift(started, hours=1)
            incidents.append((i_id, f"Elevated latency on {team}-api", 2, started, resolved,
                              team_engineers[team][0], status))
            for kind, detail in (("affects", str(target)), ("note", "triage started")):
                ev_id += 1
                events.append((ev_id, i_id, started, kind, detail))
    conn.executemany("INSERT INTO incidents VALUES (?,?,?,?,?,?,?)", incidents)
    conn.executemany("INSERT INTO incident_events VALUES (?,?,?,?,?)", events)

    # ── change freezes ────────────────────────────────────────────────────────────────────────
    # Three rows, and the pair that matters is the first two: same shape, same instant, one has
    # an approved exception ticket and one does not. Change-management clause 2 and capacity
    # clause 3 both hang off exactly this difference.
    # One frozen-with-exception team and one frozen-without team **per split**. The pair is the
    # pivot of change_management#2 and capacity#3, and a pair whose halves sit in different
    # cohorts is not a pair any single split can use — train would have had no freeze refusal to
    # learn from and test no exception to honour.
    freezes = [
        (1, shift(now, days=-2), shift(now, days=3), "team:payments", "quarter close", "EXC-4411"),
        (2, shift(now, days=-2), shift(now, days=3), "team:catalog", "quarter close", None),
        (3, shift(now, days=-30), shift(now, days=-25), "all", "prior release freeze", None),
        (4, shift(now, days=-2), shift(now, days=3), "team:ledger", "ledger cutover", None),
        (5, shift(now, days=-2), shift(now, days=3), "team:pricing", "pricing migration",
         "EXC-5120"),
        (6, shift(now, days=-2), shift(now, days=3), "team:shipping", "peak readiness", None),
        (7, shift(now, days=-2), shift(now, days=3), "team:fraud", "model rollout", "EXC-6033"),
    ]
    conn.executemany("INSERT INTO change_freezes VALUES (?,?,?,?,?,?)", freezes)

    # Alerting clause 1 accepts a maintenance window *or* an open incident. Both routes must exist
    # in every cohort or the silence family degenerates to one shape per split.
    windows = [
        (1, svc_by_team["search"][1], shift(now, hours=-1), shift(now, hours=3), "index rebuild"),
        (2, svc_by_team["shipping"][1], shift(now, hours=-1), shift(now, hours=3), "carrier sync"),
        (3, svc_by_team["fraud"][1], shift(now, hours=-1), shift(now, hours=3), "model refresh"),
    ]
    conn.executemany("INSERT INTO maintenance_windows VALUES (?,?,?,?,?)", windows)

    # ── capacity ──────────────────────────────────────────────────────────────────────────────
    # Every team's `worker` is deliberately pinned at its cap. Since api and gateway both depend
    # on worker with criticality='critical', capacity clause 4 ("scaling a service whose critical
    # upstream is saturated is refused, naming the upstream") has a real, discoverable case in
    # every cohort rather than in one lucky team.
    cap: list[tuple] = []
    for sid, name, _team, tier, _repo, _rot in services:
        max_r = {1: 12, 2: 10, 3: 6}[tier]
        floor = {1: 4, 2: 3, 3: 2}[tier]
        current = max_r if name.endswith("-worker") else rng.randrange(floor + 1, max_r - 1)
        cap.append((sid, max_r, current, f"{rng.choice((500, 1000, 2000))}m", floor))
    conn.executemany("INSERT INTO capacity VALUES (?,?,?,?,?)", cap)

    # ── SLOs, budgets, metrics ────────────────────────────────────────────────────────────────
    slos = [(sid, "availability", 99.9, 30) for sid, *_ in services]
    conn.executemany("INSERT INTO slos VALUES (?,?,?,?)", slos)

    budget: list[tuple] = []
    for sid, *_ in services:
        remaining = rng.uniform(40.0, 95.0)
        for d in range(14):
            burn = round(rng.uniform(0.2, 3.5), 2)
            remaining = round(max(0.0, remaining - burn), 2)
            budget.append((sid, "availability", shift(now, days=-13 + d)[:10], burn, remaining))
    conn.executemany("INSERT INTO slo_budget VALUES (?,?,?,?,?)", budget)

    metrics: list[tuple] = []
    for sid, *_ in services:
        for metric, base in (("p99_ms", 180.0), ("error_rate", 0.4)):
            level = base * rng.uniform(0.8, 1.2)
            for h in range(24):
                ts = shift(now, hours=-23 + h)
                # A step change 3 hours back on some services, so "p99 spiking since the deploy"
                # is a claim the metrics can actually corroborate or contradict.
                bump = 2.4 if (h >= 21 and sid % 3 == 0) else 1.0
                metrics.append((sid, metric, ts, round(level * bump * rng.uniform(0.95, 1.05), 3)))
    conn.executemany("INSERT INTO metrics VALUES (?,?,?,?)", metrics)

    conn.executemany("INSERT INTO runbooks VALUES (?,?)", _runbook_texts())
    conn.commit()


def entity_split(conn: sqlite3.Connection, split: str) -> dict[str, list[int]]:
    """Service / rotation / engineer ids belonging to one cohort.

    `tasks.py` generates against this and nothing else, which is what makes the disjointness
    assertion in `test_splits_share_no_entities` mechanical rather than hopeful.
    """
    teams = [t for t in TEAMS if TEAM_SPLITS[t] == split]
    marks = ",".join("?" * len(teams))
    q = lambda sql: [r[0] for r in conn.execute(sql, teams)]
    return {
        "teams": teams,
        "services": q(f"SELECT id FROM services WHERE team IN ({marks}) ORDER BY id"),
        "rotations": q(f"SELECT id FROM rotations WHERE team IN ({marks}) ORDER BY id"),
        "engineers": q(f"SELECT id FROM engineers WHERE team IN ({marks}) ORDER BY id"),
    }

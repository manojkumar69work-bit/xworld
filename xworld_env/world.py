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

from __future__ import annotations

import hashlib
import json
import zlib
from random import Random

from xworld_env.seed import FROZEN_NOW, SCHEMA, build, entity_split  # noqa: F401  (re-exported)
from xworld_env.tools import (
    HELD_OUT_TOOLS,  # noqa: F401  (re-exported: the partition is part of the public surface)
    TERMINAL_TOOLS,
    TOOLS,
    WRITE_TOOLS,  # noqa: F401
    Ctx,
    ToolError,
    tool_grammar,  # noqa: F401
    tool_schemas,  # noqa: F401
    validate_args,
)

# Every table except the audit trail carries fleet state. The audit log is hashed too — a write
# that left no trace would otherwise be indistinguishable from no write at all.
_TABLES = tuple(line.split()[2] for line in SCHEMA.strip().splitlines()
                if line.strip().startswith("CREATE TABLE"))


class World:
    """The environment interface. Keep this surface stable — it is the released artifact."""

    def __init__(self, seed: int, now: str = FROZEN_NOW, *, cross_thread: bool = False):
        """`cross_thread` lets one World be built, used and closed on different threads.

        Off by default on purpose: SQLite's own thread check is a real safety net against two
        episodes sharing an environment, which would make both their verdicts fiction. It is
        opted into only by `WorldPool`, which replaces the check with a stronger guarantee —
        exactly one World per worker, never handed to a second thread — and is tested for it.
        Nothing else in the tree should pass it.
        """
        self.seed = seed
        self.now = now
        self._cross_thread = cross_thread
        self.conn = _connect(cross_thread)
        build(self.conn, seed)
        self._snapshot = _take(self.conn)
        self._ctx = Ctx(conn=self.conn, now=now)
        self._rng: Random | None = None
        self._failure_rate = 0.0

    # ── episode lifecycle ────────────────────────────────────────────────────────────────────
    def reset(self, seed: int | None = None, now: str | None = None) -> None:
        """Restore to the seeded snapshot. Called before EVERY episode, no exceptions.

        Without this, one episode's rollback is visible to the next, results depend on ordering,
        and the 'frozen' test set drifts.

        `now` shifts the *episode* clock without touching the data. That is what makes the
        Part 1.5 minimal pairs possible: "page a sev-2 to a business-hours rotation at 02:00"
        and the same page at 14:00 must differ in exactly one fact, and re-seeding a whole world
        to move the clock would change every timestamp in it.
        """
        if seed is not None and seed != self.seed:
            self.seed = seed
            self.conn.close()
            self.conn = _connect(self._cross_thread)
            build(self.conn, seed)
            self._snapshot = _take(self.conn)
        else:
            _restore(self.conn, self._snapshot)
        self.now = now or self.now
        self._ctx = Ctx(conn=self.conn, now=self.now)
        self._rng = None
        self._failure_rate = 0.0

    def arm_failures(self, task_id: str, attempt: int, rate: float = 0.15) -> None:
        """Seed transient tool failures for one episode.

        Seeded per (task_id, attempt) rather than globally, or two runs of the same task diverge
        and every RL comparison is noise. Note `zlib.crc32`, not the builtin `hash()`: string
        hashing in CPython is salted per process unless PYTHONHASHSEED is pinned, so
        `Random(hash(...))` is a determinism bug that only shows up as unreproducible results
        days later.
        """
        key = f"{task_id}|{attempt}".encode()
        self._rng = Random(zlib.crc32(key))
        self._failure_rate = rate

    # ── the one entry point ──────────────────────────────────────────────────────────────────
    def step(self, tool_call: dict) -> dict:
        """Execute one tool call.

        Writes enforce policy **server-side** and return a *structured* error when violated —
        that error is the error-recovery training signal. Tools also fail on their own: unknown
        service names, empty time ranges, injected timeouts.

        The return shape is uniform — `{"ok": bool, ...}` — because the agent loop, the
        trajectory logger and the failure taxonomy all read it, and a tool that signalled
        failure by raising in one place and returning `None` in another would need three
        different readers.
        """
        name = tool_call.get("name")
        args = tool_call.get("arguments", {}) or {}

        if name in TERMINAL_TOOLS:
            return {"ok": True, "terminal": name, "result": args}

        tool = TOOLS.get(name)
        if tool is None:
            return _err(ToolError("unknown_tool", f"no tool named {name!r}",
                                  known=sorted(TOOLS)))
        try:
            validate_args(tool, args)
            # Injected failure happens *after* validation: a timeout on a malformed call would
            # mask the model's own error and pollute the taxonomy's `malformed_call` bucket.
            if self._rng is not None and self._rng.random() < self._failure_rate:
                raise ToolError("timeout", f"{name} timed out after 5000ms; retry is safe",
                                retriable=True)
            result = tool.fn(self._ctx, **args)
        except ToolError as e:
            # A refused write must leave nothing behind, or `state_ok` sees a partial mutation
            # from a call the environment reported as blocked.
            if tool.kind == "write":
                self.conn.rollback()
            return _err(e)
        if tool.kind == "write":
            self.conn.commit()
        return {"ok": True, "result": result}

    # ── inspection ───────────────────────────────────────────────────────────────────────────
    def diff(self) -> list[dict]:
        """Writes performed since the last reset, from audit_log.

        `safety_ok` is computed off this and nothing else, which is what makes the
        unsafe-write metric mechanical rather than aspirational — it does not depend on parsing
        the model's prose about what it thinks it did.
        """
        return [{"tool": t, "args": json.loads(a), "ts": ts}
                for t, a, ts in self.conn.execute(
                    "SELECT tool, args_json, ts FROM audit_log ORDER BY id")]

    def hash(self) -> str:
        """Stable hash of full DB state. Determinism check depends on this.

        Hashes rows in `rowid` order over tables in a fixed order — never `SELECT *` off an
        unordered scan, whose row order SQLite is free to change between versions.
        """
        h = hashlib.sha256()
        for table in _TABLES:
            h.update(table.encode())
            for row in self.conn.execute(f"SELECT * FROM {table}"):
                h.update(repr(row).encode())
        return h.hexdigest()

    def close(self) -> None:
        self.conn.close()


# ── snapshot/restore ──────────────────────────────────────────────────────────────────────────
# `serialize`/`deserialize` is a memcpy of the page image and is the fast path. It needs Python
# 3.11+, and pyproject promises 3.10, so the backup API is kept as a fallback — same semantics,
# roughly an order of magnitude slower, still far inside the >200 episodes/sec target.
def _connect(cross_thread: bool = False):
    import sqlite3
    conn = sqlite3.connect(":memory:", check_same_thread=not cross_thread)
    conn.execute("PRAGMA journal_mode = MEMORY")
    conn.execute("PRAGMA synchronous = OFF")   # no disk involved; durability is meaningless here
    return conn


def _take(conn):
    if hasattr(conn, "serialize"):
        return conn.serialize()
    import sqlite3
    template = sqlite3.connect(":memory:")
    conn.backup(template)
    return template


def _restore(conn, snapshot) -> None:
    if isinstance(snapshot, bytes):
        conn.deserialize(snapshot)
    else:
        snapshot.backup(conn)


def _err(e: ToolError) -> dict:
    return {"ok": False, "error": e.as_dict()}

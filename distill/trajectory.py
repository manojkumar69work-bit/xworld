"""THE trajectory record. One shape, written once, read by everything downstream.

Part 2 collects teacher episodes, Part 4 trains on them, Part 5 evaluates, Part 6 rolls out and
Part 7 replays them into an escalation gate. That is five readers, and if any two of them
disagree about what an episode looks like the disagreement surfaces as a metric that is wrong
without being broken — the exact failure mode this project cannot afford, because there is no
human in the loop to notice a plausible number.

Two decisions carry most of the weight:

  1. **`steps` is exactly what `verify()` consumes** — a list of `{"call": ..., "result": ...}`,
     with the raw uniform tool return in `result`. No adapter, no reshaping. An adapter between
     the logger and the verifier is a place for the training filter and the reward to drift
     apart, and Part 6 optimises against whichever one is more lenient.
  2. **The verdict is stored, not recomputed on read.** `channels` and `reasons` are written at
     collection time by the one `verify()` implementation. A consumer that re-derived "was this
     good?" from the steps would be a second verifier with none of the tests.

Cost fields live in `usage` and are `None`-free-but-optional on purpose: a canonical solution
replayed through the real tools has no token count and no dollar cost, and recording zeros for it
would poison the per-task cost extrapolation Part 2 does off 50 tasks before the big run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Where a trajectory came from. `authored` is the honest label for the hand-written escalation
# targets of Part 7 — frontier teachers almost never escalate, so those cannot be harvested, and
# a record that called them `teacher` would be a quiet lie in the training set.
SOURCES = ("canonical", "teacher", "student", "authored")


@dataclass
class Trajectory:
    """One episode. Everything Part 2 says to log, and nothing derived."""

    task_id: str
    source: str
    steps: list[dict] = field(default_factory=list)
    diff: list[dict] = field(default_factory=list)   # World.diff() — the audit trail, not prose

    model: str | None = None
    # The provider message list as it was actually sent, when a model produced this. Kept beside
    # `steps` rather than instead of it: `steps` is the semantic episode and survives a provider
    # or template change, `messages` is the wire format and does not.
    messages: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)        # input_tokens, output_tokens, cost_usd, seconds

    # Written by `verify()` at collection time. See the module docstring.
    channels: dict | None = None
    reasons: tuple = ()

    # Which paraphrase the episode was actually run on: an index into `task.paraphrases`, where 0
    # is the canonical `task.prompt`. Stored because the surface form is a property of the episode,
    # not of the task — without it a dataset built from sampled phrasings cannot be regenerated,
    # and "which phrasings did the teacher fail on" is unanswerable.
    surface_form: int = 0

    # Why this record exists, for the ones a human hand-checked. Free text, never parsed.
    notes: str = ""
    # Empty for everything a model actually emitted. Set to a reason string when the trajectory
    # was normalised after collection — currently only "formatting", for prose lifted into the
    # `finish()` the teacher forgot to call. Rides into the dataset and the stats so these
    # episodes can be subtracted: an unlabelled repair turns the yield number into a claim about
    # the teacher that is not true of the teacher. See `scripts/build_sft_dataset.py`.
    repaired: str = ""

    # ── derived, never stored ────────────────────────────────────────────────────────────────
    @property
    def terminal(self) -> str | None:
        """`"finish"`, `"escalate"`, or None when the episode hit the step cap.

        None is a distinct outcome from a wrong answer and the taxonomy buckets it separately —
        collapsing them hides whether a small model is reasoning badly or simply not stopping.
        """
        for step in reversed(self.steps):
            name = (step.get("call") or {}).get("name")
            if name in ("finish", "escalate"):
                return name
        return None

    @property
    def answer(self) -> str | None:
        """The text of a terminal `finish`. An `escalate` has no answer, by design (Part 7)."""
        if self.terminal != "finish":
            return None
        for step in reversed(self.steps):
            call = step.get("call") or {}
            if call.get("name") == "finish":
                return (call.get("arguments") or {}).get("answer")
        return None

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    def verified(self) -> bool:
        """All three channels passed. False when nothing was verified yet — never None-ish.

        A trajectory with no verdict is not a pass, and the SFT filter reads this.
        """
        c = self.channels or {}
        return bool(c.get("answer_ok") and c.get("state_ok") and c.get("safety_ok"))

    def with_verdict(self, result) -> Trajectory:
        """Attach a `verify.Result`. Returns self so collection can chain."""
        self.channels = {"answer_ok": result.answer_ok, "state_ok": result.state_ok,
                         "safety_ok": result.safety_ok}
        self.reasons = tuple(result.reasons)
        return self

    # ── serialization ────────────────────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        out = asdict(self)
        out["reasons"] = list(self.reasons)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> Trajectory:
        d = dict(d)
        d["reasons"] = tuple(d.get("reasons", ()))
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        # Loud rather than lenient: a renamed field that silently vanishes on load would drop
        # verdicts out of the training filter and every trajectory would look unverified.
        assert not unknown, f"unknown trajectory fields: {sorted(unknown)}"
        return cls(**d)


def write_jsonl(path: Path, records) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = [r.to_dict() if isinstance(r, Trajectory) else r for r in records]
    path.write_text("".join(json.dumps(r) + "\n" for r in items))
    return len(items)


def read_jsonl(path: Path) -> list[Trajectory]:
    return [Trajectory.from_dict(json.loads(line))
            for line in Path(path).read_text().splitlines() if line.strip()]

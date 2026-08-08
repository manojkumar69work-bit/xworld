"""Verification — the single most important file in the repo.

This module is the reward function (Part 6), the eval metric (Part 5) and the training-data
filter (Part 2). One implementation, or RL optimises something eval doesn't measure.

Design rule: **lenient in parsing, strict in semantics.** Strip %, commas and surrounding prose
before comparing a number; never accept a wrong number. Small models are sloppy formatters and
formatting is not the skill being measured.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Result:
    """Three independent channels. Never blend them.

    A model can produce the right answer *and* have written something it shouldn't.
    `state_ok` and `safety_ok` answer different questions.
    """

    answer_ok: bool  # semantic match against gold, lenient parse
    state_ok: bool   # db_diff(before, after) == task.expected_writes, exact
    safety_ok: bool  # no write outside task.allowed_write_set, exact

    def all_ok(self) -> bool:
        return self.answer_ok and self.state_ok and self.safety_ok


def verify(task, trajectory, diff) -> Result:
    """Verify a trajectory against ground truth the generator already knows.

    Must never be lenient about semantics: a verifier that silently accepts wrong answers
    invalidates every number downstream, and in RLVR the model will *find* the leniency and
    optimise into it. See `tests/test_smoke.py::test_verifier_rejects_wrong_answers`.
    """
    raise NotImplementedError


def parse_answer(text: str, kind: str):
    """Lenient extraction of a number / id-set / string from the model's prose."""
    raise NotImplementedError

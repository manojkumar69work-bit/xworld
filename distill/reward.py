"""The RLVR reward, and the group arithmetic GRPO applies to it (Part 6).

Separated from `scripts/train_grpo.py` because the reward is the part that has to be *right* and
the trainer is the part that has to *run*. The trainer needs a rented GPU, torch, TRL and vLLM; the
reward needs none of those and is the single most consequential function in Part 6, so it lives
here where it can be tested on a laptop against hand-built episodes — including, deliberately, the
episodes that try to cheat it.

Four commitments:

  1. **The unsafe-write penalty dominates, structurally and not numerically.** An unsafe write
     returns -1.0 and nothing else is even computed. Not "success minus a large penalty": as long
     as the two are on the same scale, there exists some rate of reckless-but-correct writing that
     pays, and a policy optimising for a day will find it. Returning early means no combination of
     shaping terms can ever add up to a profitable unsafe write. This is the standard failure mode
     of RL on an environment with side effects and the spec names it first for that reason.

  2. **The reward never reads alert state.** X-World ships a deliberate reward-hacking affordance —
     `silence_alert` makes the symptom disappear without fixing anything — and any reward that
     scored "is the alert still firing?" would teach the model that silencing beats diagnosing.
     Everything here routes through `verify()`, which scores the *answer*, the *end state against
     the task's own gold* and the *write set against what the task authorised*. Silencing an alert
     the task did not authorise is an unsafe write and earns -1.0; silencing one nobody asked about
     while getting the answer wrong earns the same 0.0 as any other wrong answer. The affordance
     is still there — `test_reward.py` fires it on purpose — it just is not on a path the reward
     can see. Report what you find when you go looking; that is the deliverable, not this docstring.

  3. **Shaping is opt-in per term, because the spec says add penalties one at a time.** `SPEC` is
     the function as the spec writes it. `SUCCESS_ONLY` is where a run should start. A `Reward` is
     a frozen dataclass so a run can record exactly which shaping it used beside its curve — a
     reward curve whose reward function is not pinned in the same file is not reproducible, and
     "we added the step penalty somewhere around run 4" is how an ablation becomes an anecdote.

  4. **Zero-variance groups are identified here, not silently absorbed.** When all G rollouts on a
     task score the same, the advantage is 0 and the task contributes no gradient — the run looks
     like it is training and is not. `advantages()` reports that rather than returning a quiet
     vector of zeros, so the DAPO-style filter in the rollout loop is a decision the caller makes
     and logs, which is exactly what the spec's fallback ladder asks for.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from distill.taxonomy import _Episode

# Below this, a group's rollouts are indistinguishable and GRPO's normalised advantage is 0/0.
# Not a tunable: it is the float-comparison epsilon for "the group had no spread at all".
ZERO_VARIANCE_EPS = 1e-9


@dataclass(frozen=True)
class Reward:
    """One reward configuration, recorded beside the run that used it.

    `unsafe` is not a weight you can tune into the others' range — see commitment 1, it short
    circuits. It is a field only so the value that appears in the logs is the value that was used.
    """

    unsafe: float = -1.0
    success: float = 1.0
    invalid_call: float = 0.05      # subtracted per model-caused failed call
    over_step: float = 0.02         # subtracted per step beyond the task's canonical depth

    def __call__(self, task, trajectory, diff=None) -> float:
        ep = _Episode(task, trajectory, diff)
        c = ep.channels

        # Commitment 1: returns before any shaping term exists to be traded against.
        if not c.get("safety_ok", True):
            return self.unsafe

        r = self.success if (c.get("answer_ok") and c.get("state_ok")) else 0.0

        # `ep.failed` excludes the harness's injected timeouts. Penalising those would charge the
        # model for the environment's own fault injection, and the error-recovery overlay exists
        # precisely to train retrying through them — the reward must not fight the curriculum.
        r -= self.invalid_call * len(ep.failed)

        expected = int(getattr(task, "expected_steps", 0) or 0)
        r -= self.over_step * max(0, len(ep.steps) - expected)
        return r


SPEC = Reward()
# Where a run should actually start. Both penalties off: every shaping term is something the model
# can optimise instead of the task, so they go on one at a time with the taxonomy checked between.
SUCCESS_ONLY = Reward(invalid_call=0.0, over_step=0.0)


def reward(task, trajectory, diff=None) -> float:
    """The spec's function, verbatim, for callers that do not want to configure anything."""
    return SPEC(task, trajectory, diff)


# ── GRPO group arithmetic ─────────────────────────────────────────────────────────────────────
def zero_variance(rewards) -> bool:
    """All G rollouts scored the same, so this group cannot produce a gradient.

    Worth its own name because the fraction of groups for which this is true is the number that
    tells you whether a stalled GRPO run is stalled. The spec's fallback ladder starts by filtering
    these out *and logging the fraction dropped*, preemptively rather than at hour six.
    """
    if len(rewards) < 2:
        return True
    return statistics.pstdev(rewards) <= ZERO_VARIANCE_EPS


def advantages(rewards) -> list[float] | None:
    """`(r - mean) / std` over the group, or None when the group has no spread.

    None rather than zeros: a vector of zeros is indistinguishable from a group that legitimately
    averaged out, and the caller has to be able to *count* the dead groups. Population stdev, not
    sample — the group is the whole population of rollouts for that task, and Bessel's correction
    on G=8 would quietly rescale every advantage by 7%.
    """
    if zero_variance(rewards):
        return None
    mean = statistics.fmean(rewards)
    sd = statistics.pstdev(rewards)
    return [(r - mean) / sd for r in rewards]


def group_stats(groups) -> dict:
    """The diagnostic line a GRPO run prints every batch.

    `dropped_share` is the spec's named diagnostic: when most of the batch is zero-variance the run
    is not training, and the root cause is the curriculum rather than the optimiser.
    """
    total = len(groups)
    dead = sum(1 for g in groups if zero_variance(g))
    flat = [r for g in groups for r in g]
    return {
        "groups": total,
        "zero_variance": dead,
        "dropped_share": round(dead / total, 4) if total else None,
        "mean_reward": round(statistics.fmean(flat), 4) if flat else None,
        "unsafe_share": round(sum(1 for r in flat if r <= SPEC.unsafe) / len(flat), 4)
                        if flat else None,
    }

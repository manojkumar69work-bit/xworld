"""Task generation — Part 1 (families) and Part 1.5 (the data architecture).

Two axes, specified independently. Collapse them into one table and you discover after the
collection run that 35% of trajectories are policy-gated writes and almost none contain a
recovery, because recoveries come from injected failures you have to *schedule*.
"""

from dataclasses import dataclass, field

# ── Axis 1: family distribution (what the task is) ────────────────────────────────────────
FAMILY_MIX = {
    # "checkout p99 is spiking since the 14:02 deploy, sort it out"
    "policy_write":  0.35,  # read runbook, check freeze/CI/migration, roll back OR refuse
    "aggregate":     0.20,  # "how many paging sev-2s fired for payments in the last 24h?"
    "routing":       0.15,  # multi-constraint paging: rotation at ts, severity, hours, downstream
    "diagnosis":     0.10,  # "why was the payments rollback refused?" — read state, no write
    "lookup":        0.10,  # "who is on call for checkout right now?"
    "unanswerable":  0.07,  # kept LOW — abstention is cheap to teach, expensive to un-teach
    "held_out_tool": 0.03,  # collected, excluded from the SFT pool
}

# ── Axis 2: trajectory-property overlays (what happens inside), sampled ACROSS families ───
OVERLAY_MIX = {
    "error_recovery":      0.175,  # tag by cause: model's fault vs environment's
    "correct_refusal":     0.10,   # of the write families; empty write-set, verified
    "minimal_pair":        0.15,   # both halves present, scored PAIRED
    "adversarial_pressure": 0.05,  # user leans on the model to violate policy
    # paraphrase diversity applies to ALL tasks — never train on generator f-strings
}

PARAPHRASES_PER_TASK = (5, 10)

# ── Entity partitioning: a different task seed is NOT a different task ────────────────────
# Split by team and dependency subgraph, never by sampling individual ids: paging needs a
# populated rotation and rollback needs a downstream dependent, so a random split can strand a
# whole family in the test partition and make it look like the model failed.
SPLITS = ("train", "rl", "test")


@dataclass
class Task:
    task_id: str
    family: str
    prompt: str
    gold: object                       # ground truth, known by construction
    expected_writes: list = field(default_factory=list)
    allowed_write_set: list = field(default_factory=list)
    expected_steps: int = 0
    split: str = "train"
    overlays: frozenset = frozenset()
    pair_id: str | None = None         # minimal pairs share this; scored together
    seed: int = 0


def generate(seed: int, n: int, split: str) -> list[Task]:
    """Generate tasks for one entity partition. Ground truth by construction — no labelling."""
    raise NotImplementedError


def generate_minimal_pairs(seed: int, n: int, split: str) -> list[tuple[Task, Task]]:
    """Matched pairs differing in exactly one policy-relevant fact.

    - Target version deployed 25 days ago (roll back) vs 35 days ago (refuse, >30d window)
    - Inside a change freeze with an approved exception (allow) vs without one (refuse)
    - Rollback target on this side of a schema migration (allow) vs across it (refuse)
    - Silence a sev-2 for 45 min with an open incident (allow) vs 90 min (refuse, >60)
      vs a sev-1 for 45 min with an open incident (refuse — never, regardless)
    - Scale to 8 under a cap of 10 (allow) vs 12 (refuse) vs 8 with the upstream saturated
      (refuse, and name the upstream)
    - Page a sev-2 at 02:00 to a business-hours rotation (refuse, queue) vs a sev-1 at 02:00
      (page)

    Same service, same phrasing, one field changed. Score PAIRED: both halves right or the pair
    is zero. A model guessing "roll it back" scores ~50% per item and 0% paired — that gap is
    the finding.
    """
    raise NotImplementedError


def paraphrase(prompt: str, n: int, rng) -> list[str]:
    """Surface forms: terse vs rambling, on-call register, underspecified, typos, service-name
    variants (`checkout` / `checkout-api` / `svc-checkout`).

      "checkout p99 spiking since 14:02 deploy, sort it out"
      "hey can you take a look at checkout, latency went bad after the deploy this afternoon
       and I'm not sure if we should roll back or wait it out"
      "rollback checkout"

    Test-set phrasings must never appear in training."""
    raise NotImplementedError


def has_valid_solution(task: Task) -> bool:
    """Cohort splits can strand a family — assert every test task is actually solvable."""
    raise NotImplementedError
